package runner

import (
	"context"
	"errors"
	"log/slog"
	"sync"
	"sync/atomic"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

// Foreign-traffic and idle-engine checks (BENCHMARK_SPEC §6.6, suite 1.3).
const (
	idleMaxWait   = 30 * time.Second // give up waiting for an idle engine after this
	idleReadGap   = 2 * time.Second  // two idle reads at least this far apart
	idleFallback  = 2 * time.Second  // fixed cool-down used when idleness could not be confirmed
	tokenSlackPct = 0.01             // generated-token counters may differ from usage by this share

)

// readLoad reads the engine load; ok is false when the engine exposes none or the read failed.
func (e *Env) readLoad(ctx context.Context) (adapters.Load, bool) {
	if e.Loader == nil {
		return adapters.Load{}, false
	}
	l, err := e.Loader.Load(ctx)
	if err != nil {
		return adapters.Load{}, false
	}
	return l, true
}

// idle reports whether a load reading shows no running or queued work.
func idle(l adapters.Load) bool { return !l.HaveGauges || l.Running+l.Waiting == 0 }

// sameLoad reports whether two readings show no work done in between.
func sameLoad(a, b adapters.Load) bool {
	return a.Requests == b.Requests && a.GenTokens == b.GenTokens && a.Stamp == b.Stamp
}

// waitIdle blocks until the engine is idle: running + waiting == 0 in two reads at least idleReadGap apart with
// unchanged counters, at most idleMaxWait. If idleness cannot be established (timeout, or the engine stops
// answering) it falls back to a fixed cool-down. Engines without load counters are not waited on: they cannot be
// observed, and a blind pause would only spend budget.
func (e *Env) waitIdle(ctx context.Context) {
	if e.Loader == nil {
		return
	}
	deadline := e.Clock.Now().Add(idleMaxWait)
	prev, ok := e.readLoad(ctx)
	for ok {
		if err := e.sleep(ctx, idleReadGap); err != nil {
			return
		}
		cur, ok2 := e.readLoad(ctx)
		if !ok2 {
			break
		}
		if idle(prev) && idle(cur) && sameLoad(prev, cur) {
			return
		}
		if !e.Clock.Now().Before(deadline) {
			slog.Debug("engine did not become idle; using fixed cool-down", "waited", idleMaxWait)
			break
		}
		prev = cur
	}
	_ = e.sleep(ctx, idleFallback)
}

// foreignTraffic reports whether the engine did more work between two readings than this client sent:
// finished requests above the requests sent, or (engines with only a token counter) generated tokens above what
// came back in usage plus a small slack. sentReqs/gotTokens are the client's own counts for the interval.
func foreignTraffic(before, after adapters.Load, sentReqs, gotTokens int64) bool {
	switch {
	case before.HaveRequests && after.HaveRequests:
		return after.Requests-before.Requests > float64(sentReqs)+0.5
	case before.HaveTokens && after.HaveTokens:
		slack := tokenSlackPct*float64(gotTokens) + float64(sentReqs)
		return after.GenTokens-before.GenTokens > float64(gotTokens)+slack
	}
	return false
}

// guarded runs one measured point and checks it for foreign traffic. run measures the point from scratch each
// time it is called (it must overwrite, not append, its results) and returns an error only for a failed point.
// afford says whether another attempt fits the time cap. check is one of the schema.Contam* values and
// contaminated is true only for ContamContaminated.
func (e *Env) guarded(ctx context.Context, name string, afford func() bool, run func() error) (check string, contaminated bool, err error) {
	for attempt := 0; ; attempt++ {
		e.waitIdle(ctx)
		before, okB := e.readLoad(ctx)
		sent0, tok0 := e.busy.Counts()
		runErr := run()
		// A cut-off point that kept reps is still stored, so it still needs its after-read: a contaminated then
		// cut re-measure must not look rankable. Any other error means nothing was kept.
		if runErr != nil && !errors.Is(runErr, errCapPartial) {
			return schema.ContamUnavailable, false, runErr
		}
		if !okB || !(before.HasCounters()) {
			return schema.ContamUnavailable, false, runErr
		}
		after, okA := e.readLoad(ctx)
		if !okA {
			return schema.ContamUnavailable, false, runErr
		}
		sent1, tok1 := e.busy.Counts()
		if !foreignTraffic(before, after, sent1-sent0, tok1-tok0) {
			if attempt > 0 {
				return schema.ContamRemeasured, false, runErr
			}
			return schema.ContamOK, false, runErr
		}
		if runErr != nil { // cut by the cap: no time to re-measure
			return schema.ContamContaminated, true, runErr
		}
		slog.Info("foreign traffic seen on the engine during a measured point", "point", name, "attempt", attempt+1)
		if attempt > 0 || !afford() {
			return schema.ContamContaminated, true, nil
		}
	}
}

// peakTracker counts requests in flight and remembers the maximum (BENCHMARK_SPEC §6.4 peak_in_flight).
type peakTracker struct {
	cur, peak atomic.Int64
}

func (p *peakTracker) begin() {
	n := p.cur.Add(1)
	for {
		old := p.peak.Load()
		if n <= old || p.peak.CompareAndSwap(old, n) {
			return
		}
	}
}

func (p *peakTracker) end() { p.cur.Add(-1) }

// peakKey carries the tracker a Send should count into.
type peakKey struct{}

func withPeak(ctx context.Context, p *peakTracker) context.Context {
	return context.WithValue(ctx, peakKey{}, p)
}

// flight counts one request in a peakTracker from the moment the engine starts serving it.
type flight struct {
	p     *peakTracker
	once  sync.Once
	began atomic.Bool
}

func (f *flight) start() {
	f.once.Do(func() { f.p.begin(); f.began.Store(true) })
}

func (f *flight) finish() {
	if f.began.Load() {
		f.p.end()
	}
}

func (p *peakTracker) Peak() int { return int(p.peak.Load()) }

// notReached is the concurrency_not_reached rule: fewer requests were ever open at once than the level asked for.
// peak counts streams the engine was serving (first byte received until last byte), so an engine that serializes
// requests shows peak < c. When the engine's own running gauge was sampled and never reached c, the level is also
// not reached (enginePeak is ignored when haveGauge is false).
func notReached(peak, c int, enginePeak int, haveGauge bool) bool {
	return peak < c || (haveGauge && enginePeak < c)
}

// gaugeSampler polls the engine's running-requests gauge while a concurrency level runs and keeps the maximum.
type gaugeSampler struct {
	max  atomic.Int64
	have atomic.Bool
	stop chan struct{}
	done sync.WaitGroup
}

func (e *Env) startGaugeSampler(ctx context.Context) *gaugeSampler {
	g := &gaugeSampler{stop: make(chan struct{})}
	if e.Loader == nil {
		return g
	}
	sample := func() {
		if l, ok := e.readLoad(ctx); ok && l.HaveGauges {
			g.have.Store(true)
			for {
				old := g.max.Load()
				if int64(l.Running) <= old || g.max.CompareAndSwap(old, int64(l.Running)) {
					break
				}
			}
		}
	}
	g.done.Add(1)
	go func() {
		defer g.done.Done()
		t := time.NewTicker(gaugePollGap)
		defer t.Stop()
		sample()
		for {
			select {
			case <-g.stop:
				return
			case <-ctx.Done():
				return
			case <-t.C:
				sample()
			}
		}
	}()
	return g
}

// Stop ends sampling and returns the highest gauge seen; ok is false when the engine exposed no gauge.
func (g *gaugeSampler) Stop() (peak int, ok bool) {
	select {
	case <-g.stop:
	default:
		close(g.stop)
	}
	g.done.Wait()
	return int(g.max.Load()), g.have.Load()
}

// gaugePollGap is how often the engine's running gauge is sampled during a concurrency level.
var gaugePollGap = 200 * time.Millisecond
