package runner

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/stats"
	"github.com/inferometer/inferometer/schema"
)

// DetectPhase (P0) probes the engine/model and calibrates prompt sizing.
type DetectPhase struct{}

func (DetectPhase) ID() string { return P0 }
func (DetectPhase) Run(ctx context.Context, e *Env) error {
	e.Emit("item", "probe", "engine probe", 0, 1)
	eng, mod, err := e.Adapter.Probe(ctx)
	if err != nil {
		return wrap("probe", err)
	}
	// Keep fields the coordinator may have pre-filled (flags, launch cmd, user confirmation).
	pre := e.Run.Engine
	e.Run.Engine = eng
	if e.Run.Engine.LaunchCmdRaw == "" {
		e.Run.Engine.LaunchCmdRaw = pre.LaunchCmdRaw
	}
	if e.Run.Engine.Flags == nil {
		e.Run.Engine.Flags, e.Run.Engine.FlagsExtra = pre.Flags, pre.FlagsExtra
	}
	if e.Run.Engine.WrapperChain == nil {
		e.Run.Engine.WrapperChain = []schema.WrapperLink{}
	}
	if mod.UserConfirmed == nil {
		mod.UserConfirmed = e.Run.Model.UserConfirmed
	}
	e.Run.Model = mod
	caps := e.Adapter.Capabilities()
	if e.Run.Engine.Slots == 0 {
		e.Run.Engine.Slots = caps.MaxSlots
	}
	if e.Run.Engine.LogprobSemantics == "" {
		e.Run.Engine.LogprobSemantics = caps.LogprobSemantics
	}
	e.NCtx, e.Slots = e.Run.Engine.NCtx, e.Run.Engine.Slots
	e.checkCachePolicy()
	if g := mod.Evidence.GGUF; g != nil {
		e.ModelMax = g.ContextLength
	}
	// token calibration (no-op cost for tokenize-capable engines: one tokenize loop)
	e.Emit("item", "calibrate", "token calibration", 1, 1)
	if _, _, err := e.BuildPrompt(ctx, 512, "prose"); err != nil {
		return wrap("calibration", err)
	}
	return nil
}

// WarmupPhase (P2): one 512-prompt / 32-gen request, discarded; seeds the planner.
type WarmupPhase struct{}

func (WarmupPhase) ID() string { return P2 }
func (WarmupPhase) Run(ctx context.Context, e *Env) error {
	res, est, err := e.Generate(ctx, 512, 32)
	if err != nil {
		return wrap("warmup (streaming/usage check)", err)
	}
	rep := Measure(res, MeasureOpts{PromptFallback: est})
	if rep.GenTokens == 0 {
		return fmt.Errorf("warmup: engine returned no tokens")
	}
	pp, tg := Reported(rep)
	e.Planner.SetBaseline(pp, tg)
	e.Emit("item", "warmup", fmt.Sprintf("pp~%.0f tok/s tg~%.1f tok/s", pp, tg), 1, 1)
	return nil
}

// PerfItems builds the P3 item list for a profile (BENCHMARK_SPEC §6.3).
func PerfItems(def ProfileDef) []Item {
	base := def.Reps["base"]
	items := []Item{
		{ID: "pp512", Tests: []string{"pp512"}, Kind: "pp", PromptTokens: 512, GenTokens: 1, Reps: base, Required: true, Priority: 0},
		{ID: "tg128", Tests: []string{"tg128"}, Kind: "tg", PromptTokens: 32, GenTokens: 128, Reps: base, Required: true, Priority: 0},
	}
	if def.Name != schema.ProfileQuick {
		items = append(items, Item{ID: "pp2048", Tests: []string{"pp2048"}, Kind: "pp", PromptTokens: 2048, GenTokens: 1, Reps: base, Priority: 2})
	}
	for i, d := range def.Depths {
		req := false
		for _, rd := range def.RequiredDepths {
			req = req || rd == d
		}
		pri := i + 1
		if !req {
			pri++ // pp2048 sits between the required depth and deeper optional ones
		}
		reps := def.repsForDepth(d)
		items = append(items, Item{
			ID: fmt.Sprintf("d%d", d), Kind: "pair", Depth: d,
			Tests:        []string{fmt.Sprintf("pp512@d%d", d), fmt.Sprintf("tg128@d%d", d)},
			PromptTokens: d + 512, GenTokens: 128, Reps: reps, Required: req, Priority: pri,
		})
	}
	return items
}

// errNoUsablePerf marks a perf sweep that ran but produced no publishable rate. It uses the runner's
// existing fail-soft path: complete=false, a skip for each unusable test, and a warning with the reason.
var errNoUsablePerf = errors.New("perf: no usable measurement in any test")

// PerfPhase (P3).
type PerfPhase struct{}

func (PerfPhase) ID() string { return P3 }
func (PerfPhase) Run(ctx context.Context, e *Env) error {
	var runnable []Item
	for _, it := range PerfItems(e.Profile) {
		limit := e.NCtx
		if limit > 0 && e.ModelMax > 0 && e.ModelMax < limit {
			limit = e.ModelMax
		}
		if limit > 0 && it.PromptTokens+it.GenTokens > limit {
			e.SkipTests("perf", it, schema.SkipCtx)
			continue
		}
		runnable = append(runnable, it)
	}
	done := 0
	start := len(e.Run.Perf)
	err := e.Planner.Schedule(ctx, runnable,
		func(it Item, reps int) error {
			done++
			e.Emit("item", it.ID, fmt.Sprintf("%s x%d", it.ID, reps), done, len(runnable))
			return e.runPerfItem(ctx, it, reps)
		},
		func(it Item, reason string) { e.SkipTests("perf", it, reason) })
	if err != nil {
		return err
	}
	if noUsablePerf(e.Run.Perf[start:]) {
		return errNoUsablePerf
	}
	return nil
}

// noUsablePerf reports whether the sweep attempted a measurement but none produced a publishable rate.
// Tests skipped before running (ctx, slots, budget) have no reps and are not counted as attempts.
func noUsablePerf(perf []schema.PerfResult) bool {
	attempted := false
	for _, pr := range perf {
		switch {
		case len(pr.Reps) > 0:
			attempted = true
		case pr.Skipped != nil && *pr.Skipped == schema.SkipError:
			// The item ran and failed (not skipped before running); it is an unusable attempt.
			attempted = true
		default:
			continue
		}
		if pr.Skipped == nil && ((pr.PP != nil && pr.PP.Median > 0) || (pr.TG != nil && pr.TG.Median > 0)) {
			return false
		}
	}
	return attempted
}

func (e *Env) runPerfItem(ctx context.Context, it Item, reps int) error {
	var out []schema.Rep
	var smp []Samples
	run := func() error {
		var err error
		out, smp, err = e.measureReps(ctx, it, reps)
		return err
	}
	afford := func() bool {
		return e.Planner.Elapsed()+time.Duration(reps)*e.Planner.RepCost(it)+idleMaxWait/10 <= e.Planner.capD
	}
	check, contaminated, err := e.guarded(ctx, it.ID, afford, run)
	e.recordPerf(it, out, smp, check, contaminated)
	return err
}

// measureReps runs the reps of one perf item and returns what was measured. A cap hit after some reps returns
// the partial reps with errCapPartial; a failed request after some reps keeps them and returns nil.
func (e *Env) measureReps(ctx context.Context, it Item, reps int) ([]schema.Rep, []Samples, error) {
	var out []schema.Rep
	var smp []Samples
	for i := 0; i < reps; i++ {
		if e.Planner.Elapsed()+e.Planner.RepCost(it) > e.Planner.capD {
			if len(out) == 0 {
				return out, smp, ErrCap
			}
			e.Run.Complete = false
			return out, smp, errCapPartial
		}
		text, est, err := e.BuildPrompt(ctx, it.PromptTokens, "prose")
		if err != nil {
			return out, smp, err
		}
		opts := MeasureOpts{PromptFallback: est, Kind: it.Kind}
		if it.Kind == "pair" {
			opts.PPNewTokens = 512
			opts.PPBaselineMs = float64(e.Planner.ReqCost(it.Depth, 0)-e.Planner.overhead) / float64(time.Millisecond)
		}
		res, _, err := e.Send(ctx, text, est, it.GenTokens)
		if err != nil {
			if len(out) == 0 {
				return out, smp, err
			}
			return out, smp, nil // partial reps are kept
		}
		rep, s := MeasureSamples(res, opts)
		out, smp = append(out, rep), append(smp, s)
		pp, tg := Reported(rep)
		if it.Kind == "tg" || it.Kind == "pair" {
			e.Planner.ObserveTG(rep.PromptTokens+rep.GenTokens/2, tg)
		}
		if it.Kind == "pp" {
			e.Planner.ObservePP(rep.PromptTokens/2, pp)
		} else if it.Kind == "pair" && rep.PPClient > 0 {
			// whole-prompt rate at mid-depth is what the planner models
			if rep.TTFTms > 0 {
				e.Planner.ObservePP(rep.PromptTokens/2, float64(rep.PromptTokens)/(rep.TTFTms/1000))
			}
		}
	}
	return out, smp, nil
}

func (e *Env) recordPerf(it Item, reps []schema.Rep, smp []Samples, check string, contaminated bool) {
	if len(reps) == 0 {
		return
	}
	// Native rejections are a property of the request, not of one derived test: record them once with
	// the item id (and the detail the schema has no field for) before aggregating.
	if issues := nativeIssues(smp, ""); len(issues) > 0 {
		e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
			fmt.Sprintf("perf %s: %s", it.ID, strings.Join(issues, "; ")))
	}
	add := func(pr schema.PerfResult, wantPP, wantTG bool) {
		annotateRequested(&pr, reps, it.GenTokens)
		pr.ContaminationCheck, pr.Contaminated = check, contaminated
		if pr.CacheHit != nil && *pr.CacheHit {
			// The harness asked for a miss (cache_prompt:false / cache_salt / launch flag / nonce). If the
			// engine still served the prompt from a cache, the prevention failed: say so loudly rather than
			// letting the run look like a bad submission.
			cached := 0
			if pr.CachedTokens != nil {
				cached = *pr.CachedTokens
			}
			msg := fmt.Sprintf("perf %s: cache_hit: %d cached prompt tokens despite cache prevention; "+
				"this is a harness/engine-control bug, not a bad submission", pr.Test, cached)
			e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings, msg)
			e.Emit("item", "cache-check", msg, 0, 0)
		}
		if !usableRate(pr, wantPP, wantTG) {
			// No rep produced a positive rate: do not publish a 0 tok/s measurement. Reuse the
			// existing skip mechanism (reason "error") and put the detail in detection_warnings.
			metric := "pp"
			if wantTG {
				metric = "tg"
			}
			reason := schema.SkipError
			pr.Skipped = &reason
			e.Run.Skips = append(e.Run.Skips, schema.Skip{Test: pr.Test, Reason: reason})
			e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
				fmt.Sprintf("perf %s: no usable %s rate; test skipped", pr.Test, metric))
		}
		e.Run.Perf = append(e.Run.Perf, pr)
	}
	switch it.Kind {
	case "pp":
		add(AggregateSamples(it.Tests[0], it.Depth, 1, reps, smp, true, false), true, false)
	case "tg":
		add(AggregateSamples(it.Tests[0], it.Depth, 1, reps, smp, false, true), false, true)
	case "pair":
		add(AggregateSamples(it.Tests[0], it.Depth, 1, reps, smp, true, false), true, false)
		add(AggregateSamples(it.Tests[1], it.Depth, 1, reps, smp, false, true), false, true)
	}
}

// ConcItems builds P4 items (BENCHMARK_SPEC §6.4).
func ConcItems(def ProfileDef) []Item {
	var items []Item
	for i, c := range def.ConcLevels {
		items = append(items, Item{
			ID: fmt.Sprintf("conc_c%d", c), Tests: []string{fmt.Sprintf("conc_c%d", c)}, Kind: "conc",
			Conc: c, PromptTokens: 512, GenTokens: 256, Reps: 1, Required: c == 1, Priority: i,
		})
	}
	return items
}

// ConcPhase (P4).
type ConcPhase struct{}

func (ConcPhase) ID() string { return P4 }
func (ConcPhase) Run(ctx context.Context, e *Env) error {
	var runnable []Item
	for _, it := range ConcItems(e.Profile) {
		if e.Slots > 0 && it.Conc > e.Slots {
			e.SkipTests("conc", it, schema.SkipSlots)
			continue
		}
		// cost model: prefill is serial; decode assumed to degrade as c^0.7 until measured
		c := float64(it.Conc)
		it.Cost = e.Planner.ReqCost(512*it.Conc, 0) + time.Duration(
			256*pow07(c)/e.Planner.TGRate(512)*float64(time.Second))
		runnable = append(runnable, it)
	}
	done := 0
	return e.Planner.Schedule(ctx, runnable,
		func(it Item, _ int) error {
			done++
			e.Emit("item", it.ID, fmt.Sprintf("c=%d", it.Conc), done, len(runnable))
			return e.runConc(ctx, it.Conc)
		},
		func(it Item, reason string) { e.SkipTests("conc", it, reason) })
}

func pow07(c float64) float64 {
	if c <= 1 {
		return 1
	}
	return math.Pow(c, 0.7)
}

func (e *Env) runConc(ctx context.Context, c int) error {
	var res schema.ConcurrencyResult
	run := func() error {
		var err error
		res, err = e.measureConc(ctx, c)
		return err
	}
	afford := func() bool {
		return e.Planner.Elapsed()+e.Planner.ReqCost(512*c, 0)+time.Duration(256/e.Planner.TGRate(512)*float64(time.Second))+idleMaxWait/10 <= e.Planner.capD
	}
	check, contaminated, err := e.guarded(ctx, "conc", afford, run)
	if err != nil {
		return err
	}
	res.ContaminationCheck, res.Contaminated = check, contaminated
	e.Run.Concurrency = append(e.Run.Concurrency, res)
	return nil
}

// measureConc runs one concurrency level: c simultaneous streams, released together, each with its own
// 512-token prompt generating 256 tokens.
func (e *Env) measureConc(ctx context.Context, c int) (schema.ConcurrencyResult, error) {
	res := schema.ConcurrencyResult{C: c}
	texts := make([]string, c)
	ests := make([]int, c)
	for i := range texts {
		t, est, err := e.BuildPrompt(ctx, 512, "prose")
		if err != nil {
			return res, err
		}
		texts[i], ests[i] = t, est
	}
	gctx := withSim(ctx, e.Clock.Now(), c)
	type out struct {
		rep   schema.Rep
		t0    time.Time
		tlast time.Time
		err   error
	}
	outs := make([]out, c)
	var peak peakTracker
	gauge := e.startGaugeSampler(ctx)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := 0; i < c; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-start // "launches are staggered by 0": all streams leave together
			// Counted in flight by Send from the first byte received until the last (§6.4).
			r, _, err := e.Send(withPeak(gctx, &peak), texts[i], ests[i], 256)
			if err != nil {
				outs[i].err = err
				return
			}
			outs[i].rep = Measure(r, MeasureOpts{PromptFallback: ests[i]})
			outs[i].t0, outs[i].tlast = r.T0, r.TLast
			if outs[i].tlast.IsZero() {
				outs[i].tlast = r.TFirst
			}
		}(i)
	}
	close(start)
	wg.Wait()
	enginePeak, haveGauge := gauge.Stop()
	var first, last time.Time
	var total int
	var tgs, ttfts []float64
	for i, o := range outs {
		if o.err != nil {
			return res, o.err
		}
		if i == 0 || o.t0.Before(first) {
			first = o.t0
		}
		if o.tlast.After(last) {
			last = o.tlast
		}
		total += o.rep.GenTokens
		_, tg := Reported(o.rep)
		tgs = append(tgs, tg)
		ttfts = append(ttfts, o.rep.TTFTms)
	}
	wall := last.Sub(first).Seconds()
	if wall > 0 {
		res.AggTG = float64(total) / wall
	}
	pk := peak.Peak()
	res.PeakInFlight = &pk
	res.ConcurrencyNotReached = notReached(pk, c, enginePeak, haveGauge)
	if haveGauge {
		res.EnginePeakRunning = &enginePeak
	}
	res.TTFTP50, res.TTFTP99 = pctl(stats.Bootstrap(ttfts, 0.5, 0, bootstrapSeed("conc_ttft", uint64(c)))),
		pctl(stats.Bootstrap(ttfts, 0.99, 0, bootstrapSeed("conc_ttft99", uint64(c))))
	sort.Float64s(tgs)
	sort.Float64s(ttfts)
	res.StreamTGP50 = Percentile(tgs, 0.5)
	res.TTFTP50ms, res.TTFTP99ms = Percentile(ttfts, 0.5), Percentile(ttfts, 0.99)
	return res, nil
}
