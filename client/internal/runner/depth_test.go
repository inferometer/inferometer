package runner

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

func depthsRun(run *schema.Run) []int {
	var out []int
	for _, d := range DeepLevels {
		if p, ok := depthResult(run, d); ok && p.Skipped == nil {
			out = append(out, d)
		}
	}
	return out
}

func wantDepths(t *testing.T, run *schema.Run, want ...int) {
	t.Helper()
	got := depthsRun(run)
	if len(got) != len(want) {
		t.Fatalf("depths measured = %v, want %v (plan %+v)", got, want, run.DepthPlan)
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("depths measured = %v, want %v", got, want)
		}
	}
}

func eventLines(c *Config) *[]string {
	var lines []string
	c.Progress = func(e Event) { lines = append(lines, e.Msg) }
	return &lines
}

func hasLine(lines []string, parts ...string) bool {
	for _, l := range lines {
		ok := true
		for _, p := range parts {
			ok = ok && strings.Contains(l, p)
		}
		if ok {
			return true
		}
	}
	return false
}

// A small server still gives a complete standard run, and the run says what context would go deeper.
func TestDepthSmallContextServer(t *testing.T) {
	f, clk := newFake(3000, 80, 8192, 1)
	var lines *[]string
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) {
		lines = eventLines(c)
		c.ContextHint = func(_, _, want int) string { return "restart it with --ctx-size " + itoa(want) }
	})
	wantDepths(t, run, 4096)
	if !run.Complete {
		t.Fatal("a small context is not a failure")
	}
	s := run.DepthStop
	if s == nil || s.Reason != schema.StopServerContext || s.Depth != 16384 || s.SetContext != 262144 {
		t.Fatalf("depth_stop = %+v", s)
	}
	if !hasLine(*lines, "8192 tokens per request", "16k, 32k, 64k, 128k, 256k", "--ctx-size 262144") {
		t.Fatalf("no context line in %q", *lines)
	}
	if err := run.Validate(); err != nil && strings.Contains(err.Error(), "depth") {
		t.Fatalf("document does not validate: %v", err)
	}
}

// The model's own limit is not something a server flag fixes.
func TestDepthModelContextStop(t *testing.T) {
	f, clk := newFake(3000, 80, 40960, 1)
	model := schema.ModelInfo{Evidence: schema.ModelEvidence{GGUF: &schema.GGUFInfo{ContextLength: 40960}}}
	var lines *[]string
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, model, func(c *Config) { lines = eventLines(c) })
	wantDepths(t, run, 4096, 16384, 32768) // no extra level at 40k
	if s := run.DepthStop; s == nil || s.Reason != schema.StopModelContext || s.SetContext != 0 {
		t.Fatalf("depth_stop = %+v", s)
	}
	if hasLine(*lines, "cannot be tested") {
		t.Fatalf("advised a larger context than the model supports: %q", *lines)
	}
}

// The context of one slot decides, and levels within the slots run although an estimate would refuse them.
func TestDepthAndConcurrencyMultiSlotServer(t *testing.T) {
	f, clk := newFake(3000, 80, 32768, 4) // 4 slots of 32k: 128k in total
	hw := schema.Hardware{GPUs: []schema.GPU{{Vendor: "nvidia", VRAMGB: 8}}, RAM: schema.RAM{TotalGB: 16}}
	model := schema.ModelInfo{Evidence: schema.ModelEvidence{GGUF: &schema.GGUFInfo{
		WeightBytes: 6e9, KVBytesPerToken: 256 * 1024, ContextLength: 262144}}}
	run := sweepRun(t, f, clk, schema.ProfileStandard, hw, model, nil)
	wantDepths(t, run, 4096, 16384, 32768)
	if f.maxPrompt()+depthGenTokens > 32768 {
		t.Fatalf("a request of %d+%d tokens does not fit one slot", f.maxPrompt(), depthGenTokens)
	}
	for _, c := range []int{1, 2, 4} {
		if r, ok := concResult(run, c); !ok || r.Skipped != nil {
			t.Errorf("c=%d is within the slots and must run: %+v", c, r)
		}
	}
	if r, _ := concResult(run, 8); r.Skipped == nil || *r.Skipped != schema.SkipSlots {
		t.Errorf("c=8 = %+v, want slots", r)
	}
}

// A context equal to a level is tested at that level, a little shorter, and recorded as such.
func TestDepthEqualToContext(t *testing.T) {
	for _, tokenize := range []bool{true, false} {
		f, clk := newFake(3000, 80, 16384, 1)
		f.tokenize = tokenize
		run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, nil)
		wantDepths(t, run, 4096, 16384)
		p := perfByTest(run)["pp@d16384"]
		if p.Depth != 16384 || p.DepthActual >= 16384-depthGenTokens || p.DepthActual < 15800 || p.TTFTms == nil {
			t.Fatalf("tokenize=%v: %+v", tokenize, p)
		}
	}
	// 4k is the tightest level: the fixed overhead weighs most there
	f, clk := newFake(3000, 80, 4096, 1)
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, nil)
	wantDepths(t, run, 4096)
}

// A slow machine is warned about, never cut short: 30 tok/s completes every level its context allows.
func TestDepthSlowMachineCompletesWithWarning(t *testing.T) {
	f, clk := newFake(30, 5, 20480, 1)
	f.ppDecay, f.tgDecay = 0, 0
	var lines *[]string
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) { lines = eventLines(c) })
	wantDepths(t, run, 4096, 16384)
	for _, d := range []string{"pp@d4096", "pp@d16384"} {
		if p := perfByTest(run)[d]; p.PP == nil || math.Abs(p.PP.Median-30) > 1 || len(p.Reps) != 2 {
			t.Fatalf("%s = %+v", d, p)
		}
	}
	if s := run.DepthStop; s == nil || s.Reason != schema.StopServerContext || s.Depth != 32768 {
		t.Fatalf("depth_stop = %+v", s)
	}
	for _, s := range run.Skips {
		if s.Reason == schema.SkipSlowPrefill {
			t.Fatalf("a slow prefill must not skip anything: %+v", s)
		}
	}
	// 4k: 2 x (137 s + 26 s); 16k: 2 x (546 s + 26 s)
	if !hasLine(*lines, "depth tests: 4k 5 min (2 runs), 16k 19 min (2 runs); total about 24 min") {
		t.Fatalf("no time per depth in %q", *lines)
	}
	if !hasLine(*lines, "up to 16k", "about 24 min on this machine", "press Ctrl-C once", "--max-context 4096 (about 5 min)") {
		t.Fatalf("no warning in %q", *lines)
	}
}

// Prefill that gets much slower with length does not stop the sweep either.
func TestDepthSlowdownDoesNotStop(t *testing.T) {
	f, clk := newFake(600, 40, 262144, 1)
	f.ppDecay = 3
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, nil)
	wantDepths(t, run, DeepLevels...)
	if !run.Complete || run.DepthStop != nil {
		t.Fatalf("complete=%v depth_stop=%+v", run.Complete, run.DepthStop)
	}
	if p := perfByTest(run)["pp@d262144"]; p.PP.Median > 60 {
		t.Fatalf("the test proves nothing at %v tok/s", p.PP.Median)
	}
}

// A machine that uses up the cap in an earlier phase still gets its depth tests.
func TestDepthRunsAfterTheCap(t *testing.T) {
	f, clk := newFake(3000, 80, 8192, 1)
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) {
		c.Phases[P5] = cappedPhase{}
	})
	wantDepths(t, run, 4096)
	if run.Complete || run.Fidelity != nil {
		t.Fatalf("complete=%v fidelity=%v: only the depth sweep may follow the cap", run.Complete, run.Fidelity)
	}
	// The concurrency levels did not run, and the run says so.
	want := len(Profiles(schema.ProfileStandard).ConcLevels)
	if len(run.Concurrency) != want || len(run.ConcurrencyPlan) != want {
		t.Fatalf("%d levels and %d plan entries recorded, want %d", len(run.Concurrency), len(run.ConcurrencyPlan), want)
	}
	for _, c := range run.Concurrency {
		if c.Skipped == nil || *c.Skipped != schema.SkipBudget {
			t.Fatalf("c=%d: skipped=%v, want budget", c.C, c.Skipped)
		}
	}
}

type cappedPhase struct{}

func (cappedPhase) ID() string                      { return P5 }
func (cappedPhase) Run(context.Context, *Env) error { return ErrCap }

func TestQuickStaysShort(t *testing.T) {
	f, clk := newFake(3000, 80, 262144, 1)
	run := sweepRun(t, f, clk, schema.ProfileQuick, schema.Hardware{}, schema.ModelInfo{}, nil)
	wantDepths(t, run, 4096)
	if run.DepthStop != nil {
		t.Fatalf("depth_stop = %+v", run.DepthStop)
	}
}

func TestDepthMaxContextIsAUserLimit(t *testing.T) {
	f, clk := newFake(30, 5, 262144, 1)
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) { c.MaxContext = 4096 })
	wantDepths(t, run, 4096)
	if s := run.DepthStop; s == nil || s.Reason != schema.StopRestricted || s.Depth != 16384 {
		t.Fatalf("depth_stop = %+v", s)
	}
}

// interruptAdapter acts as a user pressing Ctrl-C during the n-th prompt longer than `over` tokens.
type interruptAdapter struct {
	*fakeAdapter
	over, n int
	press   func()
}

func (a *interruptAdapter) Complete(ctx context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	if len(promptText(r)) > a.over*fakeCharsPerTok10/10 {
		if a.n--; a.n == 0 {
			a.press()
			<-ctx.Done()
			return adapters.GenResult{}, ctx.Err()
		}
	}
	return a.fakeAdapter.Complete(ctx, r)
}

const fakeCharsPerTok10 = 37

func TestCtrlCEndsOnlyTheDepthTests(t *testing.T) {
	for _, c := range []struct {
		name         string
		over, n      int
		want         []int
		stop         int
		partialDepth int // a depth that keeps one of its two repetitions
	}{
		{"during 32k", 30000, 1, []int{4096, 16384}, 32768, 0},
		{"second repetition of 16k", 15000, 2, []int{4096, 16384}, 32768, 16384},
		{"during the first depth", 3500, 1, nil, 4096, 0},
	} {
		f, clk := newFake(3000, 80, 262144, 8)
		sw := &DepthSwitch{}
		if sw.Stop() {
			t.Fatal("nothing to stop before the sweep")
		}
		again := true
		a := &interruptAdapter{fakeAdapter: f, over: c.over, n: c.n, press: func() {
			if !sw.Stop() {
				t.Errorf("%s: the sweep did not accept the stop", c.name)
			}
			again = sw.Stop()
		}}
		run, err := New(Config{Adapter: a, Profile: schema.ProfileStandard, Clock: clk, RunID: "int", Phases: markerPhases(), DepthSwitch: sw}).Run(context.Background())
		if err != nil || !run.Complete || run.Failure != nil {
			t.Fatalf("%s: err=%v complete=%v failure=%+v", c.name, err, run.Complete, run.Failure)
		}
		if again {
			t.Fatalf("%s: a second Ctrl-C must go to the run", c.name)
		}
		wantDepths(t, run, c.want...)
		if s := run.DepthStop; s == nil || s.Reason != schema.StopUser || s.Depth != c.stop {
			t.Fatalf("%s: depth_stop = %+v", c.name, s)
		}
		if c.partialDepth > 0 {
			if p := perfByTest(run)["pp@d"+itoa(c.partialDepth)]; len(p.Reps) != 1 || p.PP == nil {
				t.Fatalf("%s: %+v", c.name, p)
			}
		}
		if r, ok := concResult(run, 8); !ok || r.Skipped != nil {
			t.Fatalf("%s: the run must go on with concurrency", c.name)
		}
		if err := run.Validate(); err != nil && strings.Contains(err.Error(), "depth") {
			t.Fatalf("%s: %v", c.name, err)
		}
	}
}

// Stopping the whole run during the sweep works as before.
func TestSecondCtrlCStopsTheRun(t *testing.T) {
	f, clk := newFake(3000, 80, 262144, 8)
	ctx, cancel := context.WithCancel(context.Background())
	a := &interruptAdapter{fakeAdapter: f, over: 30000, n: 1, press: cancel}
	run, err := New(Config{Adapter: a, Profile: schema.ProfileStandard, Clock: clk, RunID: "int", Phases: markerPhases(), DepthSwitch: &DepthSwitch{}}).Run(ctx)
	if !errors.Is(err, context.Canceled) || run.Complete || len(run.Concurrency) != 0 {
		t.Fatalf("err=%v complete=%v", err, run.Complete)
	}
}

// Depth tests that would outlast the upload challenge are announced early and not started.
func TestDepthStopsForUploadDeadline(t *testing.T) {
	f, clk := newFake(420, 40, 262144, 8)
	f.ppDecay, f.tgDecay = 0, 0
	by := clk.Now().Add(30 * time.Minute)
	var lines *[]string
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) {
		lines = eventLines(c)
		c.UploadBy = by
	})
	wantDepths(t, run, 4096, 16384, 32768, 65536, 131072)
	if s := run.DepthStop; s == nil || s.Reason != schema.StopUploadDeadline || s.Depth != 262144 {
		t.Fatalf("depth_stop = %+v", s)
	}
	if clk.Now().After(by.Add(-uploadMargin)) || !run.Complete {
		t.Fatalf("ended %v, deadline %v, complete=%v", clk.Now(), by, run.Complete)
	}
	first := -1
	for i, l := range *lines {
		if strings.Contains(l, "depth tests will stop after 128k") {
			first = i
			break
		}
	}
	if first < 0 || !hasLine((*lines)[first:], "depth 4k, run 1") {
		t.Fatalf("not announced before the sweep: %q", *lines)
	}
}

// There is no estimate before P3 has measured prefill and decode, and it is close afterwards.
func TestTimeLeft(t *testing.T) {
	f, clk := newFake(420, 40, 262144, 8)
	f.ppDecay, f.tgDecay = 0, 0
	type seen struct {
		ev Event
		at time.Time
	}
	var evs []seen
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) {
		c.Progress = func(e Event) { evs = append(evs, seen{e, clk.Now()}) }
	})
	end := clk.Now()
	if !run.Complete {
		t.Fatal("incomplete")
	}
	announced := false
	for _, s := range evs {
		switch s.ev.Phase {
		case P0, P1, P2:
			if s.ev.LeftKnown {
				t.Fatalf("an estimate before any speed was measured: %+v", s.ev)
			}
			continue
		case P3b:
			if !s.ev.LeftKnown {
				t.Fatalf("no estimate during the sweep: %+v", s.ev)
			}
			real := end.Sub(s.at)
			if d := (s.ev.Left - real).Abs(); d > real/5+30*time.Second {
				t.Errorf("%s: %v left, really %v", s.ev.Msg, s.ev.Left, real)
			}
		}
		if s.ev.Kind == "note" && strings.HasPrefix(s.ev.Msg, "time left: about") {
			announced = strings.Contains(s.ev.Msg, "depth sweep") && s.ev.Phase == P3
		}
	}
	if !announced {
		t.Fatal("the run's time was not announced after the speed tests")
	}
}

func TestMeterFollowsThePace(t *testing.T) {
	clk := newSimClock()
	e := &Env{Clock: clk}
	m := e.Meter(10, 100*time.Second, 1)
	if m.Left() != 100*time.Second {
		t.Fatalf("start: %v", m.Left())
	}
	clk.AdvanceTo(clk.Now().Add(100 * time.Second))
	m.Step(5) // twice as slow as predicted
	if m.Left() != 100*time.Second {
		t.Fatalf("after half: %v", m.Left())
	}
	m.Step(10)
	if m.Left() != 0 {
		t.Fatalf("end: %v", m.Left())
	}
}

// A 256k server is measured to the end although that takes longer than the profile's cap, and the phases after the
// sweep lose nothing by it.
func TestDepth256kRunsPastTheCap(t *testing.T) {
	f, clk := newFake(420, 40, 262144, 8)
	f.ppDecay, f.tgDecay = 0, 0
	var lines *[]string
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) { lines = eventLines(c) })
	wantDepths(t, run, DeepLevels...)
	if capS := Profiles(schema.ProfileStandard).Cap.Seconds(); run.DurationS <= capS {
		t.Fatalf("duration %.0f s does not exceed the %.0f s cap: the test proves nothing", run.DurationS, capS)
	}
	if !run.Complete || run.DepthStop != nil {
		t.Fatalf("complete=%v depth_stop=%+v", run.Complete, run.DepthStop)
	}
	for _, c := range []int{1, 2, 4, 8} {
		if r, ok := concResult(run, c); !ok || r.Skipped != nil {
			t.Errorf("c=%d lost to the depth sweep: %+v", c, r)
		}
	}
	if !hasLine(*lines, "depth tests: 4k", "256k 10 min", "total about") {
		t.Fatalf("predicted time not printed: %q", *lines)
	}
	p := perfByTest(run)["pp@d262144"]
	if math.Abs(p.PP.Median-420) > 5 || p.PrefillInterval == nil || math.Abs(p.PrefillInterval.PP-420) > 5 {
		t.Fatalf("pp@d262144 = %+v interval %+v", p.PP, p.PrefillInterval)
	}
	if p.PrefillInterval.FromTokens < 120000 || p.PrefillInterval.ToTokens != p.DepthActual {
		t.Fatalf("interval = %+v", p.PrefillInterval)
	}
}

// The planner's clock: time spent in the untimed task phase and in the sweep must not be charged to a phase.
func TestPlannerPausedAndExtraTime(t *testing.T) {
	clk := newSimClock()
	p := NewPlanner(clk, Profiles(schema.ProfileStandard))
	pass := func(d time.Duration) { clk.AdvanceTo(clk.Now().Add(d)) }
	p.BeginPhase(P7)
	p.Pause()
	pass(20 * time.Minute)
	p.Resume()
	p.EndPhase()
	p.BeginPhase(P3b)
	if got := p.Remaining(); got != 210*time.Second { // P7's unused budget rolls over
		t.Fatalf("remaining after a paused task phase = %v, want 3m30s", got)
	}
	left := p.HardRemaining()
	p.BeginExtra()
	pass(50 * time.Minute)
	if p.CapReached() || p.HardRemaining() != left {
		t.Fatal("the cap must not cut the sweep")
	}
	p.EndExtra()
	if p.HardRemaining() != left || p.Remaining() != 210*time.Second {
		t.Fatalf("the sweep was charged: cap %v -> %v, phase %v", left, p.HardRemaining(), p.Remaining())
	}
}

// Ollama cuts a prompt that exceeds its context without an error. That is not a measurement at that depth.
func TestDepthNotReachedIsNotPublished(t *testing.T) {
	f, clk := newFake(3000, 80, 0, 1)
	trunc := &truncatingAdapter{fakeAdapter: f, at: 8192}
	r := New(Config{Adapter: trunc, Profile: schema.ProfileStandard, Clock: clk, RunID: "trunc"})
	run, _ := r.Run(context.Background())
	wantDepths(t, run, 4096)
	p, _ := depthResult(run, 16384)
	if p.Skipped == nil || *p.Skipped != schema.SkipDepthNotReached || len(p.Reps) != 0 {
		t.Fatalf("d16384 = %+v", p)
	}
	if s := run.DepthStop; s == nil || s.Reason != schema.StopNotReached || s.Depth != 16384 {
		t.Fatalf("depth_stop = %+v", s)
	}
	if !run.Complete {
		t.Fatal("not an engine failure")
	}
}

type truncatingAdapter struct {
	*fakeAdapter
	at int
}

func (a *truncatingAdapter) Complete(ctx context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	res, err := a.fakeAdapter.Complete(ctx, r)
	res.PromptTokens = min(res.PromptTokens, a.at)
	return res, err
}

// An engine that reports its context only once the model is loaded (Ollama) is asked again after warmup.
func TestContextReadAfterWarmup(t *testing.T) {
	f, clk := newFake(3000, 80, 32768, 1)
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, nil)
	first := f.probes
	late := &lateContext{fakeAdapter: f, from: first}
	r := New(Config{Adapter: late, Profile: schema.ProfileStandard, Clock: clk, RunID: "late"})
	run, _ = r.Run(context.Background())
	if run.Engine.NCtx != 32768 {
		t.Fatalf("n_ctx = %d after warmup", run.Engine.NCtx)
	}
	wantDepths(t, run, 4096, 16384, 32768)
}

type lateContext struct {
	*fakeAdapter
	from int
}

func (l *lateContext) Probe(ctx context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	ei, mi, err := l.fakeAdapter.Probe(ctx)
	if l.probes == l.from+1 {
		ei.NCtx = 0
	}
	return ei, mi, err
}

// hangingAdapter never answers, as an engine stuck in a prefill.
type hangingAdapter struct{ *fakeAdapter }

func (hangingAdapter) Complete(ctx context.Context, _ adapters.GenRequest) (adapters.GenResult, error) {
	<-ctx.Done()
	return adapters.GenResult{}, ctx.Err()
}

// Only a hang ends a request: the ceiling follows the prediction.
func TestHangCeiling(t *testing.T) {
	for _, c := range []struct{ predicted, want time.Duration }{
		{2 * time.Second, 15 * time.Minute}, {146 * time.Minute, 876 * time.Minute}, {0, hangUnknown},
	} {
		if got := hangCeiling(c.predicted); got != c.want {
			t.Errorf("ceiling(%v) = %v, want %v", c.predicted, got, c.want)
		}
	}
	f, clk := newFake(3000, 80, 262144, 1)
	e := &Env{Adapter: hangingAdapter{f}, Run: &schema.Run{}, Planner: NewPlanner(clk, Profiles(schema.ProfileStandard)), RunID: "x"}
	if _, _, err := e.sendWithin(context.Background(), "p", 1, 1, 20*time.Millisecond); !errors.Is(err, errHung) {
		t.Fatalf("hung engine: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := e.sendWithin(ctx, "p", 1, 1, time.Minute); !errors.Is(err, context.Canceled) {
		t.Fatalf("interrupt: %v", err)
	}
}

func TestHungDepthEndsTheSweepOnly(t *testing.T) {
	f, clk := newFake(3000, 80, 262144, 1)
	f.failReq = func(r adapters.GenRequest) error {
		if len(promptText(r)) > 30000*fakeCharsPerTok10/10 {
			return errHung
		}
		return nil
	}
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, nil)
	wantDepths(t, run, 4096, 16384)
	if s := run.DepthStop; s == nil || s.Reason != schema.StopSafetyCeiling || s.Depth != 32768 {
		t.Fatalf("depth_stop = %+v", s)
	}
	if r, ok := concResult(run, 1); !ok || r.Skipped != nil {
		t.Fatal("concurrency must still run")
	}
}

func TestMemoryEstimateUsesKVTypeWindowAndSaysWhatItAssumed(t *testing.T) {
	run := &schema.Run{Hardware: schema.Hardware{GPUs: []schema.GPU{{VRAMGB: 24}}},
		Model: schema.ModelInfo{Evidence: schema.ModelEvidence{GGUF: &schema.GGUFInfo{WeightBytes: 8e9, KVBytesPerToken: 100_000}}}}
	e := &Env{Run: run}
	kv := func() float64 { return e.fitsDepth(100_000, 0).NeedGB - 8 - depthScratchGB }
	near := func(name string, got, want float64) {
		t.Helper()
		if math.Abs(got-want) > 0.02 {
			t.Errorf("%s: KV %.2f GB, want %.2f", name, got, want)
		}
	}
	near("f16", kv(), 10)
	run.Engine.Flags = map[string]any{"kv_cache_type_k": "q8_0", "kv_cache_type_v": "q8_0"}
	near("q8_0", kv(), 10*34.0/64)
	run.Engine.Flags = map[string]any{"kv_cache_type_k": "q8_0"}
	near("q8_0 keys only", kv(), 10*(34.0/32+2)/4)
	run.Engine.Flags, run.Engine.FlagsExtra = nil, map[string]any{"kv": "int8"}
	near("int8", kv(), 5)
	run.Engine.FlagsExtra = nil
	run.Model.Evidence.GGUF.KVSlidingBytesPerToken, run.Model.Evidence.GGUF.KVSlidingWindow = 80_000, 1024
	near("sliding", kv(), 2+80_000*1536/1e9)

	run.Model.Evidence.GGUF = nil
	if v := e.fitsDepth(262144, 128); !strings.Contains(v.Detail, "KV geometry unknown") {
		t.Errorf("an assumed geometry must be named: %q", v.Detail)
	}
}

func TestLaunchFit(t *testing.T) {
	gpu := []schema.GPU{{Vendor: "nvidia", VRAMGB: 24}}
	hybrid := &schema.GGUFInfo{KVBytesPerToken: 25344}
	if need, budget, ok := LaunchFit(hybrid, 8e9, gpu, 262144); !ok {
		t.Fatalf("hybrid at 256k should fit: %.1f of %.1f", need, budget)
	}
	if _, _, ok := LaunchFit(&schema.GGUFInfo{KVBytesPerToken: 262144}, 8e9, gpu, 262144); ok {
		t.Fatal("64 GB of KV cannot fit")
	}
	if _, _, ok := LaunchFit(&schema.GGUFInfo{}, 8e9, gpu, 8192); ok {
		t.Fatal("unknown geometry must not count as fitting")
	}
}

// sparseAdapter has no tokenizer, and the text behind the decode tests has fewer tokens per letter than the calibration text.
type sparseAdapter struct {
	*fakeAdapter
	share float64 // of the tokens the client expects
	at    int     // the engine cuts longer prompts, 0 = never
	deep  int     // requests at a depth
}

func (a *sparseAdapter) Complete(ctx context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	res, err := a.fakeAdapter.Complete(ctx, r)
	if r.MaxTokens == depthGenTokens && res.PromptTokens > 3000 {
		a.deep++
		res.PromptTokens = int(a.share * float64(res.PromptTokens))
	}
	if a.at > 0 {
		res.PromptTokens = min(res.PromptTokens, a.at)
	}
	return res, err
}

// Without a tokenizer the client estimates the length. A wrong estimate is corrected with one more request; a prompt that the engine cuts is not.
func TestDepthCorrectsAWrongEstimate(t *testing.T) {
	for _, c := range []struct {
		name      string
		share     float64
		at, deep  int
		published bool
	}{{"estimate 9% off", 0.91, 0, 2, true}, {"engine cuts", 1, 3700, 2, false}, {"far off", 0.5, 0, 1, false}} {
		f, clk := newFake(3000, 80, 0, 1)
		f.tokenize = false
		a := &sparseAdapter{fakeAdapter: f, share: c.share, at: c.at}
		r := New(Config{Adapter: a, Profile: schema.ProfileQuick, Clock: clk, RunID: "sparse"})
		run, _ := r.Run(context.Background())
		p, _ := depthResult(run, 4096)
		if got := p.Skipped == nil; got != c.published {
			t.Errorf("%s: published %v, want %v", c.name, got, c.published)
		}
		if a.deep != c.deep {
			t.Errorf("%s: %d requests, want %d", c.name, a.deep, c.deep)
		}
		if c.published && math.Abs(float64(p.DepthActual)-4096) > 0.03*4096 {
			t.Errorf("%s: measured at %d tokens", c.name, p.DepthActual)
		}
	}
}
