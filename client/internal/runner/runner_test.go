package runner

import (
	"context"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

func doRun(t *testing.T, f *fakeAdapter, clk *simClock, p schema.Profile) *schema.Run {
	t.Helper()
	r := New(Config{Adapter: f, Profile: p, Clock: clk, RunID: "test"})
	run, err := r.Run(context.Background())
	if err != nil {
		t.Logf("run err: %v", err)
	}
	return run
}

func perfByTest(run *schema.Run) map[string]schema.PerfResult {
	m := map[string]schema.PerfResult{}
	for _, p := range run.Perf {
		m[p.Test] = p
	}
	return m
}

func expectedTests(p schema.Profile, nctx int) []string {
	def := Profiles(p)
	var out []string
	for _, it := range PerfItems(def) {
		out = append(out, it.Tests...)
	}
	return out
}

func checkSanity(t *testing.T, run *schema.Run, p schema.Profile) {
	t.Helper()
	got := perfByTest(run)
	for _, id := range expectedTests(p, 0) {
		pr, ok := got[id]
		if !ok {
			t.Errorf("perf test %s missing", id)
			continue
		}
		if pr.Skipped == nil && len(pr.Reps) == 0 {
			t.Errorf("%s neither measured nor skipped", id)
		}
		if pr.Skipped != nil {
			found := false
			for _, s := range run.Skips {
				found = found || (s.Test == id && s.Reason == *pr.Skipped)
			}
			if !found {
				t.Errorf("skip of %s not recorded in Skips", id)
			}
		}
	}
	if len(run.Perf) != len(got) {
		t.Errorf("duplicate perf results: %d vs %d", len(run.Perf), len(got))
	}
	// The cap stops new work; a request already in flight may finish (§10 rule 5).
	if limit := Profiles(p).Cap.Seconds() * 1.02; run.DurationS > limit {
		t.Errorf("duration %.0fs exceeds cap %.0fs", run.DurationS, limit)
	}
}

func TestFastEngine(t *testing.T) {
	f, clk := newFake(3000, 80, 262144, 8)
	f.native = true
	f.jsonOK = true
	run := doRun(t, f, clk, schema.ProfileStandard)
	checkSanity(t, run, schema.ProfileStandard)
	if !run.Complete {
		t.Fatal("expected complete run")
	}
	for _, s := range run.Skips {
		t.Errorf("unexpected skip %+v", s)
	}
	m := perfByTest(run)
	tg := m["tg128"]
	if tg.TG == nil || tg.TG.N != 3 || tg.TimingSource != "native" {
		t.Fatalf("tg128 %+v", tg)
	}
	if m["tg128@d32768"].TG.Median >= tg.TG.Median {
		t.Fatal("expected depth decay")
	}
	if len(run.Concurrency) != 4 {
		t.Fatalf("conc %d", len(run.Concurrency))
	}
	var c1, c8 schema.ConcurrencyResult
	for _, c := range run.Concurrency {
		if c.C == 1 {
			c1 = c
		}
		if c.C == 8 {
			c8 = c
		}
	}
	if c8.AggTG <= c1.AggTG {
		t.Fatalf("aggregate should scale: %v vs %v", c1.AggTG, c8.AggTG)
	}
	if len(run.Scenarios) != 1 || len(run.EngineChecks) != 3 {
		t.Fatalf("%d scenarios and %d engine checks, want the chat, and three checks", len(run.Scenarios), len(run.EngineChecks))
	}
	if run.Engine.NCtx != 262144 {
		t.Fatal("engine probe")
	}
}

func TestSlowCPUEngine(t *testing.T) {
	f, clk := newFake(20, 3, 8192, 1)
	f.ppDecay, f.tgDecay = 0.1, 0.1
	run := doRun(t, f, clk, schema.ProfileStandard)
	checkSanity(t, run, schema.ProfileStandard)
	m := perfByTest(run)
	for _, id := range []string{"pp@d16384", "tg128@d16384", "pp@d32768", "tg128@d32768"} {
		if m[id].Skipped == nil || *m[id].Skipped != schema.SkipCtx {
			t.Errorf("%s should be skipped ctx: %+v", id, m[id].Skipped)
		}
	}
	for _, c := range run.Concurrency {
		if c.C > 1 && (c.Skipped == nil || *c.Skipped != schema.SkipSlots) {
			t.Errorf("c=%d should be skipped slots", c.C)
		}
	}
	if m["tg128"].Skipped != nil || m["pp512"].Skipped != nil {
		t.Error("required base tests must run")
	}
	// 3 tok/s: three optional/required things cannot all fit; some budget skip or rep reduction must show up
	budget := 0
	for _, s := range run.Skips {
		if s.Reason == schema.SkipBudget {
			budget++
		}
	}
	reduced := m["pp2048"].Skipped == nil && len(m["pp2048"].Reps) < 3
	if budget == 0 && !reduced {
		t.Error("expected budget pressure on a 3 tok/s engine")
	}
	t.Logf("duration %.0fs complete=%v skips=%v", run.DurationS, run.Complete, run.Skips)
}

func TestCapNeverExceeded(t *testing.T) {
	for _, speeds := range [][2]float64{{5, 0.5}, {20, 3}, {50, 1}, {10000, 400}} {
		for _, p := range []schema.Profile{schema.ProfileQuick, schema.ProfileStandard} {
			f, clk := newFake(speeds[0], speeds[1], 131072, 4)
			f.ppDecay, f.tgDecay = 1.5, 1.5 // far worse than the planner's linear prior
			// The depth sweep has its own time; every other phase together must stay under the cap.
			run := sweepRun(t, f, clk, p, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) { c.Phases = nil; c.MaxContext = 1 })
			// The hard cap stops new work, but a request already in flight is allowed to finish
			// (BENCHMARK_SPEC §10 rule 5), so allow a small overshoot.
			if limit := Profiles(p).Cap.Seconds() * 1.02; run.DurationS > limit {
				t.Errorf("%v %s: duration %.0f > cap %.0f", speeds, p, run.DurationS, limit)
			}
			checkSanity(t, run, p)
		}
	}
}

func TestNoTokenizeCalibration(t *testing.T) {
	f, clk := newFake(2000, 60, 32768, 4)
	f.tokenize = false
	f.raw = false // chat path
	run := doRun(t, f, clk, schema.ProfileQuick)
	checkSanity(t, run, schema.ProfileQuick)
	pp := perfByTest(run)["pp512"]
	if len(pp.Reps) == 0 {
		t.Fatal("no pp512")
	}
	// reported prompt tokens (usage) within 5% of 512 after calibration
	if n := pp.Reps[0].PromptTokens; n < 486 || n > 538 {
		t.Fatalf("prompt tokens %d", n)
	}
}

func TestMetricMath(t *testing.T) {
	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	at := func(ms int) time.Time { return t0.Add(time.Duration(ms) * time.Millisecond) }
	res := adapters.GenResult{
		PromptTokens: 1000, CompletionTokens: 11,
		T0: t0, TFirst: at(500), TLast: at(1500),
	}
	// first token at 500ms, then 10 tokens: 9 single chunks every 100ms + last chunk of 1 token... use 2 tokens in one 200ms chunk
	res.Chunks = []adapters.ChunkMark{{At: at(500), Tokens: 1}}
	for i := 1; i <= 6; i++ {
		res.Chunks = append(res.Chunks, adapters.ChunkMark{At: at(500 + 100*i), Tokens: 1})
	}
	res.Chunks = append(res.Chunks, adapters.ChunkMark{At: at(1500), Tokens: 2}) // gap 400ms over 2 tokens
	rep := Measure(res, MeasureOpts{})
	near := func(name string, got, want float64) {
		if d := got - want; d > 1e-6 || d < -1e-6 {
			t.Errorf("%s = %v want %v", name, got, want)
		}
	}
	near("ttft", rep.TTFTms, 500)
	near("e2e", rep.E2Ems, 1500)
	near("pp_client", rep.PPClient, 2000)
	near("tg_client", rep.TGClient, 10)
	// gaps: six 100ms, then 2x200ms => p50 = 100
	near("itl_p50", rep.ITLp50ms, 100)
	if rep.ITLp99ms < 199 || rep.ITLp99ms > 201 {
		t.Errorf("itl p99 %v", rep.ITLp99ms)
	}
	if rep.PPNative != nil {
		t.Error("no native expected")
	}

	res.Native = &adapters.NativeTimings{PPTokPerSec: 2500, GenTokens: 11, GenMs: 800}
	rep = Measure(res, MeasureOpts{})
	pp, tg := Reported(rep)
	near("native pp", pp, 2500)
	near("native tg (derived from GenMs)", tg, 11/0.8)

	// a deep prompt is reported over the whole prompt, and a good native rate is kept (suite 2.0)
	rep = Measure(adapters.GenResult{PromptTokens: 16384, T0: t0, TFirst: at(18350), TLast: at(18350),
		Native: &adapters.NativeTimings{PromptTokens: 16384, PPTokPerSec: 1000}}, MeasureOpts{Kind: "pair"})
	near("whole-prompt pp", rep.PPClient, 16384/18.35)
	if rep.PPNative == nil || *rep.PPNative != 1000 {
		t.Errorf("good native prefill rate rejected: %v", rep.PPNative)
	}

	st := Stats([]float64{3, 1, 2, 10})
	if st.Median != 2.5 || st.Min != 1 || st.Max != 10 || st.N != 4 || st.Stdev < 4.0 || st.Stdev > 4.1 {
		t.Errorf("stats %+v", st)
	}
	if Stats(nil) != nil {
		t.Error("nil stats")
	}
}

func TestPlannerRules(t *testing.T) {
	clk := newSimClock()
	def := Profiles(schema.ProfileStandard)
	p := NewPlanner(clk, def)
	p.SetBaseline(1000, 50)

	// rollover: finish P2 (15s budget) instantly -> P3 gets 240+15(+P0..P1 leftovers)
	p.BeginPhase(P0)
	p.EndPhase()
	p.BeginPhase(P1)
	p.EndPhase()
	p.BeginPhase(P2)
	p.EndPhase()
	p.BeginPhase(P3)
	if want := 150*time.Second + 105*time.Second; p.PhaseBudget() != want {
		t.Fatalf("rollover budget %v want %v", p.PhaseBudget(), want)
	}

	// required item predicted beyond 2x phase budget is skipped; within it is run with fewer reps
	huge := Item{ID: "h", Required: true, Reps: 3, Cost: 20 * time.Minute}
	if d := p.Plan(huge, 0); d.Run || d.Reason != schema.SkipBudget {
		t.Fatalf("huge required: %+v", d)
	}
	big := Item{ID: "b", Required: true, Reps: 3, Cost: 200 * time.Second}
	if d := p.Plan(big, 0); !d.Run || d.Reps != 1 {
		t.Fatalf("big required: %+v", d)
	}
	opt := Item{ID: "o", Reps: 3, Cost: 100 * time.Second}
	if d := p.Plan(opt, 0); !d.Run || d.Reps != 2 { // P3 budget 150s + 105s rollover
		t.Fatalf("opt: %+v", d)
	}
	// reserve for required items squeezes optional ones
	if d := p.Plan(opt, 300*time.Second); d.Run && d.Reps == 3 {
		t.Fatalf("reserve ignored: %+v", d)
	}
	// hard cap
	clk.AdvanceTo(clk.Now().Add(def.Cap))
	if d := p.Plan(Item{Required: true, Reps: 1, Cost: time.Second}, 0); d.Run {
		t.Fatal("cap must stop everything")
	}

	// depth decay refinement
	q := NewPlanner(newSimClock(), def)
	q.SetBaseline(1000, 100)
	q.ObserveTG(16384, 50)
	if r := q.TGRate(16384); r < 49 || r > 51 {
		t.Fatalf("refined tg(16384)=%v", r)
	}
	if q.TGRate(8192) <= q.TGRate(16384) {
		t.Fatal("monotone decay")
	}
}

func TestItemsPerFamily(t *testing.T) {
	cases := []struct {
		b, c time.Duration
		n    int
		want int
	}{
		{210 * time.Second, 5 * time.Second, 6, 8},
		{600 * time.Second, 1 * time.Second, 4, 40},
		{300 * time.Second, 5 * time.Second, 3, 20},
	}
	for _, c := range cases {
		if got := ItemsPerFamily(c.b, c.c, c.n); got != c.want {
			t.Errorf("%v %v %d: %d want %d", c.b, c.c, c.n, got, c.want)
		}
	}
}

type recPhase struct {
	id  string
	ran *[]string
}

func (r recPhase) ID() string { return r.id }
func (r recPhase) Run(context.Context, *Env) error {
	*r.ran = append(*r.ran, r.id)
	return nil
}

func TestPluggablePhases(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 4)
	var ran []string
	r := New(Config{Adapter: f, Profile: schema.ProfileQuick, Clock: clk,
		Phases: map[string]Phase{P1: recPhase{P1, &ran}, P6: recPhase{P6, &ran}}})
	if _, err := r.Run(context.Background()); err != nil {
		t.Fatal(err)
	}
	if len(ran) != 2 || ran[0] != P1 || ran[1] != P6 {
		t.Fatalf("ran %v", ran)
	}
}
