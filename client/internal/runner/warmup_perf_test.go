package runner

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/prompt"
	"github.com/inferometer/inferometer/schema"
)

// perfEnv builds the minimal Env needed to drive one P3 item directly.
func perfEnv(t *testing.T, f *fakeAdapter, p schema.Profile) (*Env, *simClock) {
	t.Helper()
	clk := newSimClock()
	busy := &busyAdapter{Adapter: f}
	def := Profiles(p)
	env := &Env{
		Adapter: busy, Clock: clk, Prompts: prompt.New(), NCtx: 65536, busy: busy,
		Profile: def, Planner: NewPlanner(clk, def), RunID: "perf-test",
		Run: &schema.Run{Perf: []schema.PerfResult{}, Skips: []schema.Skip{}, Hardware: schema.Hardware{DetectionWarnings: []string{}}},
	}
	env.Planner.BeginPhase(P3)
	return env, clk
}

func perfItem(t *testing.T, p schema.Profile, id string) Item {
	t.Helper()
	for _, it := range PerfItems(Profiles(p)) {
		if it.ID == id {
			return it
		}
	}
	t.Fatalf("perf item %q not found", id)
	return Item{}
}

// A cold engine (slow for the first seconds) must not have its cold d0 samples published. The warmup
// keeps generating past the cold window, tg128 reports the steady rate, and a deeper context is not
// faster than d0.
func TestSteadyStateWarmupProtectsDepthZero(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.coldFor, f.coldSpeed = 3*time.Second, 0.5
	warmupRequests := 0
	f.speed = func(_ int, _ int, r adapters.GenRequest) float64 {
		// Warmup windows use a 16..512-token generation; P3 uses 1 (pp) or 128 (tg/pair).
		if r.MaxTokens >= 16 && r.MaxTokens < 128 {
			warmupRequests++
		}
		return 1
	}
	run := doRun(t, f, clk, schema.ProfileQuick)
	if !run.Complete {
		t.Fatalf("cold-engine quick run did not complete: %v", run.Hardware.DetectionWarnings)
	}
	if warmupRequests < 4 {
		t.Fatalf("warmup measured only %d windows; it stopped before the cold window ended", warmupRequests)
	}
	m := perfByTest(run)
	d0, deep := m["tg128"], m["tg128@d4096"]
	if d0.TG == nil || deep.TG == nil {
		t.Fatalf("missing tg results: d0=%+v deep=%+v", d0.TG, deep.TG)
	}
	if d0.TG.Median < 70 {
		t.Fatalf("d0 median %.1f tok/s is still cold (steady rate is 80)", d0.TG.Median)
	}
	if deep.TG.Median > d0.TG.Median*1.02 {
		t.Fatalf("deeper context (%.1f) decodes faster than d0 (%.1f)", deep.TG.Median, d0.TG.Median)
	}
}

// One stalled depth rep (8x slower) must trigger extra reps; the outlier is discarded and the median
// is the steady rate, not a 100% stdev.
func TestPerfRetriesStalledDepthRep(t *testing.T) {
	f, _ := newFake(3000, 80, 65536, 8)
	slowed := false
	f.speed = func(_ int, nPrompt int, r adapters.GenRequest) float64 {
		if !slowed && r.MaxTokens == 128 && nPrompt > 16000 {
			slowed = true
			return 0.125
		}
		return 1
	}
	env, _ := perfEnv(t, f, schema.ProfileStandard)
	it := perfItem(t, schema.ProfileStandard, "d16384")
	if err := env.runPerfItem(context.Background(), it, it.Reps); err != nil {
		t.Fatalf("runPerfItem: %v", err)
	}
	pr, ok := perfByTest(env.Run)["tg128@d16384"]
	if !ok {
		t.Fatal("tg128@d16384 missing")
	}
	if pr.Skipped != nil {
		t.Fatalf("stable measurement was skipped: %v", *pr.Skipped)
	}
	if len(pr.Reps) < 3 {
		t.Fatalf("got %d reps, want at least 3 after the retry", len(pr.Reps))
	}
	if pr.TG == nil || pr.TG.Median < 60 {
		t.Fatalf("median %.1f tok/s, want the steady ~74", pr.TG.Median)
	}
	if pr.CV != nil && *pr.CV > 0.25 {
		t.Fatalf("still noisy after retry: cv=%.2f", *pr.CV)
	}
	if pr.Repeatability == schema.RepUnstable {
		t.Fatalf("retry did not stabilise the verdict: %+v", pr)
	}
}

// If d0 ends up below a deeper depth by more than the server's 15% band, it is re-measured with the
// engine warm; the published d0 is the re-measured steady rate.
func TestDepthZeroRecheckedAfterDepthSweep(t *testing.T) {
	f, _ := newFake(3000, 80, 65536, 8)
	env, _ := perfEnv(t, f, schema.ProfileQuick)
	env.Run.Perf = []schema.PerfResult{
		{Test: "tg128", Reps: []schema.Rep{{TGClient: 50}}, TG: &schema.Stat{Median: 50, N: 2}},
		{Test: "tg128@d4096", Depth: 4096, Reps: []schema.Rep{{TGClient: 80}}, TG: &schema.Stat{Median: 80, N: 1}},
	}
	env.recheckDepthZero(context.Background())
	pr := perfByTest(env.Run)["tg128"]
	if pr.Skipped != nil {
		t.Fatalf("warm re-measure was skipped: %v", *pr.Skipped)
	}
	if pr.TG == nil || pr.TG.Median < 70 {
		t.Fatalf("d0 was not re-measured: %+v", pr.TG)
	}
	if len(env.Run.Perf) != 2 {
		t.Fatalf("duplicate perf results after re-measure: %d", len(env.Run.Perf))
	}
}

// If the re-measure confirms that d0 is slower than a deeper depth, the measured value is kept and explained.
func TestDepthZeroStillSlowerIsKept(t *testing.T) {
	f, _ := newFake(3000, 80, 65536, 8)
	f.speed = func(_ int, nPrompt int, r adapters.GenRequest) float64 {
		if r.MaxTokens == 128 && nPrompt < 1000 {
			return 0.5 // d0 stays cold even after the warmup
		}
		return 1
	}
	env, _ := perfEnv(t, f, schema.ProfileQuick)
	env.Run.Perf = []schema.PerfResult{
		{Test: "tg128", Reps: []schema.Rep{{TGClient: 50}}, TG: &schema.Stat{Median: 50, N: 2}},
		{Test: "tg128@d4096", Depth: 4096, Reps: []schema.Rep{{TGClient: 80}}, TG: &schema.Stat{Median: 80, N: 1}},
	}
	env.recheckDepthZero(context.Background())
	pr := perfByTest(env.Run)["tg128"]
	if pr.Skipped != nil || pr.TG == nil || pr.TG.Median <= 0 || len(pr.Reps) < 3 {
		t.Fatalf("measured d0 was dropped: %+v", pr)
	}
	if text := strings.Join(env.Run.Hardware.DetectionWarnings, "\n"); !strings.Contains(text, "slower with an empty context") {
		t.Fatalf("warning does not explain the slow d0: %s", text)
	}
}

// Drafting speed depends on the text, so a faster deep context is normal and d0 is left alone.
func TestDepthZeroNotRecheckedWithDrafting(t *testing.T) {
	f, _ := newFake(3000, 80, 65536, 8)
	env, _ := perfEnv(t, f, schema.ProfileQuick)
	env.Run.Engine.SpecDecoding = true
	env.Run.Perf = []schema.PerfResult{
		{Test: "tg128", Reps: []schema.Rep{{TGClient: 50}}, TG: &schema.Stat{Median: 50, N: 2}},
		{Test: "tg128@d4096", Depth: 4096, Reps: []schema.Rep{{TGClient: 80}}, TG: &schema.Stat{Median: 80, N: 1}},
	}
	env.recheckDepthZero(context.Background())
	if pr := perfByTest(env.Run)["tg128"]; pr.TG == nil || pr.TG.Median != 50 || len(env.Run.Hardware.DetectionWarnings) != 0 {
		t.Fatalf("d0 of a drafting run was touched: %+v %v", pr.TG, env.Run.Hardware.DetectionWarnings)
	}
}

// A first d0 rep that is 10% below the second is discarded and replaced, so the published median is
// steady-state even when the spread is below the general retry threshold.
func TestDepthZeroFirstRepDiscarded(t *testing.T) {
	f, _ := newFake(3000, 80, 65536, 8)
	slowed := false
	f.speed = func(_ int, _ int, r adapters.GenRequest) float64 {
		if !slowed && r.MaxTokens == 128 {
			slowed = true
			return 0.90
		}
		return 1
	}
	env, _ := perfEnv(t, f, schema.ProfileStandard)
	it := perfItem(t, schema.ProfileStandard, "tg128")
	if err := env.runPerfItem(context.Background(), it, it.Reps); err != nil {
		t.Fatalf("runPerfItem: %v", err)
	}
	pr := perfByTest(env.Run)["tg128"]
	if pr.TG == nil || len(pr.Reps) != 3 {
		t.Fatalf("want 3 steady reps after discarding the cold first, got %+v", pr)
	}
	if pr.TG.Min < 76 {
		t.Fatalf("cold first rep survived: min %.1f tok/s (steady is 80)", pr.TG.Min)
	}
}
