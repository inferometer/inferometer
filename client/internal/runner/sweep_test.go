package runner

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

// markerPhases fills P5/P6/P7 with tiny results, so a test can prove the accuracy data survived a
// crash in the last sweeps without running the real phase packages.
func markerPhases() map[string]Phase {
	return map[string]Phase{
		P5: markerPhase{P5},
		P6: markerPhase{P6},
		P7: markerPhase{P7},
	}
}

type markerPhase struct{ id string }

func (m markerPhase) ID() string { return m.id }
func (m markerPhase) Run(_ context.Context, e *Env) error {
	switch m.id {
	case P5:
		e.Run.Scenarios = append(e.Run.Scenarios, schema.ScenarioResult{ID: "marker", Metrics: map[string]float64{"x": 1}})
	case P6:
		e.Run.Fidelity = &schema.Fidelity{Oracle: []schema.OracleOutput{{PromptID: "marker", Mode: "raw", Text: "x", SHA256: "x"}}}
	case P7:
		e.Run.Tasks = &schema.Tasks{Items: []schema.TaskItem{{Family: "marker", Output: "x"}},
			Summary: map[string]schema.TaskSummary{"marker": {N: 1, Correct: 1}}}
	}
	return nil
}

func sweepRun(t *testing.T, f *fakeAdapter, clk *simClock, p schema.Profile, hw schema.Hardware, model schema.ModelInfo, tweak func(*Config)) *schema.Run {
	t.Helper()
	f.modelInfo = model // Probe is authoritative for model evidence
	cfg := Config{Adapter: f, Profile: p, Clock: clk, RunID: "sweep", Phases: markerPhases(), Hardware: hw, Model: model}
	if tweak != nil {
		tweak(&cfg)
	}
	run, err := New(cfg).Run(context.Background())
	if err != nil {
		t.Logf("run err: %v", err)
	}
	return run
}

func concResult(run *schema.Run, c int) (schema.ConcurrencyResult, bool) {
	for _, r := range run.Concurrency {
		if r.C == c {
			return r, true
		}
	}
	return schema.ConcurrencyResult{}, false
}

func depthResult(run *schema.Run, d int) (schema.PerfResult, bool) {
	for _, p := range run.Perf {
		if p.Test == "tg128@d"+itoa(d) {
			return p, true
		}
	}
	return schema.PerfResult{}, false
}

func planForConc(run *schema.Run, c int) (schema.ConcurrencyPlan, bool) {
	for _, p := range run.ConcurrencyPlan {
		if p.C == c {
			return p, true
		}
	}
	return schema.ConcurrencyPlan{}, false
}

func planForDepth(run *schema.Run, d int) (schema.DepthPlan, bool) {
	for _, p := range run.DepthPlan {
		if p.Depth == d {
			return p, true
		}
	}
	return schema.DepthPlan{}, false
}

func TestConcurrencyStaircaseKeepsAccuracy(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.failConcOver = 2
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, nil)
	if run.Complete {
		t.Fatal("a failed concurrency level must make the run partial")
	}
	if len(run.Scenarios) == 0 || run.Fidelity == nil || run.Tasks == nil {
		t.Fatalf("accuracy lost: scenarios=%d fidelity=%v tasks=%v", len(run.Scenarios), run.Fidelity, run.Tasks)
	}
	for _, c := range []int{1, 2} {
		r, ok := concResult(run, c)
		if !ok || r.Skipped != nil {
			t.Fatalf("c=%d should have run: %+v", c, r)
		}
	}
	if r, ok := concResult(run, 4); !ok || r.Skipped == nil || *r.Skipped != schema.SkipError {
		t.Fatalf("c=4 should be a failed level: %+v", r)
	}
	if r, ok := concResult(run, 8); !ok || r.Skipped == nil || *r.Skipped != schema.SkipEngineLimit {
		t.Fatalf("c=8 should be engine_limit: %+v", r)
	}
	if p, _ := planForConc(run, 4); p.Decision != schema.PlanFailed {
		t.Fatalf("c=4 plan = %+v", p)
	}
	if p, _ := planForConc(run, 8); p.Decision != schema.PlanSkip || p.Reason != schema.SkipEngineLimit {
		t.Fatalf("c=8 plan = %+v", p)
	}
	if f.callsAtConc(4) == 0 {
		t.Fatal("c=4 should have been attempted")
	}
	if f.callsAtConc(8) != 0 {
		t.Fatal("c=8 must not be attempted after c=4 failed")
	}
}

func TestConcurrencyVRAMSkipsWithoutRequests(t *testing.T) {
	f, clk := newFake(3000, 80, 8192, 0) // slots unknown: the fit check decides
	hw := schema.Hardware{GPUs: []schema.GPU{{Index: 0, Vendor: "nvidia", VRAMGB: 8}}, RAM: schema.RAM{TotalGB: 32}}
	model := schema.ModelInfo{Evidence: schema.ModelEvidence{GGUF: &schema.GGUFInfo{
		WeightBytes: 4e9, KVBytesPerToken: 64 * 1024, ContextLength: 8192,
	}}}
	run := sweepRun(t, f, clk, schema.ProfileStandard, hw, model, nil)
	for _, c := range []int{1, 2} {
		r, ok := concResult(run, c)
		if !ok || r.Skipped != nil {
			t.Fatalf("c=%d should fit: %+v", c, r)
		}
	}
	for _, c := range []int{4, 8} {
		r, ok := concResult(run, c)
		if !ok || r.Skipped == nil || *r.Skipped != schema.SkipVRAM {
			t.Fatalf("c=%d should be vram-skipped: %+v", c, r)
		}
		p, _ := planForConc(run, c)
		if p.EstGB <= 0 || p.Decision != schema.PlanSkip || p.Reason != schema.SkipVRAM {
			t.Fatalf("c=%d plan = %+v", c, p)
		}
		if f.callsAtConc(c) != 0 {
			t.Fatalf("c=%d sent %d requests despite the estimate", c, f.callsAtConc(c))
		}
	}
	if !run.Complete {
		t.Fatal("a preflight skip is not a failure")
	}
}

func TestMaxConcurrencyRestriction(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) {
		c.MaxConcurrency = 2
	})
	for _, c := range []int{1, 2} {
		if r, ok := concResult(run, c); !ok || r.Skipped != nil {
			t.Fatalf("c=%d should run: %+v", c, r)
		}
	}
	for _, c := range []int{4, 8} {
		r, ok := concResult(run, c)
		if !ok || r.Skipped == nil || *r.Skipped != schema.SkipRestricted {
			t.Fatalf("c=%d should be restricted: %+v", c, r)
		}
	}
	if !run.Complete {
		t.Fatal("a user restriction is not a failure")
	}
}

func TestExplicitConcurrency(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) {
		c.Concurrency = []int{1, 2, 4}
	})
	for _, c := range []int{1, 2, 4} {
		if r, ok := concResult(run, c); !ok || r.Skipped != nil {
			t.Fatalf("c=%d should run: %+v", c, r)
		}
	}
	if _, ok := concResult(run, 8); ok {
		t.Fatal("c=8 must not be part of an explicit 1,2,4 sweep")
	}
}

func TestEngineSlotLimit(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 1)
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, nil)
	if r, ok := concResult(run, 1); !ok || r.Skipped != nil {
		t.Fatalf("c=1 should run: %+v", r)
	}
	for _, c := range []int{2, 4, 8} {
		r, ok := concResult(run, c)
		if !ok || r.Skipped == nil || *r.Skipped != schema.SkipSlots {
			t.Fatalf("c=%d should be slots-skipped: %+v", c, r)
		}
	}
	if !run.Complete {
		t.Fatal("an engine configuration limit is not a failure")
	}
	found := false
	for _, w := range run.Hardware.DetectionWarnings {
		if strings.Contains(w, "limited by engine configuration") && strings.Contains(w, "c=2,4,8") {
			found = true
		}
	}
	if !found {
		t.Fatalf("warnings = %v", run.Hardware.DetectionWarnings)
	}
}

// A failed depth (an engine limit, not the hard cap) must still upload: complete=false, no fatal error,
// and the accuracy phases stay in the document.
func TestDepthFailureKeepsRunUploadable(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.native = true
	f.failReq = func(r adapters.GenRequest) error {
		if r.MaxTokens == 128 && len(promptText(r)) > 8000 {
			return errors.New("engine rejected the deep context")
		}
		return nil
	}
	r := New(Config{Adapter: f, Profile: schema.ProfileStandard, Clock: clk, RunID: "depth-fail"})
	run, err := r.Run(context.Background())
	if err != nil && !errors.Is(err, ErrPartial) {
		t.Fatalf("a depth failure must remain uploadable: %v", err)
	}
	if run.Complete {
		t.Fatal("a failed depth must mark the run incomplete")
	}
	if len(run.Perf) == 0 {
		t.Fatal("soft depth failure lost the perf data")
	}
	if len(run.Hardware.DetectionWarnings) == 0 {
		t.Fatal("depth failure was not recorded as a warning")
	}
}

func TestDepthStaircaseKeepsAccuracy(t *testing.T) {
	f, clk := newFake(3000, 80, 262144, 8)
	f.failPromptOver = 32000
	run := sweepRun(t, f, clk, schema.ProfileFull, schema.Hardware{}, schema.ModelInfo{}, nil)
	if run.Complete {
		t.Fatal("a failed depth must make the run partial")
	}
	if len(run.Scenarios) == 0 || run.Fidelity == nil || run.Tasks == nil {
		t.Fatalf("accuracy lost: scenarios=%d fidelity=%v tasks=%v", len(run.Scenarios), run.Fidelity, run.Tasks)
	}
	for _, d := range []int{4096, 16384} {
		p, ok := depthResult(run, d)
		if !ok || p.Skipped != nil {
			t.Fatalf("d%d should have run: %+v", d, p)
		}
	}
	if p, ok := depthResult(run, 32768); !ok || p.Skipped == nil || *p.Skipped != schema.SkipError {
		t.Fatalf("d32768 should be failed: %+v", p)
	}
	for _, d := range []int{65536, 131072} {
		p, ok := depthResult(run, d)
		if !ok || p.Skipped == nil || *p.Skipped != schema.SkipEngineLimit {
			t.Fatalf("d%d should be engine_limit: %+v", d, p)
		}
	}
	if f.maxPrompt() > 40000 {
		t.Fatal("deeper depths must not be attempted after a failure")
	}
	if p, _ := planForDepth(run, 32768); p.Decision != schema.PlanFailed {
		t.Fatalf("d32768 plan = %+v", p)
	}
}

func TestDepthVRAMSkipsWithoutRequests(t *testing.T) {
	f, clk := newFake(3000, 80, 0, 0) // served context unknown: the estimate decides
	hw := schema.Hardware{GPUs: []schema.GPU{{Index: 0, Vendor: "nvidia", VRAMGB: 16}}, RAM: schema.RAM{TotalGB: 64}}
	model := schema.ModelInfo{Evidence: schema.ModelEvidence{GGUF: &schema.GGUFInfo{
		WeightBytes: 8e9, KVBytesPerToken: 256 * 1024, ContextLength: 131072,
	}}}
	run := sweepRun(t, f, clk, schema.ProfileStandard, hw, model, nil)
	for _, d := range []int{4096, 16384} {
		p, ok := depthResult(run, d)
		if !ok || p.Skipped != nil {
			t.Fatalf("d%d should fit: %+v", d, p)
		}
	}
	p, ok := depthResult(run, 32768)
	if !ok || p.Skipped == nil || *p.Skipped != schema.SkipVRAM {
		t.Fatalf("d32768 should be vram-skipped: %+v", p)
	}
	plan, _ := planForDepth(run, 32768)
	if plan.EstGB < 15 || plan.Decision != schema.PlanSkip || plan.Reason != schema.SkipVRAM {
		t.Fatalf("d32768 plan = %+v", plan)
	}
	if f.maxPrompt() > 20000 {
		t.Fatal("d32768 sent a request despite the estimate")
	}
	if !run.Complete {
		t.Fatal("a preflight skip is not a failure")
	}
}

func TestMaxContextRestriction(t *testing.T) {
	f, clk := newFake(3000, 80, 131072, 8)
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) {
		c.MaxContext = 16384
	})
	if p, ok := depthResult(run, 4096); !ok || p.Skipped != nil {
		t.Fatalf("d4096 should run: %+v", p)
	}
	if p, ok := depthResult(run, 16384); !ok || p.Skipped != nil {
		t.Fatalf("d16384 should run under --max-context 16384: %+v", p)
	}
	if p, ok := depthResult(run, 32768); !ok || p.Skipped == nil || *p.Skipped != schema.SkipCtx {
		t.Fatalf("d32768 should be ctx-skipped: %+v", p)
	}
	if m := perfByTest(run); m["pp512"].Skipped != nil || m["tg128"].Skipped != nil {
		t.Fatal("base perf must still run")
	}
}

func TestExplicitDepths(t *testing.T) {
	f, clk := newFake(3000, 80, 131072, 8)
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) {
		c.Depths = []int{0, 4096}
	})
	m := perfByTest(run)
	if m["pp512"].Skipped != nil || m["tg128"].Skipped != nil || m["pp2048"].Skipped != nil {
		t.Fatal("base perf must still run")
	}
	if p, ok := depthResult(run, 4096); !ok || p.Skipped != nil {
		t.Fatalf("d4096 should run: %+v", p)
	}
	for _, d := range []int{16384, 32768} {
		if _, ok := depthResult(run, d); ok {
			t.Fatalf("d%d should not be in an explicit 0,4k sweep", d)
		}
	}
}

func Test256kDepthSkippedByFit(t *testing.T) {
	f, clk := newFake(3000, 80, 0, 0) // served context unknown
	hw := schema.Hardware{GPUs: []schema.GPU{{Index: 0, Vendor: "nvidia", VRAMGB: 16}}, RAM: schema.RAM{TotalGB: 64}}
	model := schema.ModelInfo{Evidence: schema.ModelEvidence{GGUF: &schema.GGUFInfo{
		WeightBytes: 8e9, KVBytesPerToken: 256 * 1024, ContextLength: 524288,
	}}}
	run := sweepRun(t, f, clk, schema.ProfileStandard, hw, model, func(c *Config) {
		c.Depths = []int{262144}
	})
	p, ok := depthResult(run, 262144)
	if !ok || p.Skipped == nil || *p.Skipped != schema.SkipVRAM {
		t.Fatalf("256k should be vram-skipped: %+v", p)
	}
	plan, _ := planForDepth(run, 262144)
	if plan.EstGB < 60 {
		t.Fatalf("256k estimate should be ~64 GB, got %+v", plan)
	}
	if f.maxPrompt() > 100000 {
		t.Fatalf("256k sent a request (max prompt %d)", f.maxPrompt())
	}
	if !run.Complete {
		t.Fatal("a preflight skip is not a failure")
	}
}

func Test256kCrashContained(t *testing.T) {
	// Fast prefill keeps the 256k request inside the phase budget, so it is actually sent and fails.
	f, clk := newFake(100000, 400, 524288, 8)
	f.failPromptOver = 200000
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, func(c *Config) {
		c.Depths = []int{4096, 16384, 262144}
	})
	for _, d := range []int{4096, 16384} {
		if p, ok := depthResult(run, d); !ok || p.Skipped != nil {
			t.Fatalf("d%d should survive: %+v", d, p)
		}
	}
	if p, ok := depthResult(run, 262144); !ok || p.Skipped == nil || *p.Skipped != schema.SkipError {
		t.Fatalf("256k should be failed: %+v", p)
	}
	if run.Complete {
		t.Fatal("the 256k crash must make the run partial")
	}
	if len(run.Scenarios) == 0 || run.Fidelity == nil || run.Tasks == nil {
		t.Fatal("accuracy lost")
	}
}

func TestAllowOvercommitSkipsVRAMGate(t *testing.T) {
	e := &Env{NCtx: 32768, Run: &schema.Run{
		Model:    schema.ModelInfo{Evidence: schema.ModelEvidence{GGUF: &schema.GGUFInfo{WeightBytes: 100e9}}},
		Hardware: schema.Hardware{GPUs: []schema.GPU{{VRAMGB: 16}}, RAM: schema.RAM{TotalGB: 64}},
	}}
	if v := e.fitsDepth(32768, 128); v.OK {
		t.Fatalf("expected a VRAM skip without overcommit: %+v", v)
	}
	if v := e.fitsConcurrency(4); v.OK {
		t.Fatalf("expected a VRAM skip without overcommit: %+v", v)
	}
	e.AllowOvercommit = true
	if v := e.fitsDepth(32768, 128); !v.OK {
		t.Fatalf("overcommit should allow depth: %+v", v)
	}
	if v := e.fitsConcurrency(4); !v.OK {
		t.Fatalf("overcommit should allow concurrency: %+v", v)
	}
}

func TestMemoryModelCountsOnlyUsedGPUs(t *testing.T) {
	r := &schema.Run{Hardware: schema.Hardware{GPUs: []schema.GPU{{VRAMGB: 8}, {VRAMGB: 8}}}}
	for _, c := range []struct {
		used []int
		want float64
	}{{nil, 16 * memSafety}, {[]int{0}, 8 * memSafety}, {[]int{0, 1}, 16 * memSafety}} {
		r.Engine.GPUsUsed = c.used
		if got := memoryModelFor(&Env{Run: r}).usableVRAMGB; got != c.want {
			t.Errorf("GPUs %v: %.1f GB usable, want %.1f", c.used, got, c.want)
		}
	}
}
