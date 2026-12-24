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

// Prefill that falls below 100 tok/s stops the sweep before the next level, as a planned stop.
func TestDepthSlowPrefillStops(t *testing.T) {
	f, clk := newFake(600, 40, 262144, 1)
	f.ppDecay = 3 // whole-prompt rate halves about every 11k tokens
	run := sweepRun(t, f, clk, schema.ProfileStandard, schema.Hardware{}, schema.ModelInfo{}, nil)
	if !run.Complete {
		t.Fatal("a slow prefill is not a failure")
	}
	wantDepths(t, run, 4096, 16384, 32768)
	s := run.DepthStop
	if s == nil || s.Reason != schema.StopSlowPrefill || s.Depth != 65536 {
		t.Fatalf("depth_stop = %+v", s)
	}
	if f.maxPrompt() > 33000 {
		t.Fatalf("a prompt of %d tokens was sent after the rate fell", f.maxPrompt())
	}
	if p, _ := depthResult(run, 65536); p.Skipped == nil || *p.Skipped != schema.SkipSlowPrefill {
		t.Fatalf("d65536 = %+v", p)
	}
	if r, ok := concResult(run, 1); !ok || r.Skipped != nil {
		t.Fatal("concurrency must still run")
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
	if !hasLine(*lines, "testing up to 256k", "on top of the 20m0s limit") {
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
	p.BeginExtra(DepthCeiling)
	pass(50 * time.Minute)
	if p.CapReached() || p.overLimit(time.Minute) != nil {
		t.Fatal("the cap must not cut the sweep")
	}
	if err := p.overLimit(2 * time.Hour); !errors.Is(err, errCeiling) {
		t.Fatalf("beyond the ceiling: %v", err)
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

// decodingAdapter signals its first token at once and then generates forever.
type decodingAdapter struct{ *fakeAdapter }

func (decodingAdapter) Complete(ctx context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	if r.OnFirstToken != nil {
		r.OnFirstToken()
	}
	<-ctx.Done()
	return adapters.GenResult{}, ctx.Err()
}

func TestPrefillInProgressIsCancelled(t *testing.T) {
	f, clk := newFake(3000, 80, 262144, 1)
	env := func(a adapters.Adapter) *Env {
		return &Env{Adapter: a, Run: &schema.Run{}, Planner: NewPlanner(clk, Profiles(schema.ProfileStandard)), RunID: "x"}
	}
	ctx := context.Background()
	if _, _, err := env(hangingAdapter{f}).sendWithin(ctx, "p", 1, 1, 20*time.Millisecond, time.Minute, errSlowPrefill); !errors.Is(err, errSlowPrefill) {
		t.Fatalf("slow prefill: %v", err)
	}
	// the prefill deadline must not cut a reply that has started; the decode allowance does
	_, _, err := env(decodingAdapter{f}).sendWithin(ctx, "p", 1, 1, 20*time.Millisecond, 100*time.Millisecond, errSlowPrefill)
	if !errors.Is(err, errDecodeStalled) || errors.Is(err, errSlowPrefill) {
		t.Fatalf("stalled decode: %v", err)
	}
	// an interrupt is neither
	ictx, cancel := context.WithCancel(ctx)
	cancel()
	if _, _, err := env(hangingAdapter{f}).sendWithin(ictx, "p", 1, 1, time.Minute, time.Minute, errSlowPrefill); !errors.Is(err, context.Canceled) {
		t.Fatalf("interrupt: %v", err)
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
