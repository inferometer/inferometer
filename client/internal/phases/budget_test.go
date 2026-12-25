package phases

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/kld"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
)

type fakeClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

// blockingAdapter never answers until its context is cancelled (a very slow CPU/offload phase).
type blockingAdapter struct {
	started chan struct{}
	once    sync.Once
}

func (a *blockingAdapter) Name() string                        { return "blocking" }
func (a *blockingAdapter) Detect(context.Context) (int, error) { return 100, nil }
func (a *blockingAdapter) Probe(context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	return schema.EngineInfo{}, schema.ModelInfo{}, nil
}
func (a *blockingAdapter) Tokenize(context.Context, string) (int, bool, error) { return 0, false, nil }
func (a *blockingAdapter) Capabilities() adapters.Caps                         { return adapters.Caps{} }
func (a *blockingAdapter) ParseFlags(string) (map[string]any, map[string]any)  { return nil, nil }
func (a *blockingAdapter) Complete(ctx context.Context, _ adapters.GenRequest) (adapters.GenResult, error) {
	a.once.Do(func() { close(a.started) })
	<-ctx.Done()
	return adapters.GenResult{}, ctx.Err()
}

// releaseAdapter is a slow request that only finishes when the test releases it (or its context is
// cancelled): the engine is busy long past P6's ordinary phase budget but well before the hard cap.
type releaseAdapter struct {
	*blockingAdapter
	release chan struct{}
}

func (a *releaseAdapter) Complete(ctx context.Context, _ adapters.GenRequest) (adapters.GenResult, error) {
	a.once.Do(func() { close(a.started) })
	select {
	case <-a.release:
		return adapters.GenResult{Text: "ok", FinishReason: "stop", CompletionTokens: 1}, nil
	case <-ctx.Done():
		return adapters.GenResult{}, ctx.Err()
	}
}

// A phase whose request is slower than its budget is cancelled at the deadline instead of running on
// for tens of minutes.
func TestPhaseContextCancelsSlowPhase(t *testing.T) {
	clk := &fakeClock{t: time.Unix(0, 0)}
	def := runner.Profiles(schema.ProfileQuick)
	pl := runner.NewPlanner(clk, def)
	pl.BeginPhase(runner.P6)
	clk.Advance(def.Budgets[runner.P6] + time.Second)
	ctx, cancel := runner.PhaseContext(context.Background(), pl, 40*time.Millisecond)
	defer cancel()
	a := &blockingAdapter{started: make(chan struct{})}
	done := make(chan error, 1)
	go func() {
		_, err := a.Complete(ctx, adapters.GenRequest{Prompt: "x", MaxTokens: 1})
		done <- err
	}()
	select {
	case <-a.started:
	case <-time.After(time.Second):
		t.Fatal("request did not start")
	}
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("slow request returned without a context error")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("phase context did not cancel the slow request")
	}
}

// The P6 helper is bound by the hard cap, not the spent ordinary phase budget.
func TestHardCapContextIgnoresPhaseBudget(t *testing.T) {
	clk := &fakeClock{t: time.Unix(0, 0)}
	def := runner.Profiles(schema.ProfileQuick)
	def.Budgets[runner.P6] = time.Second
	pl := runner.NewPlanner(clk, def)
	pl.BeginPhase(runner.P6)
	clk.Advance(2 * time.Second) // phase budget gone, hard cap (minutes) far away
	ctx, cancel := runner.HardCapContext(context.Background(), pl, time.Minute)
	defer cancel()
	select {
	case <-ctx.Done():
		t.Fatal("hard-cap context expired at the ordinary phase budget")
	case <-time.After(20 * time.Millisecond):
	}
}

// P6 is bounded by the hard cap, not the ordinary phase budget: a slow oracle/reference request that
// outlives the phase budget still finishes, and the run stays complete with its oracle outputs.
func TestOracleIgnoresPhaseBudget(t *testing.T) {
	clk := &fakeClock{t: time.Unix(0, 0)}
	def := runner.Profiles(schema.ProfileQuick)
	def.Budgets[runner.P6] = 1 * time.Second
	pl := runner.NewPlanner(clk, def)
	pl.BeginPhase(runner.P6)
	clk.Advance(2 * time.Second) // phase budget gone, hard cap (minutes) far away
	a := &releaseAdapter{blockingAdapter: &blockingAdapter{started: make(chan struct{})}, release: make(chan struct{})}
	env := &runner.Env{Adapter: a, Clock: clk, Run: &schema.Run{Complete: true}, RunID: "oracle-budget", Planner: pl, Profile: def}
	done := make(chan error, 1)
	go func() { done <- Oracle{}.Run(context.Background(), env) }()
	select {
	case <-a.started:
	case <-time.After(2 * time.Second):
		t.Fatal("oracle did not start a request after its ordinary phase budget expired")
	}
	close(a.release)
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("oracle: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("oracle did not finish")
	}
	if !env.Run.Complete {
		t.Fatal("run marked incomplete because the ordinary P6 budget expired")
	}
	if env.Run.Fidelity == nil || len(env.Run.Fidelity.Oracle) == 0 {
		t.Fatal("no oracle outputs were recorded")
	}
	for _, w := range env.Run.Hardware.DetectionWarnings {
		if strings.Contains(w, "hard cap") {
			t.Fatalf("hard-cap truncation reported before the hard cap: %q", w)
		}
	}
}

// The caller owns the pause around the whole refpack load. An inner Resume used to end the outer pause after
// the first candidate, so a second candidate's download counted against the cap again.
func TestLoadReferencePacksKeepsTheOuterPauseForEveryCandidate(t *testing.T) {
	oldLoad, oldBase, oldBaseSHA, oldFile, oldFileSHA := loadReferencePack, ReferencePack, ReferencePackSHA256, ReferenceFilePack, ReferenceFilePackSHA256
	defer func() {
		loadReferencePack, ReferencePack, ReferencePackSHA256, ReferenceFilePack, ReferenceFilePackSHA256 = oldLoad, oldBase, oldBaseSHA, oldFile, oldFileSHA
	}()
	ReferenceFilePack, ReferenceFilePackSHA256 = "", ""
	ReferencePack, ReferencePackSHA256 = "pack", ""
	clk := &fakeClock{t: time.Unix(0, 0)}
	pl := runner.NewPlanner(clk, runner.Profiles(schema.ProfileQuick))
	loadReferencePack = func(context.Context, string, string, string) (*kld.Pack, error) {
		clk.Advance(10 * time.Second)
		return &kld.Pack{}, nil
	}
	pl.Pause()
	_ = loadReferencePacks(context.Background(), &runner.Env{Planner: pl})
	pl.Resume()
	if got := pl.Elapsed(); got != 0 {
		t.Fatalf("download time leaked into the cap: %s", got)
	}
}

// P6 must leave the P3b/P4 tail reserve alone: once the reserve-aware cap is reached it starts no new
// oracle request, even though the hard cap is still open.
func TestOracleStopsAtTailReserve(t *testing.T) {
	clk := &fakeClock{t: time.Unix(0, 0)}
	def := runner.Profiles(schema.ProfileQuick)
	pl := runner.NewPlanner(clk, def)
	pl.ReserveTail(def.Cap / 2)
	pl.BeginPhase(runner.P6)
	clk.Advance(def.Cap/2 + time.Second) // inside the reserve, before the hard cap
	a := &blockingAdapter{started: make(chan struct{})}
	env := &runner.Env{Adapter: a, Clock: clk, Run: &schema.Run{Complete: true}, RunID: "oracle-reserve", Planner: pl, Profile: def}
	done := make(chan error, 1)
	go func() { done <- Oracle{}.Run(context.Background(), env) }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("oracle: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("oracle did not stop at the tail reserve")
	}
	select {
	case <-a.started:
		t.Fatal("oracle started a request inside the tail reserve")
	default:
	}
	if !env.Run.Complete {
		t.Fatal("stopping at the planned reserve must not mark the run incomplete")
	}
	if w := strings.Join(env.Run.Hardware.DetectionWarnings, "\n"); !strings.Contains(w, "prompts not run") {
		t.Fatalf("the missing prompts are not reported: %q", w)
	}
}

// At the hard cap P6 starts no new request and records why instead of silently producing fidelity with
// no oracle outputs.
func TestOracleStopsAtHardCap(t *testing.T) {
	clk := &fakeClock{t: time.Unix(0, 0)}
	def := runner.Profiles(schema.ProfileQuick)
	pl := runner.NewPlanner(clk, def)
	pl.BeginPhase(runner.P6)
	clk.Advance(def.Cap + time.Second)
	a := &blockingAdapter{started: make(chan struct{})}
	env := &runner.Env{Adapter: a, Clock: clk, Run: &schema.Run{Complete: true}, RunID: "oracle-budget", Planner: pl, Profile: def}
	done := make(chan error, 1)
	go func() { done <- Oracle{}.Run(context.Background(), env) }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("oracle: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("oracle ran after the hard cap")
	}
	select {
	case <-a.started:
		t.Fatal("oracle started a request after the hard cap")
	default:
	}
	if env.Run.Complete {
		t.Fatal("hard-cap truncation left the run complete")
	}
	found := false
	for _, w := range env.Run.Hardware.DetectionWarnings {
		if strings.Contains(w, "hard cap") {
			found = true
		}
	}
	if !found {
		t.Fatal("hard-cap truncation was not recorded")
	}
}
