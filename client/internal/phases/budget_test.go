package phases

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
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

// An exhausted P6 budget starts no new request and records why instead of silently producing fidelity
// with no oracle outputs.
func TestOracleStopsWhenPhaseBudgetIsGone(t *testing.T) {
	clk := &fakeClock{t: time.Unix(0, 0)}
	def := runner.Profiles(schema.ProfileQuick)
	def.Budgets[runner.P6] = 1 * time.Second
	pl := runner.NewPlanner(clk, def)
	pl.BeginPhase(runner.P6)
	clk.Advance(2 * time.Second)
	a := &blockingAdapter{started: make(chan struct{})}
	env := &runner.Env{Adapter: a, Clock: clk, Run: &schema.Run{}, RunID: "oracle-budget", Planner: pl, Profile: def}
	done := make(chan error, 1)
	go func() { done <- Oracle{}.Run(context.Background(), env) }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("oracle: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("oracle ran after its phase budget was exhausted")
	}
	select {
	case <-a.started:
		t.Fatal("oracle started a request after its phase budget was exhausted")
	default:
	}
	if len(env.Run.Hardware.DetectionWarnings) == 0 {
		t.Fatal("budget truncation was not recorded")
	}
}
