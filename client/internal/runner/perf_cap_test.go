package runner

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/prompt"
	"github.com/inferometer/inferometer/schema"
)

func measureEnv(t *testing.T) (*Env, *fakeAdapter, *simClock) {
	t.Helper()
	f, clk := newFake(3000, 80, 65536, 8)
	def := Profiles(schema.ProfileQuick)
	env := &Env{
		Adapter: f, Prompts: prompt.New(), Clock: clk, Run: &schema.Run{Complete: true}, RunID: "cap-test",
		Planner: NewPlanner(clk, def), Profile: def,
	}
	env.Planner.BeginPhase(P3)
	env.Planner.SetBaseline(3000, 80)
	return env, f, clk
}

func capTestItem() Item {
	return Item{ID: "pp512", Tests: []string{"pp512"}, Kind: "pp", PromptTokens: 512, GenTokens: 1, Reps: 3}
}

// A failed request after one good rep is a failure, not the hard cap: the partial rep must not be
// published (the scheduler records the item as skipped: error instead of the whole run as budget).
func TestMeasureRepsRequestFailureIsNotCap(t *testing.T) {
	env, f, _ := measureEnv(t)
	boom := errors.New("engine returned HTTP 500")
	f.failCall = func(call int) error {
		if call == 2 {
			return boom
		}
		return nil
	}
	out, smp, _, err := env.measureReps(context.Background(), capTestItem(), 3)
	if !errors.Is(err, boom) {
		t.Fatalf("err = %v, want the request failure", err)
	}
	if errors.Is(err, ErrCap) {
		t.Fatal("a request failure must not be reported as the hard cap")
	}
	if len(out) != 0 || len(smp) != 0 {
		t.Fatalf("published %d reps/%d samples from a failed item", len(out), len(smp))
	}
	if !env.Run.Complete {
		t.Fatal("an ordinary request failure must not mark the run incomplete")
	}
}

// A single failed Required perf request is recorded as an item-level error skip. The run remains
// uploadable (no fatal error), but complete=false because the headline test did not run.
func TestSingleRequiredPerfFailureMarksIncompleteButUploads(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.native = true
	var failed atomic.Bool
	f.failReq = func(r adapters.GenRequest) error {
		if r.MaxTokens == 1 && len(r.Messages) == 0 && failed.CompareAndSwap(false, true) {
			return errors.New("engine returned HTTP 500")
		}
		return nil
	}
	r := New(Config{Adapter: f, Profile: schema.ProfileQuick, Clock: clk, RunID: "perf-error"})
	run, err := r.Run(context.Background())
	if err != nil && !errors.Is(err, ErrPartial) {
		t.Fatalf("a single failed perf item must remain uploadable: %v", err)
	}
	if run.Complete {
		t.Fatal("a failed Required pp512 must mark the run incomplete (uploadable, but complete=false)")
	}
	pp := perfByTest(run)["pp512"]
	if pp.Skipped == nil || *pp.Skipped != schema.SkipError {
		t.Fatalf("pp512 should be recorded as skipped: error, got %+v", pp.Skipped)
	}
	if len(pp.Reps) != 0 {
		t.Fatalf("failed item published %d reps", len(pp.Reps))
	}
	if tg := perfByTest(run)["tg128"]; tg.Skipped != nil || tg.TG == nil || tg.TG.Median <= 0 {
		t.Fatalf("a later good item was lost: %+v", tg)
	}
	found := false
	for _, s := range run.Skips {
		if s.Test == "pp512" && s.Reason == schema.SkipError {
			found = true
		}
	}
	if !found {
		t.Fatal("pp512 error skip missing from run.Skips")
	}
}

// The hard cap still keeps a partially measured item (that is what errCapPartial is for).
func TestMeasureRepsCapAfterPartialItem(t *testing.T) {
	env, f, clk := measureEnv(t)
	def := Profiles(schema.ProfileQuick)
	f.failCall = func(call int) error {
		if call == 2 {
			clk.AdvanceTo(clk.Now().Add(def.Cap))
		}
		return nil
	}
	out, _, _, err := env.measureReps(context.Background(), capTestItem(), 3)
	if !errors.Is(err, ErrCap) {
		t.Fatalf("err = %v, want ErrCap", err)
	}
	if len(out) != 2 {
		t.Fatalf("kept %d reps, want the 2 measured before the cap", len(out))
	}
	if env.Run.Complete {
		t.Fatal("run marked complete at the cap")
	}
}

// Ctrl-C must win over the cap check, so the runner records a classified timeout instead of "budget".
func TestMeasureRepsCancellationIsNotCap(t *testing.T) {
	env, f, _ := measureEnv(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	f.failCall = func(call int) error {
		if call == 2 {
			cancel()
			return errors.New("interrupted")
		}
		return nil
	}
	_, _, _, err := env.measureReps(ctx, capTestItem(), 3)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if errors.Is(err, ErrCap) {
		t.Fatal("cancellation must not be reported as the hard cap")
	}
}

// The pre-rep check still stops immediately when there is no room for the first rep.
func TestMeasureRepsCapBeforeFirstRep(t *testing.T) {
	env, _, clk := measureEnv(t)
	clk.AdvanceTo(clk.Now().Add(Profiles(schema.ProfileQuick).Cap + time.Minute))
	out, _, _, err := env.measureReps(context.Background(), capTestItem(), 3)
	if !errors.Is(err, ErrCap) || errors.Is(err, errCapPartial) {
		t.Fatalf("err = %v, want plain ErrCap", err)
	}
	if len(out) != 0 {
		t.Fatalf("measured %d reps after the cap", len(out))
	}
}
