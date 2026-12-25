package phases

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/qbench"
)

// Accuracy is P8 (BENCHMARK_SPEC §8.5): the distributable qbench accuracy suite
// (gsm8k, mmlu_pro, aime, humaneval, cruxeval, hellaswag, winogrande, truthfulqa, custom).
//
// Like P7, it is untimed accuracy work: its wall time is paused out of the planner clock,
// and it is not truncated by the phase budget or the wall-clock cap. Only cancellation of
// the run itself stops it, and partial completed items are still recorded in that case.
type Accuracy struct {
	// Python executes HumanEval and custom-code programs. Nil uses the system python3/python, and only with RunModelCode.
	Python qbench.Python
	// Benches optionally overrides the embedded suite (tests use a small sliced subset).
	Benches []qbench.Bench
}

func (Accuracy) ID() string { return "P8" }

// RunModelCode is the user's explicit permission (--run-model-code, or a yes to its question) to run Python code that
// the model wrote on this machine. Without it the code tasks are not run.
var RunModelCode bool

const (
	noPythonReason = "python3/python interpreter unavailable"
	notRunReason   = "not run: no permission to run code written by the model (--run-model-code)"
)

type accuracyBenchState struct {
	bench   qbench.Bench
	items   []schema.AccuracyItem
	present []bool
	skipped bool
}

// accuracyResult is the outcome of one item worker. present=false means the run was cancelled
// before the item completed and it must not be recorded (not a wrong answer, not an error).
type accuracyResult struct {
	present bool
	item    schema.AccuracyItem
}

func (a Accuracy) Run(ctx context.Context, env *runner.Env) error {
	if env.Planner != nil {
		env.Planner.Pause()
		defer env.Planner.Resume()
	}
	py := qbench.SystemPythonOr(a.Python)
	pyAvailable, whyNot, skip := false, noPythonReason, schema.SkipUnsupported
	if a.Python == nil && !RunModelCode {
		whyNot, skip = notRunReason, schema.SkipRestricted
	} else {
		pyAvailable = py.Available()
	}

	benches := a.Benches
	if benches == nil {
		var err error
		benches, err = qbench.All()
		if err != nil {
			return fmt.Errorf("qbench: %w", err)
		}
	}

	out := &schema.Accuracy{Suite: qbench.Suite, Version: qbench.Version}
	env.Run.Accuracy = out

	states := make([]accuracyBenchState, len(benches))
	var work []struct {
		bi, ii int
		it     qbench.Item
	}
	preErrored := 0
	pythonSkippedCustom := 0
	for bi, b := range benches {
		st := &states[bi]
		st.bench = b
		st.items = make([]schema.AccuracyItem, len(b.Items))
		st.present = make([]bool, len(b.Items))
		if b.ID == "humaneval" && !pyAvailable {
			st.skipped = true
			env.Run.Skips = append(env.Run.Skips, schema.Skip{Test: "qbench:humaneval", Reason: skip})
			msg := "qbench humaneval skipped: " + whyNot
			env.Run.Hardware.DetectionWarnings = append(env.Run.Hardware.DetectionWarnings, msg)
			env.Emit("item", "qbench:humaneval", msg, 0, 0)
			continue
		}
		for ii, it := range b.Items {
			if !pyAvailable && it.NeedsPython {
				st.items[ii] = schema.AccuracyItem{
					Index: it.Index, Name: it.Name, Errored: true, ErrorKind: schema.AccuracyErrUnsupported,
					Error: whyNot,
				}
				st.present[ii] = true
				pythonSkippedCustom++
				preErrored++
				continue
			}
			work = append(work, struct {
				bi, ii int
				it     qbench.Item
			}{bi, ii, it})
		}
	}
	if pythonSkippedCustom > 0 {
		env.Run.Skips = append(env.Run.Skips, schema.Skip{Test: "qbench:custom:python", Reason: skip})
		msg := fmt.Sprintf("qbench custom: %d python code tasks have no result: %s", pythonSkippedCustom, whyNot)
		env.Run.Hardware.DetectionWarnings = append(env.Run.Hardware.DetectionWarnings, msg)
		env.Emit("item", "qbench:custom", msg, 0, 0)
	}

	total := len(work) + preErrored
	var mu sync.Mutex
	done := preErrored
	pythonWarned := false
	warnPython := func(name string) {
		mu.Lock()
		defer mu.Unlock()
		if !pythonWarned {
			pythonWarned = true
			msg := "qbench: python interpreter unavailable while grading " + name + " (item recorded as unsupported)"
			env.Run.Hardware.DetectionWarnings = append(env.Run.Hardware.DetectionWarnings, msg)
			env.Run.Skips = append(env.Run.Skips, schema.Skip{Test: "qbench:" + name + ":python", Reason: schema.SkipUnsupported})
		}
	}
	if preErrored > 0 {
		env.Emit("item", "qbench-python", "", done, total)
	}

	slots := env.Slots
	if slots < 1 {
		slots = 1
	}
	needOf := func(it qbench.Item) int { return len(it.Prompt)/4 + templateTokens + it.MaxTokens }
	pool := env.NCtx
	if pool <= 0 {
		for _, w := range work {
			pool = max(pool, needOf(w.it))
		}
	}
	gate := newContextGate(slots, pool)
	var wg sync.WaitGroup
	for _, w := range work {
		release, err := gate.acquire(ctx, needOf(w.it))
		if err != nil {
			break
		}
		wg.Add(1)
		go func(w struct {
			bi, ii int
			it     qbench.Item
		}) {
			defer wg.Done()
			defer release()
			res := runQBenchItem(ctx, env, w.it, py, pyAvailable)
			if !res.present {
				return
			}
			if res.item.Errored && res.item.ErrorKind == schema.AccuracyErrUnsupported {
				warnPython(w.it.Bench)
			}
			mu.Lock()
			states[w.bi].items[w.ii] = res.item
			states[w.bi].present[w.ii] = true
			done++
			env.Emit("item", w.it.Bench, w.it.Name, done, total)
			mu.Unlock()
		}(w)
	}
	wg.Wait()

	for bi := range states {
		st := &states[bi]
		b := schema.AccuracyBench{ID: st.bench.ID, Items: []schema.AccuracyItem{}}
		if st.skipped {
			b.Skipped = &skip
		}
		for ii := range st.items {
			if !st.present[ii] {
				continue
			}
			b.Items = append(b.Items, st.items[ii])
		}
		b.Summary = summarizeAccuracy(b.Items)
		out.Benches = append(out.Benches, b)
	}
	slog.Info("qbench accuracy finished", "benches", len(out.Benches))
	if err := ctx.Err(); err != nil {
		return err
	}
	return nil
}

// runQBenchItem sends one request with qbench's sampling parameters and grades the answer.
func runQBenchItem(ctx context.Context, env *runner.Env, it qbench.Item, py qbench.Python, pyAvailable bool) (res accuracyResult) {
	if it.NeedsPython && !pyAvailable {
		return accuracyResult{present: true, item: schema.AccuracyItem{
			Index: it.Index, Name: it.Name, Errored: true, ErrorKind: schema.AccuracyErrUnsupported,
			Error: noPythonReason,
		}}
	}
	if err := ctx.Err(); err != nil {
		return accuracyResult{}
	}
	effort := "off"
	if it.Thinking {
		effort = it.Effort
		if effort == "" {
			effort = qbench.AimeEffort
		}
	}
	seed := qbench.Seed
	force := it.Thinking
	req := adapters.GenRequest{
		Messages:        []adapters.Message{{Role: "user", Content: it.Prompt}},
		MaxTokens:       it.MaxTokens,
		Temperature:     0,
		TopK:            1,
		Seed:            &seed,
		DisableThinking: !it.Thinking,
		ForceThinking:   &force,
		Extra: map[string]any{
			"reasoning_effort":     effort,
			"chat_template_kwargs": map[string]any{"enable_thinking": it.Thinking},
		},
	}
	timeout := it.Timeout
	if timeout <= 0 {
		timeout = qbench.RequestTimeout
	}
	rctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	start := time.Now()
	r, err := env.Adapter.Complete(rctx, req)
	elapsed := time.Since(start).Seconds()
	if err == nil && !r.Finished() {
		err = errors.New("stream ended without finish reason")
	}
	if err == nil && env.Tele != nil {
		env.Tele.SetTokens(env.CurrentPhase(), r.CompletionTokens)
	}
	if ctx.Err() != nil {
		// The whole run was cancelled: do not record this as a harness error or wrong answer.
		return accuracyResult{}
	}
	if err != nil {
		return accuracyResult{present: true, item: schema.AccuracyItem{
			Index: it.Index, Name: it.Name, Errored: true, ErrorKind: classifyErr(err),
			Error: capUTF8(err.Error(), 1024), DurationS: elapsed,
		}}
	}
	g := it.Grade(ctx, r.Text, py)
	if ctx.Err() != nil {
		return accuracyResult{}
	}
	rec := schema.AccuracyItem{
		Index: it.Index, Name: it.Name, OK: g.OK,
		Got: capUTF8(g.Got, 512), Gold: capUTF8(g.Gold, 512),
		Answer:    capUTF8(g.Answer, schema.MaxOutputBytes),
		DurationS: elapsed, CompletionTokens: r.CompletionTokens,
	}
	if g.GraderErr != nil {
		kind := schema.AccuracyErrGrader
		if errors.Is(g.GraderErr, qbench.ErrPythonUnavailable) {
			kind = schema.AccuracyErrUnsupported
		}
		rec = schema.AccuracyItem{
			Index: it.Index, Name: it.Name, Errored: true, ErrorKind: kind,
			Error: capUTF8(g.GraderErr.Error(), 1024), DurationS: elapsed, CompletionTokens: r.CompletionTokens,
		}
		return accuracyResult{present: true, item: rec}
	}
	if g.Error != "" {
		rec.Error = capUTF8(g.Error, 1024)
	}
	return accuracyResult{present: true, item: rec}
}

func summarizeAccuracy(items []schema.AccuracyItem) schema.AccuracySummary {
	var s schema.AccuracySummary
	for _, it := range items {
		if it.Errored {
			s.Errors++
			continue
		}
		s.N++
		if it.OK {
			s.Correct++
		}
	}
	return s
}

// Keep classifyErr's sentinel error kinds aligned with schema.ValidAccuracyErrorKinds.
var _ = []string{errKindHTTP, errKindTimeout, errKindTruncated, schema.AccuracyErrUnsupported}
