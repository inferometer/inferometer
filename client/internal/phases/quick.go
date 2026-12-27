package phases

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/tasks"
)

// The quick questions (BENCHMARK_SPEC §8.1).

const (
	// quickTimeout is the limit of one request. The longest is about 80 prompt tokens and 24 new ones.
	quickTimeout = 2 * time.Minute
	// quickLimit is the predicted time above which the quick questions are left out.
	quickLimit = time.Hour
	// quickEvery is how many answers lie between two progress lines.
	quickEvery = 50
)

// askQuick asks every question and fills out. after is the predicted time of what follows in this phase.
func askQuick(ctx context.Context, a *asker, out *schema.Tasks, after time.Duration) {
	env, items := a.env, tasks.QuickItems()
	if ch := env.Run.Challenge; ch != nil { // questions made from the server's seed, so that answers cannot be copied from another run
		items = append(items, tasks.SeededItems(suiteMajor(), ch.Seed, tasks.QuickSeeded)...)
	}
	meter := env.Meter(len(items), quickTime(env), a.slots)
	env.SetLeft(func() time.Duration { return meter.Left() + after })

	results := make([]*schema.TaskItem, len(items))
	var mu sync.Mutex
	done, failed := 0, 0
	var lastErr error
	// With more errors than a score allows, the rest would only cost time: a hung engine needs minutes for every question.
	hopeless := func() bool { mu.Lock(); defer mu.Unlock(); return failed > tasks.MaxQuickErrors }
	a.each(ctx, len(items), func(i int) {
		if hopeless() {
			return
		}
		it := items[i]
		r, _, err := a.ask(ctx, a.way, user(it.Prompt), it.MaxTokens, true, quickTimeout)
		if err != nil && ctx.Err() != nil {
			return // the run was stopped: this question was simply not asked
		}
		ti := &schema.TaskItem{Family: it.Family, Index: it.Index, Difficulty: it.Difficulty}
		if err != nil {
			ti.Errored, ti.ErrorKind = true, classifyErr(err)
		} else {
			ti.Output, ti.ReasoningTokens, ti.Truncated = schema.CapUTF8(r.Text, schema.MaxOutputBytes), r.ReasoningTokens, r.FinishReason == "length"
			taskgrade.Grade(it, ti)
		}
		mu.Lock()
		defer mu.Unlock()
		results[i] = ti
		if err != nil {
			failed, lastErr = failed+1, err
		}
		done++
		meter.Step(done)
		if done%quickEvery == 0 || done == len(items) {
			env.Emit("item", "quick questions", "", done, len(items))
		}
	})
	for _, ti := range results {
		if ti != nil {
			out.Items = append(out.Items, *ti)
		}
	}
	out.Summary, out.Retries = taskgrade.Summarize(out.Items), int(a.retries.Swap(0))
	if hopeless() {
		env.Run.Hardware.DetectionWarnings = append(env.Run.Hardware.DetectionWarnings,
			fmt.Sprintf("quick questions stopped after %d failed requests, the last one with: %v", failed, lastErr))
	}
}

// quickTime predicts the time of the quick questions from the time that the trial questions took; 0 when there is nothing to go by.
func quickTime(env *runner.Env) time.Duration {
	t := env.Trial
	if t == nil || t.Way == schema.WayThinking {
		return 0
	}
	n := tasks.QuickTotal
	if env.Run.Challenge != nil {
		n += tasks.QuickSeeded
	}
	return time.Duration(n) * t.Latency / time.Duration(max(1, t.Together))
}
