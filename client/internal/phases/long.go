package phases

import (
	"context"
	"math"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/longtasks"
)

// The long tasks (BENCHMARK_SPEC §8.2).

// longLimit is the predicted time above which the long tasks are left out. They are never cut in the middle.
const longLimit = 30 * time.Minute

// usualReply is the mean number of tokens in a reply, over 52 measured runs of several models and quants.
var usualReply = map[string]int{longtasks.Faults: 550, longtasks.Boxes: 660, longtasks.Cheaper: 313}

// usualThinking is what a model that thinks is taken to add to each reply, or what it wrote before one short answer when that is more. It is an
// assumption, not a measurement.
const usualThinking = 1500

// askLong runs the three tasks side by side, as far as the engine's slots and context allow. The rounds of one task follow each other.
// It returns nil when the run was stopped before the first reply.
func askLong(ctx context.Context, a *asker) *schema.LongTasks {
	env := a.env
	skip := func(reason string) *schema.LongTasks {
		env.Run.Skips = append(env.Run.Skips, schema.Skip{Test: "long_tasks", Reason: reason})
		return &schema.LongTasks{Tasks: []schema.LongTask{}, Skipped: &reason}
	}
	thinking := a.way == schema.WayThinking
	predicted := longTime(env, thinking)
	if env.Planner != nil && env.Planner.Measured() && predicted > longLimit {
		out := skip(schema.SkipTooSlow)
		out.PredictedS = math.Round(predicted.Seconds())
		return out
	}
	most := longNeed(ctx, a)
	if env.NCtx > 0 && most > env.NCtx {
		return skip(schema.SkipCtx)
	}
	pool := env.NCtx
	if pool <= 0 {
		pool = most // unknown: the longest conversation runs alone
	}
	gate := newContextGate(a.slots, pool)

	total := 0
	for _, id := range longtasks.IDs {
		total += longtasks.Rounds(id)
	}
	meter := env.Meter(total, predicted, min(a.slots, len(longtasks.IDs)))
	out := &schema.LongTasks{Way: a.way}
	var mu sync.Mutex
	done := 0
	results := make([]schema.LongTask, len(longtasks.IDs))
	// One slot finishes a task before it starts the next, so the engine still has the conversation of the round before.
	a.each(ctx, len(longtasks.IDs), func(k int) {
		id := longtasks.IDs[k]
		results[k].ID = id
		for round, missing := 0, 0; round < longtasks.Rounds(id) && missing <= longtasks.MaxMissing; round++ {
			previous := ""
			if round > 0 {
				previous = results[k].Rounds[round-1].Reply
			}
			rd, ok := a.round(ctx, gate, id, round, previous)
			if !ok {
				return
			}
			results[k].Rounds = append(results[k].Rounds, rd)
			if rd.Error != "" {
				if missing++; id == longtasks.Cheaper && round%2 == 0 {
					missing++ // the second try at this program doesn't count without the first
				}
			}
			mu.Lock()
			done++
			meter.Step(done)
			env.Emit("item", "long task "+id, "", done, total)
			mu.Unlock()
		}
	})
	for _, t := range results {
		if len(t.Rounds) > 0 {
			out.Tasks = append(out.Tasks, t)
		}
	}
	if len(out.Tasks) == 0 {
		return nil
	}
	out.Retries = int(a.retries.Swap(0))
	taskgrade.GradeLong(out)
	return out
}

// round asks one round. ok is false when the run was stopped.
func (a *asker) round(ctx context.Context, gate *contextGate, id string, round int, previous string) (rd schema.LongRound, ok bool) {
	msgs, limit := longMessages(id, round, previous), longtasks.MaxTokens(id)
	release, err := gate.acquire(ctx, a.need(ctx, msgs, limit))
	if err != nil {
		return rd, false
	}
	defer release()
	r, how, err := a.ask(ctx, a.way, msgs, limit, false, attemptTimeout(limit+thinkingAllowance))
	switch {
	case err != nil && ctx.Err() != nil:
		return rd, false
	case isContextError(err):
		return schema.LongRound{Error: schema.LongErrContext}, true
	case err != nil:
		return schema.LongRound{Error: classifyErr(err)}, true
	}
	rd = schema.LongRound{Cut: r.FinishReason == "length", PromptTokens: r.PromptTokens, GenTokens: r.CompletionTokens, ReasoningTokens: r.ReasoningTokens,
		Timing: runner.TimeReply(r, how.together)}
	rd.Reply, rd.Clipped = schema.CapLongReply(r.Text)
	return rd, true
}

func longMessages(id string, round int, previous string) []adapters.Message {
	var out []adapters.Message
	for _, m := range longtasks.Messages(id, round, previous) {
		out = append(out, adapters.Message{Role: m.Role, Content: m.Content})
	}
	return out
}

func joined(msgs []adapters.Message) string {
	var sb strings.Builder
	for _, m := range msgs {
		sb.WriteString(m.Content)
		sb.WriteByte('\n')
	}
	return sb.String()
}

// need is the context that a conversation and its reply take.
func (a *asker) need(ctx context.Context, msgs []adapters.Message, limit int) int {
	if a.way == schema.WayThinking {
		limit += thinkingAllowance
	}
	text := joined(msgs)
	tokens := len(text) / 2 // these texts are full of numbers and signs: two characters per token were measured
	if a.env.Adapter.Capabilities().Tokenize {
		tctx, cancel := context.WithTimeout(ctx, 30*time.Second)
		defer cancel()
		if n, ok, err := a.env.Adapter.Tokenize(tctx, text); err == nil && ok && n > 0 {
			tokens = n
		}
	}
	return tokens + 16*len(msgs) + templateTokens + limit
}

// longNeed is the context that the longest conversation takes: the last round of the card game.
func longNeed(ctx context.Context, a *asker) int {
	return a.need(ctx, longMessages(longtasks.Boxes, longtasks.Rounds(longtasks.Boxes)-1, ""), longtasks.MaxTokens(longtasks.Boxes))
}

// longLoad is the size of the tasks. Of each conversation only the part counts that the round before did not have, because engines keep
// the last conversation of a slot.
var longLoad = sync.OnceValue(func() (l runner.Load) {
	chars := 0
	for _, id := range longtasks.IDs {
		before := ""
		for round := range longtasks.Rounds(id) {
			text := joined(longMessages(id, round, ""))
			chars += len(text) - samePrefix(before, text)
			before = text
			l.Gen += usualReply[id]
			l.N++
		}
	}
	l.Prompt, l.Gen = chars/2/l.N, l.Gen/l.N
	return l
})

func samePrefix(a, b string) (n int) {
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

func longTime(env *runner.Env, thinking bool) time.Duration {
	l := longLoad()
	if thinking {
		n := usualThinking
		if env.Trial != nil {
			n = max(n, env.Trial.Thinking)
		}
		l.Gen += n
	}
	l.Parallel = min(max(1, env.Slots), len(longtasks.IDs))
	return loadTime(env, l)
}
