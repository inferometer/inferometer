package phases

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/tasks"
)

// Tasks (P7) runs the chat-template checks, the quick questions and the long tasks (BENCHMARK_SPEC §8).
type Tasks struct{}

func (Tasks) ID() string { return runner.P7 }

func (Tasks) Run(ctx context.Context, env *runner.Env) error {
	// This phase measures answers, not speed. Its time does not count for the planner, and only stopping the run ends it early.
	if env.Planner != nil {
		env.Planner.Pause()
		defer env.Planner.Resume()
	}
	slots := max(1, env.Slots)
	out := &schema.Tasks{Items: []schema.TaskItem{}, Summary: map[string]schema.TaskSummary{}}
	env.Run.Tasks = out
	quick, long := quickTime(env), longTime(env, false)
	if long > longLimit {
		long = 0
	}
	out.TemplateChecks = runTemplateChecks(ctx, env, slots, controlTokens(ctx, env.Adapter), quick+long)
	if ctx.Err() != nil {
		return ctx.Err()
	}

	a := &asker{env: env, slots: slots}
	if a.way = a.findWay(ctx); a.way == schema.WayThinking {
		skip := schema.SkipThinking
		out.Skipped = &skip
		env.Run.Skips = append(env.Run.Skips, schema.Skip{Test: "quick_questions", Reason: skip})
	} else if ctx.Err() == nil {
		out.Way = a.way
		askQuick(ctx, a, out, long)
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	note(env, taskgrade.QuickLines(out))
	if env.Run.LongTasks = askLong(ctx, a); ctx.Err() != nil {
		return ctx.Err()
	}
	note(env, taskgrade.LongLines(env.Run.LongTasks))
	return nil
}

func note(env *runner.Env, lines []string) {
	if len(lines) > 0 {
		env.Emit("note", "result", lines[0], 0, 0)
	}
}

// Estimate implements runner.Estimator.
func (Tasks) Estimate(env *runner.Env) (runner.PhaseEstimate, bool) {
	d := templateCost(env, max(1, env.Slots)) + quickTime(env)
	if long := longTime(env, false); long <= longLimit {
		d += long
	}
	return runner.PhaseEstimate{Time: d, OwnTime: true}, true
}

// loadTime is the predicted time of a load, 0 without a planner.
func loadTime(env *runner.Env, l runner.Load) time.Duration {
	if env.Planner == nil {
		return 0
	}
	return env.Planner.LoadTime(l)
}

func suiteMajor() int {
	major, _ := taskgrade.Version(schema.SuiteVersion)
	return major
}

// ---------- asking ----------

const (
	// maxTries is how often a request is sent when the engine fails (worthRetry).
	maxTries = 3
	// retryPause is the wait before the second try; the third waits twice as long.
	retryPause = time.Second
	// thinkingAllowance is the room for thinking in each round of a long task when the model can't be asked without it.
	thinkingAllowance = 4096
)

// asker sends the questions of this phase. way is one of schema.Way*.
type asker struct {
	env     *runner.Env
	slots   int
	way     string
	open    inFlight
	ids     atomic.Int64
	retries atomic.Int64
}

// errBrokenOff: the stream ended without a finish reason or an end marker, so the reply may be incomplete (§8.3).
var errBrokenOff = errors.New("the stream ended without a finish reason")

// ask sends one conversation until a complete reply comes back, at most maxTries times. fresh keeps it out of the prompt cache.
// together is the most requests that were open at once while the reply was written.
func (a *asker) ask(ctx context.Context, way string, msgs []adapters.Message, limit int, fresh bool, timeout time.Duration) (r adapters.GenResult, together int, err error) {
	for try := 1; ; try++ {
		closed := a.open.begin(int(a.ids.Add(1)))
		r, err = a.once(ctx, way, msgs, limit, fresh, timeout)
		together = closed()
		if err == nil || ctx.Err() != nil || try == maxTries || !worthRetry(err) {
			return r, together, err
		}
		a.retries.Add(1)
		select {
		case <-ctx.Done():
		case <-time.After(time.Duration(try) * retryPause):
		}
	}
}

// worthRetry reports an error that may be gone a moment later: the engine broke down or is busy. A refused request (HTTP 4xx) stays
// refused, and after a timeout the same wait would follow.
func worthRetry(err error) bool {
	var he *adapters.HTTPError
	if errors.As(err, &he) && he.Status >= 400 && he.Status < 500 && he.Status != http.StatusTooManyRequests {
		return false
	}
	return !isContextError(err) && classifyErr(err) != errKindTimeout
}

func (a *asker) once(ctx context.Context, way string, msgs []adapters.Message, limit int, fresh bool, timeout time.Duration) (adapters.GenResult, error) {
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	seed, think := 1234, way == schema.WayThinking
	req := adapters.GenRequest{Messages: msgs, MaxTokens: limit, TopK: 1, Seed: &seed, DisableThinking: !think, ForceThinking: &think}
	if think {
		req.MaxTokens += thinkingAllowance
	}
	if fresh {
		req.NoCache, req.CacheSalt = true, fmt.Sprintf("%s-q%d", a.env.RunID, a.ids.Add(1))
	}
	if way == schema.WayOpened {
		prompt, err := a.env.OpenReply(ctx, msgs)
		if err != nil {
			return adapters.GenResult{}, err
		}
		req.Raw, req.Prompt, req.Messages = true, prompt, nil
	}
	r, err := a.env.Adapter.Complete(ctx, req)
	if err != nil {
		return r, err
	}
	if a.env.Tele != nil {
		a.env.Tele.SetTokens(a.env.CurrentPhase(), r.CompletionTokens)
	}
	switch {
	case !r.Finished():
		return r, errBrokenOff
	case contextFull(r, req, a.env.NCtx):
		return r, errContextFull
	case think:
		r.Text = withoutThinking(r.Text)
	case way == schema.WayOpened:
		r.Text, _, _ = strings.Cut(r.Text, "<|") // the template's own end of the reply, when the engine shows it
	}
	return r, nil
}

// withoutThinking removes thinking that the engine left in the text.
func withoutThinking(s string) string {
	if i := strings.LastIndex(s, "</think>"); i >= 0 {
		return strings.TrimLeft(s[i+len("</think>"):], " \n")
	}
	if strings.HasPrefix(strings.TrimSpace(s), "<think") {
		return "" // it never came to an answer
	}
	return s
}

// each calls f for 0 to n-1, as many at once as the engine has slots, until ctx ends.
func (a *asker) each(ctx context.Context, n int, f func(i int)) {
	var wg sync.WaitGroup
	next := atomic.Int64{}
	for range min(a.slots, n) {
		wg.Go(func() {
			for ctx.Err() == nil {
				i := int(next.Add(1)) - 1
				if i >= n {
					return
				}
				f(i)
			}
		})
	}
	wg.Wait()
}

// ---------- how to ask this model ----------

// probed is what came back for the trial questions.
type probed struct{ answered, bad, thought int }

func (p probed) works() bool { return p.answered > 0 && 2*p.bad <= p.answered }

// findWay asks a few easy questions to see whether the model answers at once. When most replies are empty, thinking or not in the asked
// form, it tries with the reply already opened. The result is schema.WayThinking when the model still thinks first. Replies that are
// bad for another reason are no excuse: the questions are then asked in a normal chat, and those replies count.
func (a *asker) findWay(ctx context.Context) string {
	chat := a.probe(ctx, schema.WayChat)
	if chat.answered == 0 || chat.works() {
		return schema.WayChat // without any answer there is nothing to learn; the questions will record the errors
	}
	if a.env.CanOpenReply() && a.probe(ctx, schema.WayOpened).works() {
		return schema.WayOpened
	}
	if 2*chat.thought > chat.answered {
		return schema.WayThinking
	}
	return schema.WayChat
}

// probeItems are the first questions of the first four kinds, in both forms.
func probeItems() (out []tasks.Item) {
	for _, kind := range tasks.Names(suiteMajor())[:4] {
		for _, form := range []int{0, tasks.QuickTotal / 2 / len(tasks.Names(suiteMajor()))} {
			it, _ := tasks.ItemAt(suiteMajor(), kind, form)
			out = append(out, it)
		}
	}
	return out
}

func (a *asker) probe(ctx context.Context, way string) (p probed) {
	items := probeItems()
	var mu sync.Mutex
	a.each(ctx, len(items), func(i int) {
		r, _, err := a.ask(ctx, way, user(items[i].Prompt), items[i].MaxTokens, true, quickTimeout)
		if err != nil {
			return
		}
		cut := r.FinishReason == "length"
		_, bad := tasks.GradeQuick(items[i], r.Text, cut)
		mu.Lock()
		defer mu.Unlock()
		p.answered++
		if !bad {
			return
		}
		p.bad++
		if strings.TrimSpace(r.Reasoning) != "" || r.ReasoningTokens > 0 || strings.Contains(r.Text, "<think") || cut && strings.TrimSpace(r.Text) == "" {
			p.thought++
		}
	})
	return p
}

func user(text string) []adapters.Message { return []adapters.Message{{Role: "user", Content: text}} }
