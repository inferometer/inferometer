package phases

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"slices"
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

// Tasks (P7) runs the chat-template checks, the quick questions and the long tasks (BENCHMARK_SPEC §8). The reasoning profile has only
// the long tasks, with the model's normal thinking.
type Tasks struct{}

func (Tasks) ID() string { return runner.P7 }

func onlyThinking(env *runner.Env) bool { return env.Profile.Name == schema.ProfileReasoning }

// Prepare implements runner.Preparer: it asks the trial questions, which show how to ask this model and how long a short question takes.
func (Tasks) Prepare(ctx context.Context, env *runner.Env) {
	if onlyThinking(env) {
		return
	}
	env.Emit("note", "trial", fmt.Sprintf("asking %d short questions to see how long this engine needs for one", len(probeItems())), 0, 0)
	a := &asker{env: env, slots: max(1, env.Slots)}
	if t := a.try(ctx); ctx.Err() == nil {
		env.Trial = &t
	}
}

func (t Tasks) Run(ctx context.Context, env *runner.Env) error {
	// This phase measures answers, not speed. Its time does not count for the planner, and only stopping the run ends it early.
	if env.Planner != nil {
		env.Planner.Pause()
		defer env.Planner.Resume()
	}
	a := &asker{env: env, slots: max(1, env.Slots), way: schema.WayThinking}
	if !onlyThinking(env) {
		if env.Trial == nil {
			if t.Prepare(ctx, env); env.Trial == nil {
				return ctx.Err()
			}
		}
		a.way, a.block = env.Trial.Way, env.Trial.Block
	}
	note(env, plan(env))
	if !onlyThinking(env) {
		if askShort(ctx, a); ctx.Err() != nil {
			return ctx.Err()
		}
		note(env, taskgrade.QuickLines(env.Run.Tasks))
	}
	if thinks(env) {
		a.way, a.block = schema.WayThinking, ""
	}
	if env.Run.LongTasks = askLong(ctx, a); ctx.Err() != nil {
		return ctx.Err()
	}
	note(env, taskgrade.LongLines(env.Run.LongTasks))
	return nil
}

// askShort runs the chat-template checks and the quick questions.
func askShort(ctx context.Context, a *asker) {
	env := a.env
	out := &schema.Tasks{Items: []schema.TaskItem{}, Summary: map[string]schema.TaskSummary{}}
	env.Run.Tasks = out
	quick, long := quickTime(env), longShown(env)
	out.TemplateChecks = runTemplateChecks(ctx, env, a.slots, controlTokens(ctx, env.Adapter), quick+long)
	switch {
	case ctx.Err() != nil:
	case a.way == schema.WayThinking:
		skip := schema.SkipThinking
		out.Skipped = &skip
		env.Run.Skips = append(env.Run.Skips, schema.Skip{Test: "quick_questions", Reason: skip})
	default:
		out.Way, out.OpenedWith = a.way, a.block
		askQuick(ctx, a, out, long)
	}
}

// plan says before the first question how long the parts will take.
func plan(env *runner.Env) []string {
	var parts []string
	if t := env.Trial; t != nil && t.Way != schema.WayThinking && t.Latency > 0 {
		parts = append(parts, fmt.Sprintf("%d quick questions about %s (%s each, %d at a time)", tasks.QuickTotal, runner.Approx(quickTime(env)), each(t.Latency), t.Together))
	}
	if env.Planner != nil && env.Planner.Measured() {
		if d := longTime(env, thinks(env)); d > longLimit {
			parts = append(parts, "long tasks left out, they would take about "+runner.Approx(d))
		} else {
			parts = append(parts, "long tasks about "+runner.Approx(d))
		}
	}
	if len(parts) == 0 {
		return nil
	}
	return []string{"questions: " + strings.Join(parts, "; ")}
}

// each says the time of one question.
func each(d time.Duration) string {
	if d < 100*time.Millisecond {
		return "under 0.1 s"
	}
	return fmt.Sprintf("%.1f s", d.Seconds())
}

// thinks reports whether the long tasks will run with the model's thinking: also when only an empty thinking block kept the model from it.
// Without its thinking such a model writes on to the token limit, which says nothing about it. The quick questions keep the block.
func thinks(env *runner.Env) bool {
	return onlyThinking(env) || env.Trial != nil && (env.Trial.Way == schema.WayThinking || env.Trial.Block != "")
}

// longShown is the predicted time of the long tasks, 0 when they will be left out.
func longShown(env *runner.Env) time.Duration {
	if d := longTime(env, thinks(env)); d <= longLimit {
		return d
	}
	return 0
}

func note(env *runner.Env, lines []string) {
	if len(lines) > 0 {
		env.Emit("note", "result", lines[0], 0, 0)
	}
}

// Estimate implements runner.Estimator. Without the trial questions, or when none of them was answered, there is no estimate: how long a very
// short question takes does not follow from the speed of long prompts, above all when part of the model is in RAM.
func (Tasks) Estimate(env *runner.Env) (runner.PhaseEstimate, bool) {
	est := runner.PhaseEstimate{Time: longShown(env), OwnTime: true}
	if onlyThinking(env) {
		return est, true
	}
	t := env.Trial
	if t == nil || t.Way != schema.WayThinking && t.Latency <= 0 {
		return est, false
	}
	est.Time += templateCost(env, max(1, env.Slots)) + quickTime(env)
	return est, true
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
	block   string // schema.Tasks.OpenedWith, used with schema.WayOpened
	open    inFlight
	ids     atomic.Int64
	retries atomic.Int64
}

// errBrokenOff: the stream ended without a finish reason or an end marker, so the reply may be incomplete (§8.3).
var errBrokenOff = errors.New("the stream ended without a finish reason")

// asked is how the last try of a request went.
type asked struct {
	together int // the most requests that were open at once while it ran
	took     time.Duration
}

// ask sends one conversation until a complete reply comes back, at most maxTries times. fresh keeps it out of the prompt cache.
func (a *asker) ask(ctx context.Context, way string, msgs []adapters.Message, limit int, fresh bool, timeout time.Duration) (r adapters.GenResult, how asked, err error) {
	for try := 1; ; try++ {
		closed, start := a.open.begin(int(a.ids.Add(1))), time.Now()
		r, err = a.once(ctx, way, msgs, limit, fresh, timeout)
		how = asked{together: closed(), took: time.Since(start)}
		if err == nil || ctx.Err() != nil || try == maxTries || !worthRetry(err) {
			return r, how, err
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
		if err := a.env.OpenReply(ctx, &req, a.block); err != nil {
			return adapters.GenResult{}, err
		}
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
type probed struct {
	answered, bad, thought int
	block                  string          // the empty form of the thinking block that a reply started with
	times                  []time.Duration // of the answered ones
}

func (p probed) works() bool { return p.answered > 0 && 2*p.bad <= p.answered }

// latency is the median time of one question. The first one after a long prompt can be slow and does not count much.
func (p probed) latency() time.Duration {
	n := len(p.times)
	if n == 0 {
		return 0
	}
	slices.Sort(p.times)
	return (p.times[(n-1)/2] + p.times[n/2]) / 2
}

// try asks a few easy questions, to see whether the model answers at once and how long that takes. When most replies are empty, thinking or
// not in the asked form, it tries with the reply already opened, and then with an empty thinking block at its start, in the form that the
// template or the replies show. The way is schema.WayThinking when the model still thinks first. Replies that
// are bad for another reason are no excuse: the questions are then asked in a normal chat, and those replies count.
func (a *asker) try(ctx context.Context) runner.Trial {
	chat := a.probe(ctx, schema.WayChat)
	t := runner.Trial{Way: schema.WayChat, Latency: chat.latency(), Together: min(a.slots, len(probeItems()))}
	if chat.answered == 0 || chat.works() {
		return t // without any answer there is nothing to learn; the questions will record the errors
	}
	thinking := 2*chat.thought > chat.answered
	if thinking {
		t.Thinking = a.thinkingTokens(ctx)
	}
	if a.env.CanOpenReply() {
		if opened := a.probe(ctx, schema.WayOpened); opened.works() {
			t.Way, t.Latency = schema.WayOpened, opened.latency()
			return t
		} else if a.block = cmp.Or(a.env.ThinkingBlock(ctx, user(probeItems()[0].Prompt)), opened.block, chat.block); a.block != "" {
			if opened = a.probe(ctx, schema.WayOpened); opened.works() {
				t.Way, t.Block, t.Latency = schema.WayOpened, a.block, opened.latency()
				return t
			}
			a.block = ""
		}
	}
	if thinking {
		t.Way = schema.WayThinking
	}
	return t
}

// thinkingTokens asks one question with room to think, to see how much this model writes before a short answer. The other phases send their
// requests again with the same room.
func (a *asker) thinkingTokens(ctx context.Context) int {
	it := probeItems()[0]
	limit := it.MaxTokens + reasoningAllowance
	r, _, err := a.ask(ctx, schema.WayChat, user(it.Prompt), limit, true, attemptTimeout(limit))
	if err != nil {
		return 0
	}
	return max(r.CompletionTokens, r.ReasoningTokens)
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
		r, how, err := a.ask(ctx, way, user(items[i].Prompt), items[i].MaxTokens, true, quickTimeout)
		if err != nil {
			return
		}
		cut := r.FinishReason == "length"
		_, bad := tasks.GradeQuick(items[i], r.Text, cut)
		mu.Lock()
		defer mu.Unlock()
		p.answered++
		p.times = append(p.times, how.took)
		if !bad {
			return
		}
		p.bad++
		p.block = cmp.Or(p.block, adapters.EmptyThinking(r.Text))
		if strings.TrimSpace(r.Reasoning) != "" || r.ReasoningTokens > 0 || strings.Contains(r.Text, "<think") || cut && strings.TrimSpace(r.Text) == "" {
			p.thought++
		}
	})
	return p
}

func user(text string) []adapters.Message { return []adapters.Message{{Role: "user", Content: text}} }
