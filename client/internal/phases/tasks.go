package phases

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"regexp"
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
	if !needsTrial(env) {
		return
	}
	env.Emit("note", "trial", fmt.Sprintf("asking %d short questions to see how long this engine needs for one", trialQuestions), 0, 0)
	a, try := &asker{env: env, slots: max(1, env.Slots)}, (*asker).try
	if onlyThinking(env) {
		try = (*asker).speeds
	}
	if t := try(a, ctx); ctx.Err() == nil {
		env.Trial = &t
	}
}

// needsTrial: with thinking on only the speed can be missing.
func needsTrial(env *runner.Env) bool {
	return env.Trial == nil && (!onlyThinking(env) || env.Planner != nil && !env.Planner.Measured())
}

func (t Tasks) Run(ctx context.Context, env *runner.Env) error {
	// This phase measures answers, not speed. Its time does not count for the planner, and only stopping the run ends it early.
	if env.Planner != nil {
		env.Planner.Pause()
		defer env.Planner.Resume()
	}
	a := &asker{env: env, slots: max(1, env.Slots), way: schema.WayThinking}
	if needsTrial(env) {
		if t.Prepare(ctx, env); env.Trial == nil {
			return ctx.Err()
		}
	}
	if !onlyThinking(env) {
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
	out.TemplateChecks = runTemplateChecks(ctx, env, a.slots, controlTokens(ctx, env.Adapter), quickShown(env)+long)
	skip := func(reason string) {
		out.Skipped = &reason
		env.Run.Skips = append(env.Run.Skips, schema.Skip{Test: "quick_questions", Reason: reason})
	}
	switch {
	case ctx.Err() != nil:
	case a.way == schema.WayThinking:
		skip(schema.SkipThinking)
	case tooLong(env, quick, taskgrade.QuickLimit):
		skip(schema.SkipTooSlow)
		out.PredictedS = math.Round(quick.Seconds())
	default:
		out.Way, out.OpenedWith = a.way, a.block
		askQuick(ctx, a, out, long)
	}
}

// tooLong reports whether a part is left out for its predicted time. A part that has begun is never cut in the middle.
func tooLong(env *runner.Env, predicted, limit time.Duration) bool {
	return predicted > limit && !env.NoTimeLimit
}

// plan says before the first question how long the parts will take.
func plan(env *runner.Env) []string {
	var parts []string
	if t, d := env.Trial, quickTime(env); tooLong(env, d, taskgrade.QuickLimit) {
		parts = append(parts, "quick questions "+taskgrade.TooSlow(d, taskgrade.QuickLimit))
	} else if d > 0 {
		parts = append(parts, fmt.Sprintf("%d quick questions about %s (%s each, %d at a time)", tasks.QuickTotal, runner.Approx(d), each(t.Latency), t.Together))
	}
	if d, known := longTime(env, thinks(env)); known && tooLong(env, d, taskgrade.LongLimit) {
		parts = append(parts, "long tasks "+taskgrade.TooSlow(d, taskgrade.LongLimit))
	} else if known {
		parts = append(parts, "long tasks about "+runner.Approx(d))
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
	if d, _ := longTime(env, thinks(env)); !tooLong(env, d, taskgrade.LongLimit) {
		return d
	}
	return 0
}

// quickShown is the predicted time of the quick questions, 0 when they will be left out.
func quickShown(env *runner.Env) time.Duration {
	if d := quickTime(env); !tooLong(env, d, taskgrade.QuickLimit) {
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
	est.Time += templateCost(env, max(1, env.Slots)) + quickShown(env)
	return est, true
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

	inText   sync.Once // thinksInText
	inTextIs bool
}

// errBrokenOff: the stream ended without a finish reason or an end marker, so the reply may be incomplete (§8.3).
var errBrokenOff = errors.New("the stream ended without a finish reason")

// asked is how the last try of a request went.
type asked struct {
	together int // the most requests that were open at once while it ran
	took     time.Duration
	seen
}

// ask sends one conversation until a complete reply comes back, at most maxTries times. fresh keeps it out of the prompt cache.
func (a *asker) ask(ctx context.Context, way string, msgs []adapters.Message, limit int, fresh bool, timeout time.Duration) (r adapters.GenResult, how asked, err error) {
	for try := 1; ; try++ {
		closed, start := a.open.begin(int(a.ids.Add(1))), time.Now()
		r, how.seen, err = a.once(ctx, way, msgs, limit, fresh, timeout)
		how.together, how.took = closed(), time.Since(start)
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

func (a *asker) once(ctx context.Context, way string, msgs []adapters.Message, limit int, fresh bool, timeout time.Duration) (adapters.GenResult, seen, error) {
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
			return adapters.GenResult{}, seen{}, err
		}
	}
	r, err := a.env.Adapter.Complete(ctx, req)
	if err != nil {
		return r, seen{}, err
	}
	if a.env.Tele != nil {
		a.env.Tele.SetTokens(a.env.CurrentPhase(), r.CompletionTokens)
	}
	switch {
	case !r.Finished():
		return r, seen{}, errBrokenOff
	case contextFull(r, req, a.env.NCtx):
		return r, seen{}, errContextFull
	case r.CompletionTokens >= req.MaxTokens:
		r.FinishReason = "length" // whatever the engine calls it
	}
	if way == schema.WayOpened {
		r.Text, _, _ = strings.Cut(r.Text, "<|") // the template's own end of the reply, when the engine shows it
	}
	how := look(&r)
	if think && how.tag && !how.closed {
		r.Text = "" // it never came to an answer
	}
	return r, how, nil
}

// seen is what a reply shows about thinking.
type seen struct {
	thought  bool   // there was some
	separate bool   // the engine returned it apart from the text
	tag      bool   // the text starts with the tag that opens it
	closed   bool   // the text had the tag that closes it
	block    string // the empty form of the block that the text starts with
}

var thinkEnd = regexp.MustCompile(`</[a-zA-Z:_]*think[a-zA-Z_]*>|\[/THINK\]`)

// look removes closed thinking from the text of a reply and says what it saw. An empty block is no thinking.
func look(r *adapters.GenResult) seen {
	s := seen{separate: strings.TrimSpace(r.Reasoning) != "" || r.ReasoningTokens > 0, block: adapters.EmptyThinking(r.Text)}
	s.tag, s.thought = s.block != "", s.separate || s.block != ""
	if all := thinkEnd.FindAllStringIndex(r.Text, -1); len(all) > 0 {
		end := all[len(all)-1]
		before := strings.TrimSpace(r.Text[:end[0]])
		s.closed, s.thought = true, s.separate || before != "" && !(s.tag && strings.HasPrefix(strings.TrimSpace(r.Text), strings.TrimSpace(s.block)))
		r.Text = strings.TrimLeft(r.Text[end[1]:], " \n")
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
	answered, bad, thought, blank int
	block                         string          // the empty form of the thinking block that a reply started with
	times                         []time.Duration // of the answered ones, and of those that ran into the time limit
	pp, tg                        pace
	late                          int // that ran into the time limit
}

// pace adds up tokens and the time they took.
type pace struct {
	tokens int
	took   time.Duration
}

func (p *pace) add(tokens int, took time.Duration) {
	if tokens > 0 && took > 0 {
		p.tokens, p.took = p.tokens+tokens, p.took+took
	}
}

func (p pace) rate() float64 {
	if p.took <= 0 {
		return 0
	}
	return float64(p.tokens) / p.took.Seconds()
}

func (p probed) works() bool { return p.answered > 0 && 2*p.bad <= p.answered }

// latency is the mean time of one question. The first one after a long prompt can be very slow, so times far above the middle one do not count.
func (p probed) latency() time.Duration {
	n := len(p.times)
	if n == 0 {
		return 0
	}
	slices.Sort(p.times)
	var sum time.Duration
	used := 0
	for _, d := range p.times {
		if d <= 4*p.times[n/2] {
			sum, used = sum+d, used+1
		}
	}
	return sum / time.Duration(used)
}

// trial starts the result of the trial questions with their times and speeds.
func (a *asker) trial(way string, p probed) runner.Trial {
	c := min(a.slots, trialQuestions)
	// Prompts are taken to be read one after the other, so with c at once the first token comes after (c+1)/2 of them on average.
	return runner.Trial{Way: way, Latency: p.latency(), Together: c, PP: p.pp.rate() * float64(c+1) / 2, TG: runner.OneOf(c, p.tg.rate())}
}

// speeds asks the trial questions only to see how fast the engine is.
func (a *asker) speeds(ctx context.Context) runner.Trial {
	return a.trial(schema.WayThinking, a.probe(ctx, schema.WayChat, 0))
}

// try asks a few easy questions, to see whether the model answers at once and how long that takes. When most replies do not have the asked
// form, it asks one question with much more room, to see whether the model thinks. Then it tries with the reply already opened, and with an empty
// thinking block at its start, in the form that the template or the replies show. The way is schema.WayThinking when the model still thinks first.
// Replies that are bad for another reason are no excuse: the questions are then asked in a normal chat, and those replies count.
func (a *asker) try(ctx context.Context) runner.Trial {
	chat := a.probe(ctx, schema.WayChat, 0)
	t := a.trial(schema.WayChat, chat)
	if chat.answered == 0 || chat.works() {
		return t // without any answer there is nothing to learn; the questions will record the errors
	}
	tokens, thinks, inText := a.askLonger(ctx, 2*chat.blank > chat.answered)
	thinking := thinks || 2*chat.thought > chat.answered
	if thinking {
		t.Thinking, t.InText = tokens, inText
	}
	if a.env.CanOpenReply() {
		opened := a.probe(ctx, schema.WayOpened, 1)
		if opened.works() {
			t.Way, t.Latency = schema.WayOpened, opened.latency()
			return t
		}
		thinking = thinking || 2*opened.thought > opened.answered
		if a.block = cmp.Or(a.env.ThinkingBlock(ctx, user(easyItem().Prompt)), opened.block, chat.block); a.block != "" {
			opened = a.probe(ctx, schema.WayOpened, 2)
			if opened.works() {
				t.Way, t.Block, t.Latency = schema.WayOpened, a.block, opened.latency()
				return t
			}
			thinking = thinking || 2*opened.thought > opened.answered
			a.block = ""
		}
	}
	if thinking {
		t.Way = schema.WayThinking
	}
	return t
}

// askLonger asks one question with room to think. It returns how many tokens the reply took, whether the model thought, and whether that thinking is in
// the text with only its closing tag: some templates put the opening tag into the prompt, and then the start of the reply looks like any text.
// blank: the short replies were empty. Then thinking that the engine keeps back shows as an answer after more tokens than it has characters.
func (a *asker) askLonger(ctx context.Context, blank bool) (tokens int, thinks, inText bool) {
	it := easyItem()
	limit := it.MaxTokens + reasoningAllowance
	r, how, err := a.ask(ctx, schema.WayChat, user(it.Prompt), limit, true, attemptTimeout(limit))
	if err != nil {
		return 0, false, false
	}
	hidden := blank && strings.TrimSpace(r.Text) != "" && len(r.Text) < r.CompletionTokens
	return max(r.CompletionTokens, r.ReasoningTokens), how.thought || hidden, how.closed && !how.tag && !how.separate
}

// trialStarts are where the three sets of trial questions begin in the two forms. A set takes every 75th question from there, so it has all levels and
// 8 of the 12 kinds. In 31 stored runs of 3 models the mean prompt and reply of each set are within 4% of those of all 600 questions.
// No question is in two sets: an engine answers one that it has just seen faster, whatever the request says about caches.
var trialStarts = [3][2]int{{27, 66}, {68, 13}, {73, 35}}

const (
	trialQuestions = 8
	trialStep      = tasks.QuickTotal / trialQuestions
)

func trialItems(set int) (out []tasks.Item) {
	all := tasks.QuickItems()
	for form, start := range trialStarts[set] {
		for i := form*tasks.QuickTotal/2 + start; i < (form+1)*tasks.QuickTotal/2; i += trialStep {
			out = append(out, all[i])
		}
	}
	return out
}

// easyItem is a question that needs no thinking.
func easyItem() tasks.Item { return tasks.QuickItems()[0] }

// probe asks one set of trial questions.
func (a *asker) probe(ctx context.Context, way string, set int) (p probed) {
	items := trialItems(set)
	var mu sync.Mutex
	a.each(ctx, len(items), func(i int) {
		it := items[i]
		r, how, err := a.ask(ctx, way, user(it.Prompt), it.MaxTokens, true, quickTimeout)
		mu.Lock()
		defer mu.Unlock()
		if err != nil {
			if ctx.Err() == nil && classifyErr(err) == errKindTimeout {
				p.late++
				p.times = append(p.times, how.took)
			}
			return
		}
		p.answered++
		p.times = append(p.times, how.took)
		if !r.TFirst.IsZero() {
			p.pp.add(r.PromptTokens, r.TFirst.Sub(r.T0))
			p.tg.add(r.CompletionTokens-1, r.TLast.Sub(r.TFirst))
		}
		if _, bad := tasks.GradeQuick(it, r.Text, r.FinishReason == "length"); !bad {
			return
		}
		p.bad++
		p.block = cmp.Or(p.block, how.block)
		if how.thought {
			p.thought++
		}
		if strings.TrimSpace(r.Text) == "" {
			p.blank++
		}
	})
	if p.answered == 0 && p.late > 0 { // no speed was seen, but it is lower than this
		p.pp.add(templatePromptTokens, quickTimeout)
		p.tg.add(items[0].MaxTokens, quickTimeout)
	}
	return p
}

func user(text string) []adapters.Message { return []adapters.Message{{Role: "user", Content: text}} }
