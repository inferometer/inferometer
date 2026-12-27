package phases

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/fakeengine"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/longtasks"
	"github.com/inferometer/inferometer/suite/tasks"
)

// outcome is what a run of the phase left behind, in numbers.
type outcome struct {
	block                  string // of the questions and of the long tasks
	way, skipped           string
	items, right, off, bad int // answers: all, right, off form, failed requests
	retried                bool
	score                  bool // the quick questions have one

	longWay, longSkipped string
	rounds, failed       int
	long                 float64 // -1 = no score
}

func outcomeOf(run *schema.Run) (o outcome) {
	str := func(s *string) string {
		if s == nil {
			return ""
		}
		return *s
	}
	t := run.Tasks
	if t == nil {
		t = &schema.Tasks{}
	}
	o.block = t.OpenedWith
	o.way, o.skipped, o.items, o.retried, o.long = t.Way, str(t.Skipped), len(t.Items), t.Retries > 0, -1
	var rs []tasks.Result
	for kind, s := range t.Summary {
		o.right, o.off, o.bad = o.right+s.Correct, o.off+s.OffForm, o.bad+s.Errors
		rs = append(rs, tasks.Result{Family: kind, Correct: s.Correct, Total: s.N})
	}
	_, o.score = tasks.QuickScore(rs)
	if (t.PredictedS > taskgrade.QuickLimit.Seconds()) != (o.skipped == schema.SkipTooSlow) {
		o.skipped += fmt.Sprintf(", predicted %.0f s", t.PredictedS)
	}
	if l := run.LongTasks; l != nil {
		o.longWay, o.longSkipped, o.retried = l.Way, str(l.Skipped), o.retried || l.Retries > 0
		if (l.PredictedS > taskgrade.LongLimit.Seconds()) != (o.longSkipped == schema.SkipTooSlow) || (l.NeedsCtx > 0) != (o.longSkipped == schema.SkipCtx) {
			o.longSkipped += fmt.Sprintf(", predicted %.0f s, needs %d", l.PredictedS, l.NeedsCtx)
		}
		if l.ClientScore != nil {
			o.long = math.Round(*l.ClientScore)
		}
		for _, t := range l.Tasks {
			for _, r := range t.Rounds {
				if o.rounds++; r.Error != "" {
					o.failed++
				}
			}
		}
	}
	return o
}

func allRounds() (n int) {
	for _, id := range longtasks.IDs {
		n += longtasks.Rounds(id)
	}
	return n
}

// runTasks runs the phase against the fake engine in virtual time. stop ends the run after that long (0 = never).
func runTasks(t *testing.T, cfg fakeengine.Config, stop time.Duration, edit func(*runner.Env)) (*runner.Env, *fakeengine.Engine, error) {
	t.Helper()
	if cfg.Step == 0 {
		cfg.Step = 10 * time.Millisecond
	}
	eng := fakeengine.New(cfg)
	f, _ := adapters.Get("llama.cpp")
	def := runner.Profiles(schema.ProfileStandard)
	env := &runner.Env{Adapter: f("http://fake", "", eng.Client()), Clock: runner.RealClock, RunID: "t", Slots: max(1, cfg.Slots), NCtx: 32768,
		Run: &schema.Run{Profile: schema.ProfileStandard, SuiteVersion: schema.SuiteVersion, Complete: true}, Planner: runner.NewPlanner(runner.RealClock, def), Profile: def}
	if edit != nil {
		edit(env)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if stop > 0 {
		time.AfterFunc(stop, cancel)
	}
	before := env.Planner.Elapsed()
	err := (Tasks{}).Run(ctx, env)
	if stop > 0 {
		defer time.Sleep(time.Minute) // the fake engine notices the end of a request with its next token
	}
	if d := env.Planner.Elapsed() - before; d != 0 {
		t.Errorf("the phase used %s of the run's time budget", d)
	}
	if verr := env.Run.Validate(); verr != nil {
		for _, msg := range strings.Split(verr.Error(), "; ") {
			if strings.Contains(msg, "tasks") || strings.Contains(msg, "skips") {
				t.Errorf("the run document is not valid: %s", msg)
			}
		}
	}
	return env, eng, err
}

func TestTasksRun(t *testing.T) {
	all, chat, opened, thinking := allRounds(), schema.WayChat, schema.WayOpened, schema.WayThinking
	good := outcome{way: chat, items: 600, right: 600, score: true, longWay: chat, rounds: all, long: 100}
	with := func(edit func(*outcome)) outcome { o := good; edit(&o); return o }
	between := func(from, to, status int) func(int, int) int {
		return func(n, _ int) int {
			if n >= from && n < to {
				return status
			}
			return 0
		}
	}
	for _, c := range []struct {
		name string
		cfg  fakeengine.Config
		edit func(*runner.Env)
		want outcome
	}{
		{"one slot", fakeengine.Config{Slots: 1}, nil, good},
		{"four slots", fakeengine.Config{Slots: 4}, nil, good},
		{"four slots, unknown context", fakeengine.Config{Slots: 4}, func(e *runner.Env) { e.NCtx = 0 }, good},
		{"always thinks", fakeengine.Config{Slots: 4, Think: 300}, nil,
			outcome{skipped: schema.SkipThinking, longWay: thinking, rounds: all, long: 100}},
		{"always thinks, also when its reply is opened", fakeengine.Config{Slots: 1, Think: 300, Opens: true, Stubborn: true}, nil,
			outcome{skipped: schema.SkipThinking, longWay: thinking, rounds: all, long: 100}},
		{"needs the opened reply", fakeengine.Config{Slots: 4, Think: 300, Opens: true}, nil,
			with(func(o *outcome) { o.way, o.longWay = opened, opened })},
		{"needs an empty block, which its template shows", fakeengine.Config{Slots: 4, Think: 300, Opens: true, NeedsBlock: true, ShowsBlock: true}, nil,
			with(func(o *outcome) { o.way, o.longWay, o.block = opened, thinking, fakeengine.EmptyBlock })},
		{"needs an empty block, which its replies show", fakeengine.Config{Slots: 4, Think: 300, Opens: true, NeedsBlock: true}, nil,
			with(func(o *outcome) { o.way, o.longWay, o.block = opened, thinking, fakeengine.EmptyBlock })},
		{"needs an empty block, slow", fakeengine.Config{Slots: 1, Think: 300, Opens: true, NeedsBlock: true}, func(e *runner.Env) {
			e.Planner.ObservePP(0, 500)
			e.Planner.ObserveTG(0, 20) // fast enough without thinking
		}, with(func(o *outcome) {
			o.way, o.block, o.longWay, o.longSkipped, o.rounds, o.long = opened, fakeengine.EmptyBlock, "", schema.SkipTooSlow, 0, -1
		})},
		{"always thinks, also after an empty block", fakeengine.Config{Slots: 4, Think: 300, Opens: true, Stubborn: true, ShowsBlock: true}, nil,
			outcome{skipped: schema.SkipThinking, longWay: thinking, rounds: all, long: 100}},
		{"thinks a little, but answers", fakeengine.Config{Slots: 1, Think: 1}, nil, good},
		{"writes something else", fakeengine.Config{Slots: 2, Reply: func(_, _ string, limit int) string { return strings.Repeat("word", 40) }}, nil,
			with(func(o *outcome) { o.right, o.off, o.long = 0, 600, 0 })},
		{"fails now and then", fakeengine.Config{Slots: 4, Fail: func(n, times int) int {
			switch {
			case times > 2: // a third try always works
			case n%9 == 0:
				return http.StatusInternalServerError
			case n%50 == 0:
				return http.StatusOK // breaks the reply off
			}
			return 0
		}}, nil, with(func(o *outcome) { o.retried = true })},
		{"fails for a short while", fakeengine.Config{Slots: 1, Fail: between(101, 131, http.StatusBadGateway)}, nil,
			with(func(o *outcome) { o.right, o.bad, o.retried = 590, 10, true })},
		{"dies", fakeengine.Config{Slots: 1, Fail: between(101, 1e9, http.StatusBadGateway)}, nil, // 12 template and 8 trial requests come first
			outcome{way: chat, items: 80 + 13, right: 80, bad: 13, retried: true, longWay: chat, rounds: 5, failed: 5, long: -1}},
		{"hangs on every prompt", fakeengine.Config{Slots: 1, Prefill: 3 * time.Minute}, nil,
			outcome{skipped: schema.SkipTooSlow, longSkipped: schema.SkipTooSlow, long: -1}},
		{"hangs after the trial", fakeengine.Config{Slots: 1, Hang: func(n int) bool { return n > 20 }}, nil,
			outcome{way: chat, items: 13, bad: 13, longWay: chat, rounds: 5, failed: 5, long: -1}},
		{"slow, and the speed tests were left out", fakeengine.Config{Slots: 1, Step: 400 * time.Millisecond, Prefill: 2 * time.Second}, nil, // 2.5 tokens/s
			with(func(o *outcome) { o.longWay, o.longSkipped, o.rounds, o.long = "", schema.SkipTooSlow, 0, -1 })},
		{"very slow", fakeengine.Config{Slots: 1, Step: 2 * time.Second, Prefill: 8 * time.Second}, nil,
			outcome{skipped: schema.SkipTooSlow, longSkipped: schema.SkipTooSlow, long: -1}},
		{"very slow, reasoning profile", fakeengine.Config{Slots: 1, Step: 2 * time.Second, Prefill: 8 * time.Second},
			func(e *runner.Env) { e.Profile = runner.Profiles(schema.ProfileReasoning) }, outcome{longSkipped: schema.SkipTooSlow, long: -1}},
		{"fast enough, and the speed tests were left out", fakeengine.Config{Slots: 1, Step: 25 * time.Millisecond, Prefill: 300 * time.Millisecond}, nil, good},
		{"slow, no time limit", fakeengine.Config{Slots: 1}, func(e *runner.Env) { e.NoTimeLimit = true; e.Planner.ObservePP(0, 500); e.Planner.ObserveTG(0, 5) }, good},
		{"very slow, no time limit", fakeengine.Config{Slots: 1, Step: 2 * time.Second, Prefill: 8 * time.Second}, func(e *runner.Env) { e.NoTimeLimit = true }, good},
		{"always thinks, no time limit", fakeengine.Config{Slots: 1, Think: 300, Step: 50 * time.Millisecond}, func(e *runner.Env) { e.NoTimeLimit = true },
			outcome{skipped: schema.SkipThinking, longWay: thinking, rounds: all, long: 100}},
		{"small context, no time limit", fakeengine.Config{Slots: 4}, func(e *runner.Env) { e.NCtx, e.NoTimeLimit = 4096, true },
			with(func(o *outcome) { o.longWay, o.longSkipped, o.rounds, o.long = "", schema.SkipCtx, 0, -1 })},
		{"thinks in the text", fakeengine.Config{Slots: 4, Think: 300, InText: true}, nil,
			outcome{skipped: schema.SkipThinking, longWay: thinking, rounds: all, long: 100}},
		{"thinks in the text and needs an empty block", fakeengine.Config{Slots: 4, Think: 300, InText: true, Opens: true, NeedsBlock: true, ShowsBlock: true}, nil,
			with(func(o *outcome) { o.way, o.longWay, o.block = opened, thinking, fakeengine.EmptyBlock })},
		{"thinks only when its reply is opened", fakeengine.Config{Slots: 4, ThinkRaw: 300, Opens: true, Stubborn: true, Reply: chatty}, nil,
			outcome{skipped: schema.SkipThinking, longWay: thinking, rounds: all, long: 0}},
		{"keeps its thinking back", fakeengine.Config{Slots: 4, Think: 300, Hidden: true}, nil,
			outcome{skipped: schema.SkipThinking, longWay: thinking, rounds: all, long: 100}},
		{"writes only line breaks", fakeengine.Config{Slots: 4, Opens: true, Reply: func(_, _ string, limit int) string { return strings.Repeat("\n\n\n\n", limit+5) }}, nil,
			with(func(o *outcome) { o.right, o.off, o.long = 0, 600, 0 })},
		{"writes only blanks", fakeengine.Config{Slots: 4, Reply: func(_, _ string, limit int) string { return "    " }}, nil,
			with(func(o *outcome) { o.right, o.off, o.long = 0, 600, 0 })},
		{"chats", fakeengine.Config{Slots: 4, Reply: chatty}, nil,
			with(func(o *outcome) { o.right, o.off, o.long = 0, 600, 0 })},
		{"slow", fakeengine.Config{Slots: 1}, func(e *runner.Env) { e.Planner.ObservePP(0, 500); e.Planner.ObserveTG(0, 5) },
			with(func(o *outcome) { o.longWay, o.longSkipped, o.rounds, o.long = "", schema.SkipTooSlow, 0, -1 })},
		{"small context", fakeengine.Config{Slots: 4}, func(e *runner.Env) { e.NCtx = 4096 },
			with(func(o *outcome) { o.longWay, o.longSkipped, o.rounds, o.long = "", schema.SkipCtx, 0, -1 })},
		{"reasoning profile", fakeengine.Config{Slots: 4, Think: 300}, func(e *runner.Env) { e.Profile = runner.Profiles(schema.ProfileReasoning) },
			outcome{longWay: thinking, rounds: all, long: 100}},
		{"reasoning profile, slow", fakeengine.Config{Slots: 1}, func(e *runner.Env) {
			e.Profile = runner.Profiles(schema.ProfileReasoning)
			e.Planner.ObservePP(0, 500)
			e.Planner.ObserveTG(0, 20)
		}, outcome{longSkipped: schema.SkipTooSlow, long: -1}},
		{"reasoning profile, small context", fakeengine.Config{Slots: 4}, func(e *runner.Env) { e.Profile, e.NCtx = runner.Profiles(schema.ProfileReasoning), 8192 },
			outcome{longSkipped: schema.SkipCtx, long: -1}},
		{"with questions from the server's seed", fakeengine.Config{Slots: 4}, func(e *runner.Env) { e.Run.Challenge = &schema.Challenge{Seed: 7} },
			with(func(o *outcome) { o.items = 612 })}, // the fake engine cannot answer them, and that changes no count
	} {
		t.Run(c.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				start := time.Now()
				env, eng, err := runTasks(t, c.cfg, 0, c.edit)
				if err != nil {
					t.Fatal(err)
				}
				if got := outcomeOf(env.Run); got != c.want {
					t.Errorf("got  %+v\nwant %+v", got, c.want)
				}
				if env.Profile.Name == schema.ProfileReasoning {
					if env.Run.Tasks != nil {
						t.Errorf("the reasoning profile has %+v", env.Run.Tasks)
					}
					env.Run.Tasks = &schema.Tasks{}
				} else if n := len(env.Run.Tasks.TemplateChecks); n != len(tasks.TemplateStructures()) {
					t.Errorf("%d template checks", n)
				}
				together := 0
				for _, s := range eng.Served() {
					together = max(together, s.Together)
				}
				if together > max(1, c.cfg.Slots) {
					t.Errorf("%d requests at once with %d slots", together, c.cfg.Slots)
				}
				t.Logf("%s; %s; %s", time.Since(start).Round(time.Second), strings.Join(taskgrade.QuickLines(env.Run.Tasks), " | "), strings.Join(taskgrade.LongLines(env.Run.LongTasks), " | "))
			})
		})
	}
}

// chatty never answers in the asked form.
func chatty(_, _ string, _ int) string {
	return "Well, that is a good question and I would say 7 or so."
}

// A reply that used all its tokens is a cut one, also when the engine reports that it stopped by itself.
func TestStopAtTheLimit(t *testing.T) {
	for _, says := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			env, _, err := runTasks(t, fakeengine.Config{Slots: 4, SaysStop: says, Reply: func(_, _ string, limit int) string {
				if limit > 24 {
					return strings.Repeat("word", limit+1)
				}
				return "The answer is" + strings.Repeat(" ", 4*limit-15) + "712"
			}}, 0, nil)
			if err != nil {
				t.Fatal(err)
			}
			for _, ti := range env.Run.Tasks.Items {
				if !ti.Truncated || !ti.OffForm {
					t.Fatalf("says stop %v: %+v", says, ti)
				}
			}
			for _, task := range env.Run.LongTasks.Tasks {
				for _, r := range task.Rounds {
					if !r.Cut {
						t.Fatalf("says stop %v: a round of %d tokens is not marked as cut", says, r.GenTokens)
					}
				}
			}
		})
	}
}

// Thinking that never ended is no answer, also when only the prompt has its opening tag. Long text of a model that does not think is one.
func TestUnfinishedThinkingIsNotKept(t *testing.T) {
	for _, c := range []struct {
		name    string
		profile schema.Profile
		cfg     fakeengine.Config
		kept    bool
	}{
		{"standard", schema.ProfileStandard, fakeengine.Config{Slots: 4, InText: true, ThinkFor: longOnly(300, 9000)}, false},
		{"reasoning", schema.ProfileReasoning, fakeengine.Config{Slots: 4, InText: true, ThinkFor: longOnly(300, 9000)}, false},
		{"reasoning, never ends", schema.ProfileReasoning, fakeengine.Config{Slots: 1, InText: true, Think: 9000}, false},
		{"no thinking", schema.ProfileReasoning, fakeengine.Config{Slots: 4, Reply: func(_, _ string, limit int) string {
			if limit < 5000 {
				return "17"
			}
			return strings.Repeat("word", 9000)
		}}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				env, _, err := runTasks(t, c.cfg, 0, func(e *runner.Env) { e.Profile = runner.Profiles(c.profile); e.NCtx = 65536 })
				if err != nil {
					t.Fatal(err)
				}
				l := env.Run.LongTasks
				if l.Way != schema.WayThinking || len(l.Tasks) != len(longtasks.IDs) {
					t.Fatalf("%+v", l)
				}
				for _, task := range l.Tasks {
					for i, r := range task.Rounds {
						if !r.Cut || (r.Reply != "") != c.kept || !c.kept && r.Timing != nil {
							t.Fatalf("%s %d: cut %v, timing %v, reply %.60q", task.ID, i, r.Cut, r.Timing, r.Reply)
						}
					}
				}
			})
		})
	}
}

// longOnly thinks briefly before short replies and for a long time before long ones.
func longOnly(short, long int) func(limit int) int {
	return func(limit int) int {
		if limit > 4200 {
			return long
		}
		return short
	}
}

// Compare mode launches the engines with room for the longest conversation, also when nothing can count its tokens.
func TestLaunchContextHoldsTheLongTasks(t *testing.T) {
	f, _ := adapters.Get("vllm")
	for _, p := range []schema.Profile{schema.ProfileStandard, schema.ProfileFull, schema.ProfileReasoning} {
		def := runner.Profiles(p)
		a := &asker{env: &runner.Env{Adapter: noTokenizer{f("http://fake", "m", nil)}, Profile: def, Run: &schema.Run{}}, way: schema.WayThinking}
		if need := longNeed(t.Context(), a); need > def.LaunchCtx {
			t.Errorf("%s: the long tasks need %d tokens, the engine is launched with %d", p, need, def.LaunchCtx)
		} else {
			t.Logf("%s: %d of %d", p, need, def.LaunchCtx)
		}
	}
}

type noTokenizer struct{ adapters.Adapter }

func (noTokenizer) Capabilities() adapters.Caps { return adapters.Caps{} }

// What was measured before the stop is kept, and nothing that did not run counts as an error.
func TestTasksRunStopped(t *testing.T) {
	for _, c := range []struct {
		name  string
		after time.Duration
		check func(o outcome, run *schema.Run) bool
	}{
		{"during the questions", 20 * time.Second, func(o outcome, run *schema.Run) bool {
			return o.items > 50 && o.items < 600 && !o.score && run.LongTasks == nil
		}},
		{"during the long tasks", 100 * time.Second, func(o outcome, run *schema.Run) bool {
			return o.items == 600 && o.score && o.rounds > 0 && o.rounds < allRounds() && o.long == -1
		}},
	} {
		t.Run(c.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				env, _, err := runTasks(t, fakeengine.Config{Slots: 1, Prefill: 100 * time.Millisecond}, c.after, nil)
				if o := outcomeOf(env.Run); !errors.Is(err, context.Canceled) || o.bad+o.failed > 0 || o.right != o.items || !c.check(o, env.Run) {
					t.Errorf("err %v, %+v", err, o)
				}
			})
		})
	}
}

// The second try at a program shows the model what its first program did.
func TestSecondTrySeesTheFirstReply(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		mark := "the first reply of this program"
		_, eng, _ := runTasks(t, fakeengine.Config{Slots: 4, Reply: func(_, prompt string, _ int) string { return mark }}, 0, nil)
		first := longtasks.Messages(longtasks.Cheaper, 1, mark)
		n := 0
		for _, s := range eng.Served() {
			if s.Prompt == first[len(first)-1].Content {
				n++
			}
		}
		if n == 0 {
			t.Error("the second question does not follow from the first reply")
		}
	})
}

// With one slot, one task ends before the next one starts: an engine keeps only the last conversation of a slot.
func TestLongTasksKeepTheirSlot(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		_, eng, _ := runTasks(t, fakeengine.Config{Slots: 1}, 0, nil)
		task := map[string]string{}
		for _, id := range longtasks.IDs {
			for round := range longtasks.Rounds(id) {
				ms := longtasks.Messages(id, round, longtasks.Reference(id, round))
				task[ms[len(ms)-1].Content] = id
			}
		}
		var order []string
		for _, s := range eng.Served() {
			if id := task[s.Prompt]; id != "" && (len(order) == 0 || order[len(order)-1] != id) {
				order = append(order, id)
			}
		}
		if !slices.Equal(order, longtasks.IDs) {
			t.Errorf("the tasks ran as %v", order)
		}
	})
}

// The speed of the long tasks' replies against the engine's own clock.
func TestLongRepliesAreTimed(t *testing.T) {
	for _, c := range []struct {
		name string
		cfg  fakeengine.Config
	}{
		{"alone, drafting", fakeengine.Config{Slots: 1, DraftMax: 4, Accept: map[string]float64{schema.TextCode: 0.6, schema.TextJSON: 0.9}}},
		{"three at once, not drafting", fakeengine.Config{Slots: 4}},
	} {
		t.Run(c.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				c.cfg.Step = 20 * time.Millisecond
				c.cfg.Reply = func(_, prompt string, limit int) string {
					if limit < 100 {
						return "17"
					}
					return strings.Repeat("word", 40+len(prompt)%200)
				}
				env, eng, err := runTasks(t, c.cfg, 0, nil)
				if err != nil {
					t.Fatal(err)
				}
				real := map[string][]fakeengine.Truth{} // two questions of one task can have the same words
				for _, s := range eng.Served() {
					real[s.Prompt] = append(real[s.Prompt], s)
				}
				together := 0
				for _, task := range env.Run.LongTasks.Tasks {
					tokens, ms, realS := 0.0, 0.0, 0.0
					for i, r := range task.Rounds {
						previous := ""
						if i > 0 {
							previous = task.Rounds[i-1].Reply
						}
						msgs := longtasks.Messages(task.ID, i, previous)
						ask := msgs[len(msgs)-1].Content
						s, tm := real[ask][0], r.Timing
						real[ask] = real[ask][1:]
						if s.Tokens != r.GenTokens || r.PromptTokens == 0 || (tm != nil) != (s.Tokens >= schema.MinTimedTokens) {
							t.Fatalf("%s %d: %+v, the engine wrote %d tokens", task.ID, i, r, s.Tokens)
						}
						if tm == nil {
							continue
						}
						if (tm.Draft != nil) != (c.cfg.DraftMax > 0) || tm.InFlight < 1 || tm.InFlight > min(3, c.cfg.Slots) {
							t.Errorf("%s %d: timing %+v", task.ID, i, tm)
						}
						together = max(together, tm.InFlight)
						tokens, ms, realS = tokens+float64(tm.GenTokens-1), ms+tm.DecodeMs, realS+float64(s.Tokens-1)/s.Rate
					}
					if got, want := tokens/ms*1000, tokens/realS; math.Abs(got/want-1) > 0.05 {
						t.Errorf("%s: measured %.0f tok/s, the engine ran at %.0f", task.ID, got, want)
					}
				}
				if together != min(3, c.cfg.Slots) {
					t.Errorf("at most %d at once", together)
				}
			})
		})
	}
}

// The stored runs of the prototype with one slot needed 0.9, 1.0 and 2.4 s per question and about 9, 10 and 24 minutes.
func TestQuickTime(t *testing.T) {
	for _, c := range []struct {
		latency  float64
		together int
		minutes  float64
	}{{0.9, 1, 9}, {1.0, 1, 10}, {2.4, 1, 24}, {1.8, 4, 4.5}} {
		env := &runner.Env{Run: &schema.Run{}, Trial: &runner.Trial{Way: schema.WayChat, Latency: time.Duration(c.latency * float64(time.Second)), Together: c.together}}
		if got := quickTime(env).Minutes(); math.Abs(got-c.minutes) > 0.01 {
			t.Errorf("%.1f s, %d at a time: %.1f min, want %.1f", c.latency, c.together, got, c.minutes)
		}
	}
	p := probed{times: []time.Duration{90, 10, 10, 20, 10, 20, 20, 50}} // the first one was slow
	if p.latency() != 20 {
		t.Errorf("mean %d", p.latency())
	}
}

// The trial questions stand for all of them: as long, and with replies as long. The bounds hold for the texts; the tokens of real models are nearer.
func TestTrialQuestions(t *testing.T) {
	mean := func(items []tasks.Item, form string) (prompt, reply float64) {
		n := 0.0
		for _, it := range items {
			if tasks.QuickForm(it.Index) == form {
				prompt, reply, n = prompt+float64(len(it.Prompt)), reply+float64(len(tasks.QuickReply(it))), n+1
			}
		}
		return prompt / n, reply / n
	}
	seen := map[string]bool{}
	for set := range trialStarts {
		items, levels, kinds := trialItems(set), map[int]bool{}, map[string]bool{}
		for _, it := range items {
			levels[it.Difficulty], kinds[it.Family] = true, true
			q, _, _ := strings.Cut(it.Prompt, "?")
			if seen[q] {
				t.Errorf("set %d repeats %q", set, q)
			}
			seen[q] = true
		}
		if len(items) != trialQuestions || len(levels) < 4 || len(kinds) != 8 {
			t.Errorf("set %d: %d questions, levels %v, kinds %v", set, len(items), levels, kinds)
		}
		for _, form := range []string{tasks.FormRead, tasks.FormWrite} {
			p, r := mean(items, form)
			allP, allR := mean(tasks.QuickItems(), form)
			if math.Abs(p/allP-1) > 0.15 || math.Abs(r/allR-1) > 0.35 {
				t.Errorf("set %d %s: prompts of %.0f bytes, all %.0f; replies of %.1f, all %.1f", set, form, p, allP, r, allR)
			}
		}
	}
}

// What the trial says about the quick questions against what they take, on an engine that is quick with a prompt it has just seen.
func TestQuickTimeIsNear(t *testing.T) {
	for name, cfg := range map[string]fakeengine.Config{
		"chat":           {Slots: 1},
		"opened":         {Slots: 1, Think: 300, Opens: true},
		"an empty block": {Slots: 1, Think: 300, Opens: true, NeedsBlock: true, ShowsBlock: true},
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				cfg.Step, cfg.Prefill, cfg.PerToken, cfg.Warm = 60*time.Millisecond, 200*time.Millisecond, 8*time.Millisecond, true
				var from, to time.Time
				env, _, err := runTasks(t, cfg, 0, func(e *runner.Env) {
					e.Progress = func(ev runner.Event) {
						switch {
						case strings.HasPrefix(ev.Name, "template:"):
							from = time.Now()
						case ev.Name == "quick questions":
							to = time.Now()
						}
					}
				})
				if err != nil {
					t.Fatal(err)
				}
				said, took := quickTime(env), to.Sub(from)
				t.Logf("predicted %s, took %s", said.Round(time.Second), took.Round(time.Second))
				if r := said.Seconds() / took.Seconds(); r < 0.9 || r > 1.1 {
					t.Errorf("predicted %s, took %s", said, took)
				}
			})
		})
	}
}

// What a standard run says before the questions, against the time they then take. The engine is fast with long prompts and slow with every request,
// like one that keeps part of the model in RAM.
func TestQuestionsAreAnnounced(t *testing.T) {
	for _, c := range []struct {
		name    string
		profile schema.Profile
		cfg     fakeengine.Config
		quick   time.Duration // how long 600 questions take
	}{
		{"0.9 s, one slot", schema.ProfileStandard, fakeengine.Config{Slots: 1, Prefill: 880 * time.Millisecond}, 9 * time.Minute},
		{"2.4 s, one slot", schema.ProfileStandard, fakeengine.Config{Slots: 1, Prefill: 2380 * time.Millisecond}, 24 * time.Minute},
		{"0.9 s, four slots", schema.ProfileStandard, fakeengine.Config{Slots: 4, Prefill: 880 * time.Millisecond}, 135 * time.Second},
		{"with thinking", schema.ProfileReasoning, fakeengine.Config{Slots: 4, Prefill: 200 * time.Millisecond, Think: 200}, 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				c.cfg.Step = 10 * time.Millisecond
				eng := fakeengine.New(c.cfg)
				f, _ := adapters.Get("llama.cpp")
				var lines []string
				var first, last time.Time
				var left time.Duration
				_, err := runner.New(runner.Config{Adapter: f("http://fake", "", eng.Client()), Profile: c.profile, Clock: runner.RealClock,
					Phases: map[string]runner.Phase{runner.P1: none(runner.P1), runner.P3b: none(runner.P3b), runner.P4: none(runner.P4), runner.P5: none(runner.P5),
						runner.P6: none(runner.P6), runner.P7: Tasks{}},
					Progress: func(e runner.Event) {
						switch {
						case e.Kind == "note":
							lines = append(lines, e.Msg)
						case e.Kind == "start" && e.Phase == runner.P7:
							left = e.Left
						case strings.HasPrefix(e.Name, "template:"):
							first = time.Now() // the questions follow the last of these checks
						case e.Name == "quick questions" && e.Done == e.Total:
							last = time.Now()
						}
						if e.Phase == runner.P0 && e.LeftKnown {
							t.Errorf("a time before anything was measured: %+v", e)
						}
					}}).Run(context.Background())
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("start of the phase: %s left\n%s", left.Round(time.Second), strings.Join(lines, "\n"))
				all := strings.Join(lines, "\n")
				if !strings.Contains(all, "time left: about ") || !strings.Contains(all, "\nquestions: ") {
					t.Fatal("no announcement")
				}
				if c.quick == 0 {
					if strings.Contains(all, "quick questions") || strings.Contains(all, "short questions") {
						t.Error("the reasoning profile has no quick questions")
					}
					return
				}
				took := last.Sub(first)
				if d := (took - c.quick).Abs(); d > c.quick/10 {
					t.Errorf("the questions took %s, want about %s", took, c.quick)
				}
				if want := "600 quick questions about " + runner.Approx(c.quick); !strings.Contains(all, want) {
					t.Errorf("missing %q", want)
				}
				if left < c.quick {
					t.Errorf("%s left at the start of the phase", left)
				}
			})
		})
	}
}

func length(env *runner.Env, thinking bool) time.Duration {
	d, _ := longTime(env, thinking)
	return d
}

// The predicted length of the long tasks and of the whole phase.
func TestTasksEstimate(t *testing.T) {
	for _, slots := range []int{1, 4} {
		env := &runner.Env{Slots: slots, Run: &schema.Run{Profile: schema.ProfileStandard}, Profile: runner.Profiles(schema.ProfileStandard),
			Planner: runner.NewPlanner(runner.RealClock, runner.Profiles(schema.ProfileStandard))}
		for _, speed := range [][2]float64{{500, 15}, {1500, 40}, {4000, 100}} {
			env.Planner.ObservePP(0, speed[0])
			env.Planner.ObserveTG(0, speed[1])
			t.Logf("%d slots, prompts %4.0f tok/s, replies %3.0f tok/s: long tasks %s, with thinking %s", slots, speed[0], speed[1],
				length(env, false).Round(time.Second), length(env, true).Round(time.Second))
		}
		for _, trial := range []*runner.Trial{nil, {Way: schema.WayChat, Together: 1}} { // not asked, or no answer
			env.Trial = trial
			if _, ok := (Tasks{}).Estimate(env); ok {
				t.Errorf("an estimate without a measured question: %+v", trial)
			}
		}
		env.Trial = &runner.Trial{Way: schema.WayChat, Latency: time.Second, Together: 1}
		if est, ok := (Tasks{}).Estimate(env); !ok || !est.OwnTime || est.Time < 10*time.Minute+length(env, false) {
			t.Errorf("%+v %v", est, ok)
		}
		env.Planner.ObserveTG(0, 5)
		if est, _ := (Tasks{}).Estimate(env); est.Time > 11*time.Minute {
			t.Errorf("long tasks that will be left out are announced: %s", est.Time)
		}
		env.Trial = &runner.Trial{Way: schema.WayThinking, Latency: time.Second, Together: 1}
		if est, ok := (Tasks{}).Estimate(env); !ok || est.Time > time.Minute {
			t.Errorf("questions that will not be asked are announced: %s", est.Time)
		}
	}
}

// Both parts are over their limit. Without the flag they are left out and the line names the flag; with it they run and are announced.
func TestNoTimeLimit(t *testing.T) {
	env := &runner.Env{Slots: 1, Run: &schema.Run{Profile: schema.ProfileStandard}, Profile: runner.Profiles(schema.ProfileStandard),
		Planner: runner.NewPlanner(runner.RealClock, runner.Profiles(schema.ProfileStandard)), Trial: &runner.Trial{Way: schema.WayChat, Latency: 9 * time.Second, Together: 1}}
	env.Planner.ObservePP(0, 500)
	env.Planner.ObserveTG(0, 5)
	quick, long := quickTime(env), length(env, false)
	est, _ := (Tasks{}).Estimate(env)
	want := "questions: quick questions left out, they would take about 1 h 30 min (limit 60; --no-time-limit runs them anyway); long tasks left out, they would take about " +
		runner.Approx(long) + " (limit 30; --no-time-limit runs them anyway)"
	if got := plan(env); len(got) != 1 || got[0] != want || est.Time > 5*time.Minute {
		t.Errorf("%s announced, %q\nwant %q", est.Time, got, want)
	}
	env.NoTimeLimit = true
	est, _ = (Tasks{}).Estimate(env)
	want = "questions: 600 quick questions about 1 h 30 min (9.0 s each, 1 at a time); long tasks about " + runner.Approx(long)
	if got := plan(env); len(got) != 1 || got[0] != want || est.Time < quick+long {
		t.Errorf("%s announced, %q\nwant %q", est.Time, got, want)
	}
}

// An engine without a route for its template can go on writing an assistant message.
func TestOpenReplyInChat(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		for _, name := range []string{"vllm"} {
			eng := fakeengine.New(fakeengine.Config{Step: time.Millisecond, Slots: 4, Think: 300})
			f, _ := adapters.Get(name)
			env := &runner.Env{Adapter: f("http://fake", "m", eng.Client()), Clock: runner.RealClock, RunID: "t", Slots: 4, NCtx: 32768, Run: &schema.Run{}}
			if got := (&asker{env: env, slots: 4}).try(t.Context()); got.Way != schema.WayOpened || got.Block != "" || got.Latency <= 0 {
				t.Errorf("%s: %+v", name, got)
			}
			a := &asker{env: env, slots: 4, block: fakeengine.EmptyBlock}
			if p := a.probe(t.Context(), schema.WayOpened, 2); !p.works() {
				t.Errorf("%s with a block: %+v", name, p)
			}
		}
	})
}

func TestTimeOfOneQuestion(t *testing.T) {
	for d, want := range map[time.Duration]string{0: "under 0.1 s", 26 * time.Millisecond: "under 0.1 s", 100 * time.Millisecond: "0.1 s", 940 * time.Millisecond: "0.9 s"} {
		if got := each(d); got != want {
			t.Errorf("%s: %q, want %q", d, got, want)
		}
	}
}

// The engine checks and the fidelity prompts take much longer with a model that always thinks. What is announced must be near what they take.
func TestAlwaysThinkingIsPredicted(t *testing.T) {
	for _, think := range []int{60, 300, 3000} {
		t.Run(fmt.Sprint(think), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				usual := map[int]int{128: 100, 256: 45, 512: 130} // reply lengths by token limit, as in real runs
				eng := fakeengine.New(fakeengine.Config{Step: 5 * time.Millisecond, Prefill: 100 * time.Millisecond, Slots: 1, Think: think, Opens: true,
					Reply: func(_, _ string, limit int) string {
						return strings.Repeat("word", cmp.Or(usual[limit%runner.RetryAllowance], 12))
					}})
				f, _ := adapters.Get("llama.cpp")
				starts, left, took := map[string]time.Time{}, map[string]time.Duration{}, map[string]time.Duration{}
				_, err := runner.New(runner.Config{Adapter: f("http://fake", "", eng.Client()), Profile: schema.ProfileStandard, Clock: runner.RealClock,
					Phases: map[string]runner.Phase{runner.P1: none(runner.P1), runner.P3b: none(runner.P3b), runner.P3c: none(runner.P3c), runner.P4: none(runner.P4),
						runner.P6: Oracle{}, runner.P7: justPrepare{}, runner.P7b: none(runner.P7b)},
					Progress: func(e runner.Event) {
						switch e.Kind {
						case "start":
							starts[e.Phase], left[e.Phase] = time.Now(), e.Left
						case "end":
							took[e.Phase] = time.Since(starts[e.Phase])
						}
					}}).Run(context.Background())
				if err != nil {
					t.Fatal(err)
				}
				checks, fidelity := left[runner.P5]-left[runner.P6], left[runner.P6]
				t.Logf("engine checks: predicted %s, took %s; fidelity: predicted %s, took %s", checks.Round(time.Second), took[runner.P5].Round(time.Second),
					fidelity.Round(time.Second), took[runner.P6].Round(time.Second))
				for name, x := range map[string][2]time.Duration{"engine checks": {checks, took[runner.P5]}, "fidelity": {fidelity, took[runner.P6]}} {
					if r := x[0].Seconds() / x[1].Seconds(); r < 0.6 || r > 1.7 {
						t.Errorf("%s: predicted %s, took %s", name, x[0], x[1])
					}
				}
			})
		})
	}
}

// As measured with DeepSeek R1 8B on a GTX 1080: 33 tokens/s and about 600 tokens of thinking. The engine checks take several times their budget, the later checks
// find no room, and fidelity ends at the cap.
func TestSlowThinkingIsPredicted(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		eng := fakeengine.New(fakeengine.Config{Step: 30 * time.Millisecond, Prefill: 100 * time.Millisecond, Slots: 1, Think: 600, Opens: true,
			Reply: func(_, _ string, limit int) string { return strings.Repeat("word", 12) }})
		f, _ := adapters.Get("llama.cpp")
		started, left, took := map[string]time.Time{}, map[string]time.Duration{}, map[string]time.Duration{}
		run, err := runner.New(runner.Config{Adapter: f("http://fake", "", eng.Client()), Profile: schema.ProfileStandard, Clock: runner.RealClock,
			Phases: map[string]runner.Phase{runner.P1: none(runner.P1), runner.P3b: none(runner.P3b), runner.P3c: none(runner.P3c), runner.P4: none(runner.P4),
				runner.P6: Oracle{}, runner.P7: justPrepare{}, runner.P7b: none(runner.P7b)},
			Progress: func(e runner.Event) {
				switch e.Kind {
				case "start":
					started[e.Phase], left[e.Phase] = time.Now(), e.Left
				case "end":
					took[e.Phase] = time.Since(started[e.Phase])
				}
			}}).Run(context.Background())
		if err != nil && !errors.Is(err, runner.ErrPartial) {
			t.Fatal(err)
		}
		rest := took[runner.P5] + took[runner.P6]
		t.Logf("before the checks %s, at their start %s, after them %s; took %s and %s; %d checks", left[runner.P3c].Round(time.Second), left[runner.P5].Round(time.Second),
			left[runner.P6].Round(time.Second), took[runner.P5].Round(time.Second), took[runner.P6].Round(time.Second), len(run.EngineChecks))
		if took[runner.P5] < 8*time.Minute {
			t.Fatalf("the engine checks took only %s", took[runner.P5])
		}
		for name, x := range map[string][2]time.Duration{"before the checks": {left[runner.P3c], rest}, "at their start": {left[runner.P5], rest}, "after them": {left[runner.P6], took[runner.P6]}} {
			if r := x[0].Seconds() / x[1].Seconds(); (r < 0.7 || r > 1.4) && (x[0]-x[1]).Abs() > 30*time.Second {
				t.Errorf("%s: predicted %s, took %s", name, x[0], x[1])
			}
		}
	})
}

// justPrepare asks the trial questions and nothing else.
type justPrepare struct{}

func (justPrepare) ID() string                                   { return runner.P7 }
func (justPrepare) Run(context.Context, *runner.Env) error       { return nil }
func (justPrepare) Prepare(ctx context.Context, env *runner.Env) { Tasks{}.Prepare(ctx, env) }
