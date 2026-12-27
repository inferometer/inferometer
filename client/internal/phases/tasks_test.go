package phases

import (
	"context"
	"errors"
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
	o.way, o.skipped, o.items, o.retried, o.long = t.Way, str(t.Skipped), len(t.Items), t.Retries > 0, -1
	var rs []tasks.Result
	for kind, s := range t.Summary {
		o.right, o.off, o.bad = o.right+s.Correct, o.off+s.OffForm, o.bad+s.Errors
		rs = append(rs, tasks.Result{Family: kind, Correct: s.Correct, Total: s.N})
	}
	_, o.score = tasks.QuickScore(rs)
	if l := run.LongTasks; l != nil {
		o.longWay, o.longSkipped, o.retried = l.Way, str(l.Skipped), o.retried || l.Retries > 0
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
		{"hangs on every prompt", fakeengine.Config{Slots: 1, Prefill: 3 * time.Minute}, nil, // long replies may take that long, short ones not
			outcome{way: chat, items: 13, bad: 13, longWay: chat, rounds: all, long: 100}},
		{"slow", fakeengine.Config{Slots: 1}, func(e *runner.Env) { e.Planner.ObservePP(0, 500); e.Planner.ObserveTG(0, 5) },
			with(func(o *outcome) { o.longWay, o.longSkipped, o.rounds, o.long = "", schema.SkipTooSlow, 0, -1 })},
		{"small context", fakeengine.Config{Slots: 4}, func(e *runner.Env) { e.NCtx = 4096 },
			with(func(o *outcome) { o.longWay, o.longSkipped, o.rounds, o.long = "", schema.SkipCtx, 0, -1 })},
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
				if n := len(env.Run.Tasks.TemplateChecks); n != len(tasks.TemplateStructures()) {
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

// The announced time against the time the phase takes, for an engine whose speed is known.
func TestTasksEstimate(t *testing.T) {
	for _, slots := range []int{1, 4} {
		synctest.Test(t, func(t *testing.T) {
			env := &runner.Env{Slots: slots, Run: &schema.Run{Profile: schema.ProfileStandard}, Planner: runner.NewPlanner(runner.RealClock, runner.Profiles(schema.ProfileStandard))}
			for _, speed := range [][2]float64{{500, 15}, {1500, 40}, {4000, 100}} {
				env.Planner.ObservePP(0, speed[0])
				env.Planner.ObserveTG(0, speed[1])
				est, ok := Tasks{}.Estimate(env)
				t.Logf("%d slots, prompts %4.0f tok/s, replies %3.0f tok/s: checks %s, questions %s, long tasks %s, all %s", slots, speed[0], speed[1],
					templateCost(env, slots).Round(time.Second), quickTime(env).Round(time.Second), longTime(env, false).Round(time.Second), est.Time.Round(time.Second))
				if !ok || !est.OwnTime || est.Time < time.Minute || est.Time > time.Hour {
					t.Errorf("%+v", est)
				}
			}
			env.Planner.ObserveTG(0, 5)
			if est, _ := (Tasks{}).Estimate(env); slots == 1 && est.Time > longLimit {
				t.Errorf("long tasks that will not run are announced: %s", est.Time)
			}
		})
	}
}
