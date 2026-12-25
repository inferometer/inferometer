package phases

import (
	"context"
	"math"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/fakeengine"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/tasks"
)

// The speed of the task replies, pooled per family, against the engine's own clock.
func TestTaskRepliesAreTimed(t *testing.T) {
	for _, c := range []struct {
		name  string
		slots int
		cfg   fakeengine.Config
	}{
		{"alone, drafting", 1, fakeengine.Config{Step: 20 * time.Millisecond, DraftMax: 4, Accept: map[string]float64{schema.TextProse: 0.3, schema.TextCode: 0.6, schema.TextJSON: 0.9}}},
		{"four at once, not drafting", 4, fakeengine.Config{Step: 20 * time.Millisecond}},
	} {
		t.Run(c.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				c.cfg.Slots = c.slots
				c.cfg.Reply = func(_, prompt string, _ int) string { return strings.Repeat("word", 40+len(prompt)%80) }
				eng := fakeengine.New(c.cfg)
				f, _ := adapters.Get("llama.cpp")
				def := runner.Profiles(schema.ProfileStandard)
				env := &runner.Env{Adapter: f("http://fake", "", eng.Client()), Clock: runner.RealClock, RunID: "t", Slots: c.slots, NCtx: 32768,
					Run: &schema.Run{Profile: schema.ProfileStandard}, Planner: runner.NewPlanner(runner.RealClock, def), Profile: def}
				if err := (Tasks{}).Run(context.Background(), env); err != nil {
					t.Fatal(err)
				}
				real := map[string]fakeengine.Truth{}
				for _, s := range eng.Served() {
					real[s.Prompt] = s // the last attempt, as the client keeps it
				}
				type sum struct{ tokens, ms, realS, n float64 }
				sums := map[string]*sum{}
				timed, together := 0, 0
				for _, ti := range env.Run.Tasks.Items {
					it, _ := tasks.ItemAt(2, ti.Family, ti.Index)
					s := real[it.Prompt]
					if tm := ti.Timing; (tm != nil) != (s.Tokens >= schema.MinTimedTokens) {
						t.Errorf("%s/%d: %d tokens, timing %+v", ti.Family, ti.Index, s.Tokens, tm)
					} else if tm != nil {
						timed++
						if tm.GenTokens != s.Tokens || (tm.Draft != nil) != (c.cfg.DraftMax > 0) || tm.InFlight < 1 || tm.InFlight > c.slots {
							t.Errorf("%s/%d: timing %+v, engine wrote %d tokens", ti.Family, ti.Index, tm, s.Tokens)
						}
						together = max(together, tm.InFlight)
						if sums[ti.Family] == nil {
							sums[ti.Family] = &sum{}
						}
						g := sums[ti.Family]
						g.tokens, g.ms, g.realS, g.n = g.tokens+float64(tm.GenTokens-1), g.ms+tm.DecodeMs, g.realS+float64(s.Tokens-1)/s.Rate, g.n+1
					}
				}
				if timed < 150 || together != c.slots {
					t.Errorf("%d of %d replies timed, at most %d at once, want %d", timed, len(env.Run.Tasks.Items), together, c.slots)
				}
				for f, g := range sums {
					if g.n < 5 {
						continue
					}
					got, want := g.tokens/g.ms*1000, g.tokens/g.realS
					t.Logf("%-12s %2.0f replies: measured %.0f, real %.0f tok/s (%+.1f%%)", f, g.n, got, want, 100*(got/want-1))
					if math.Abs(got/want-1) > 0.05 {
						t.Errorf("%s: measured %.0f tok/s, the engine ran at %.0f", f, got, want)
					}
				}
			})
		})
	}
}
