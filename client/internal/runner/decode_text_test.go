package runner

import (
	"context"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/stories"
)

// Every decode test asks for the same stories in the same order in every run, in a chat and without forcing the reply past its end.
func TestDecodeAsksForTheSameStories(t *testing.T) {
	stories := func(drafting bool, id string) []string {
		f, _ := newFake(3000, 80, 65536, 8)
		var asked []string
		f.failReq = func(r adapters.GenRequest) error {
			if r.MaxTokens != 128 {
				return nil
			}
			if r.Raw || r.IgnoreEOS || r.MinTokens != 0 || len(r.Messages) != 1 {
				t.Errorf("not a plain chat request: raw %v, ignore_eos %v, %d messages", r.Raw, r.IgnoreEOS, len(r.Messages))
				return nil
			}
			text := r.Messages[0].Content
			asked = append(asked, text[strings.LastIndex(text, "\n\n")+2:])
			return nil
		}
		env, _ := perfEnv(t, f, schema.ProfileStandard)
		env.RunID, env.Run.Engine.SpecDecoding = id, drafting
		if drafting {
			env.Run.Engine.Drafting = &schema.Drafting{Reported: &drafting}
		}
		for _, test := range []string{"tg128", "d4096"} {
			it := perfItem(t, schema.ProfileStandard, test)
			if err := env.runPerfItem(context.Background(), it, env.forDrafting(it).Reps); err != nil {
				t.Fatal(err)
			}
		}
		return asked
	}
	for _, c := range []struct {
		drafting bool
		want     []int // tg128, then the two reps at 4k
	}{{false, []int{0, 1, 2, 0, 1}}, {true, []int{0, 1, 2, 3, 4, 5, 0, 1}}} {
		for _, id := range []string{"run-a", "run-b"} {
			got := stories(c.drafting, id)
			if len(got) != len(c.want) {
				t.Fatalf("drafting %v: %d requests, want %d", c.drafting, len(got), len(c.want))
			}
			for i, n := range c.want {
				if got[i] != stories.Request(n) {
					t.Errorf("drafting %v, %s: request %d asks for %.80q, want story %d", c.drafting, id, i, got[i], n)
				}
			}
		}
	}
}

// With drafting, one text decodes faster than another. That is no disturbance: nothing is repeated, dropped or thrown away.
func TestDraftingKeepsEveryRep(t *testing.T) {
	f, _ := newFake(3000, 80, 65536, 8)
	n := 0
	f.speed = func(_, _ int, r adapters.GenRequest) float64 {
		if r.MaxTokens != 128 {
			return 1
		}
		n++
		return []float64{0.5, 2, 1, 1.8, 0.6, 1.2}[(n-1)%6]
	}
	env, _ := perfEnv(t, f, schema.ProfileStandard)
	on := true
	env.Run.Engine.SpecDecoding, env.Run.Engine.Drafting = true, &schema.Drafting{Reported: &on}
	if err := env.runPerfItem(context.Background(), perfItem(t, schema.ProfileStandard, "tg128"), draftingReps); err != nil {
		t.Fatal(err)
	}
	pr := perfByTest(env.Run)["tg128"]
	if pr.Skipped != nil || pr.TG == nil || len(pr.Reps) != draftingReps || n != draftingReps {
		t.Fatalf("%d requests, result %+v", n, pr)
	}
}
