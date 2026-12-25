package runner

import (
	"context"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/passages"
)

// Every decode test lets the model continue the same passages in the same order in every run, as a plain completion.
func TestDecodeContinuesTheSamePassages(t *testing.T) {
	continued := func(drafting bool, id string) []string {
		f, _ := newFake(3000, 80, 65536, 8)
		var asked []string
		f.failReq = func(r adapters.GenRequest) error {
			if r.MaxTokens != 128 {
				return nil
			}
			if !r.Raw || !r.IgnoreEOS || len(r.Messages) != 0 {
				t.Errorf("not a plain completion: raw %v, ignore_eos %v, %d messages", r.Raw, r.IgnoreEOS, len(r.Messages))
			}
			asked = append(asked, r.Prompt)
			return nil
		}
		env, _ := perfEnv(t, f, schema.ProfileStandard)
		env.RunID, env.Run.Engine.SpecDecoding = id, drafting
		if drafting {
			env.Run.Engine.Drafting = &schema.Drafting{Reported: &drafting}
		}
		for _, test := range []string{"tg128", "d4096", "d32768"} {
			it := perfItem(t, schema.ProfileStandard, test)
			if err := env.runPerfItem(context.Background(), it, env.forDrafting(it).Reps); err != nil {
				t.Fatal(err)
			}
		}
		return asked
	}
	for _, c := range []struct {
		drafting bool
		want     []int // tg128, then 4k and 32k: never the same passage twice
	}{{false, []int{0, 1, 2, 6, 7, 12}}, {true, []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 12}}} {
		for _, id := range []string{"run-a", "run-b"} {
			got := continued(c.drafting, id)
			if len(got) != len(c.want) {
				t.Fatalf("drafting %v: %d requests, want %d", c.drafting, len(got), len(c.want))
			}
			for i, n := range c.want {
				if !strings.HasSuffix(got[i], passages.Text(n)) {
					t.Errorf("drafting %v, %s: request %d does not end in passage %d", c.drafting, id, i, n)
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
