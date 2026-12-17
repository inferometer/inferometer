package runner

import (
	"testing"

	"github.com/inferometer/inferometer/schema"
)

// pp2048 is the headline prefill test in every profile, including quick: Required, priority 0, base reps.
func TestPP2048IsRequiredHeadlineInEveryProfile(t *testing.T) {
	for _, p := range []schema.Profile{schema.ProfileQuick, schema.ProfileStandard, schema.ProfileFull, schema.ProfileReasoning} {
		def := Profiles(p)
		var got *Item
		for _, it := range BasePerfItems(def) {
			if it.ID == "pp2048" {
				v := it
				got = &v
			}
		}
		if got == nil {
			t.Fatalf("%s: pp2048 missing from BasePerfItems", p)
		}
		if !got.Required || got.Priority != 0 {
			t.Errorf("%s: pp2048 Required=%v Priority=%d, want true/0", p, got.Required, got.Priority)
		}
		if got.PromptTokens != 2048 || got.GenTokens != 1 || got.Reps != def.Reps["base"] {
			t.Errorf("%s: pp2048 item = %+v, want prompt 2048, gen 1, reps %d", p, *got, def.Reps["base"])
		}
	}
}

// Quick keeps its own cap and phases (no P4/P7), but its P3 has the budget to fit pp2048 alongside pp512/tg128.
func TestQuickProfileKeepsOwnCapAndFitsPP2048(t *testing.T) {
	def := Profiles(schema.ProfileQuick)
	if def.Cap != 7*60_000_000_000 { // 7 minutes in nanoseconds
		t.Errorf("quick cap = %v, want 7m", def.Cap)
	}
	if def.Budgets[P3] < Profiles(schema.ProfileStandard).Budgets[P3] {
		t.Errorf("quick P3 budget %v is below standard %v; pp2048 rep budget would be squeezed", def.Budgets[P3], Profiles(schema.ProfileStandard).Budgets[P3])
	}
	for _, ph := range def.Phases {
		if ph == P4 || ph == P7 {
			t.Fatalf("quick profile unexpectedly includes %s", ph)
		}
	}
}
