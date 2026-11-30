package runner

import (
	"time"

	"github.com/inferometer/inferometer/schema"
)

// Phase ids (BENCHMARK_SPEC §1).
const (
	P0  = "P0"  // detect + probe + calibration
	P1  = "P1"  // microbench
	P2  = "P2"  // warmup
	P3  = "P3"  // base perf sweep
	P3b = "P3b" // deep-context sweep (after P7, before P4)
	P4  = "P4"  // concurrency
	P5  = "P5"  // scenarios
	P6  = "P6"  // fidelity
	P7  = "P7"  // tasks
)

var phaseNames = map[string]string{
	P0: "detect", P1: "microbench", P2: "warmup", P3: "base perf",
	P3b: "depth sweep", P4: "concurrency", P5: "scenarios", P6: "fidelity", P7: "tasks",
}

// ProfileDef is the static definition of a profile (BENCHMARK_SPEC §1).
type ProfileDef struct {
	Name    schema.Profile
	Target  time.Duration
	Cap     time.Duration // hard wall-clock cap
	Phases  []string      // enabled phases, in order
	Budgets map[string]time.Duration

	Depths         []int // perf depths (tokens already in context)
	RequiredDepths []int // depths that are "required" items
	Reps           map[string]int
	ConcLevels     []int
	TaskMultiplier int
	// MaxGenTokens caps a single generation for the reasoning-on profile, where thinking consumes part
	// of max_tokens. Zero means no profile-specific cap (the item's own budget applies).
	MaxGenTokens int
}

func secs(m map[string]int) map[string]time.Duration {
	out := map[string]time.Duration{}
	for k, v := range m {
		out[k] = time.Duration(v) * time.Second
	}
	return out
}

// Profiles returns the definition for a profile (unknown names fall back to standard).
func Profiles(p schema.Profile) ProfileDef {
	switch p {
	case schema.ProfileQuick:
		return ProfileDef{
			Name: p, Target: 5 * time.Minute, Cap: 7 * time.Minute,
			// Accuracy (P5/P6) runs before the risky depth sweep, so a depth OOM cannot lose it.
			Phases:  []string{P0, P1, P2, P3, P5, P6, P3b},
			Budgets: secs(map[string]int{P0: 25, P1: 20, P2: 10, P3: 100, P5: 30, P6: 60, P3b: 30}),
			Depths:  []int{4096}, RequiredDepths: []int{4096},
			// Three base reps (suite 1.5): the headline tg128/pp512 need a real median; the quick run is
			// ~100 s, so one extra rep per base item is cheap and removes the two-rep mean/median trap.
			Reps:           map[string]int{"base": 3, "depth": 1},
			TaskMultiplier: 0,
		}
	case schema.ProfileReasoning:
		// Thinking stays on for perf, scenarios and tasks. The oracle/fidelity phase is deliberately omitted:
		// greedy reference probes must keep thinking off to stay comparable with the other profiles.
		return ProfileDef{
			Name: p, Target: 12 * time.Minute, Cap: 16 * time.Minute,
			Phases:  []string{P0, P1, P2, P3, P5, P7},
			Budgets: secs(map[string]int{P0: 45, P1: 30, P2: 10, P3: 180, P5: 90, P7: 300}),
			Depths:  []int{4096}, RequiredDepths: []int{4096},
			Reps:           map[string]int{"base": 2, "depth": 1},
			TaskMultiplier: 2,
			MaxGenTokens:   256,
		}
	case schema.ProfileFull:
		return ProfileDef{
			Name: p, Target: 45 * time.Minute, Cap: 60 * time.Minute,
			Phases:  []string{P0, P1, P2, P3, P5, P6, P7, P3b, P4},
			Budgets: secs(map[string]int{P0: 60, P1: 60, P2: 15, P3: 300, P5: 480, P6: 360, P7: 900, P3b: 600, P4: 360}),
			Depths:  []int{4096, 16384, 32768, 65536, 131072}, RequiredDepths: []int{4096},
			Reps:           map[string]int{"base": 3, "d4096": 2, "d16384": 2, "depth": 1},
			ConcLevels:     []int{1, 2, 4, 8, 16, 32},
			TaskMultiplier: 3,
		}
	default:
		return ProfileDef{
			Name: schema.ProfileStandard, Target: 15 * time.Minute, Cap: 20 * time.Minute,
			// Risky sweeps last: base perf -> accuracy -> deep context -> concurrency. The planner
			// reserves P3b+P4 up front so earlier phases cannot starve them.
			Phases:  []string{P0, P1, P2, P3, P5, P6, P7, P3b, P4},
			Budgets: secs(map[string]int{P0: 45, P1: 45, P2: 15, P3: 150, P5: 120, P6: 120, P7: 210, P3b: 120, P4: 90}),
			Depths:  []int{4096, 16384, 32768}, RequiredDepths: []int{4096},
			Reps:           map[string]int{"base": 3, "d4096": 2, "d16384": 2, "depth": 1},
			ConcLevels:     []int{1, 2, 4, 8},
			TaskMultiplier: 1,
		}
	}
}

func (p ProfileDef) repsForDepth(d int) int {
	if n, ok := p.Reps["d"+itoa(d)]; ok {
		return n
	}
	return p.Reps["depth"]
}

func (p ProfileDef) enabled(id string) bool {
	for _, x := range p.Phases {
		if x == id {
			return true
		}
	}
	return false
}
