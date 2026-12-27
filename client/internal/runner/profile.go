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
	P3c = "P3c" // speed by kind of text (right after P3)
	P4  = "P4"  // concurrency
	P5  = "P5"  // graded engine checks: chat, tool calls, JSON
	P6  = "P6"  // fidelity
	P7  = "P7"  // chat-template checks, quick questions and long tasks
	P7b = "P7b" // did the speed of the long tasks' replies follow the kind of text (right after P7)
	P8  = "P8"  // the exam: the qbench question set (full profile)
)

var phaseNames = map[string]string{
	P0: "detect", P1: "microbench", P2: "warmup", P3: "base perf",
	P3b: "depth sweep", P3c: "kinds of text", P4: "concurrency", P5: "engine checks", P6: "fidelity", P7: "questions", P7b: "kinds of text", P8: "exam",
}

// ProfileDef is the static definition of a profile (BENCHMARK_SPEC §1).
type ProfileDef struct {
	Name    schema.Profile
	Target  time.Duration
	Cap     time.Duration // hard wall-clock cap, not counting the depth sweep
	Phases  []string      // enabled phases, in order
	Budgets map[string]time.Duration

	Depths         []int // perf depths (tokens already in context)
	RequiredDepths []int // depths that are "required" items
	Reps           map[string]int
	ConcLevels     []int
	// LaunchCtx is the context compare mode launches engines with when a larger one is not known to fit
	// entirely in VRAM (BENCHMARK_SPEC §11).
	LaunchCtx int
	// MaxGenTokens caps a single generation for the reasoning-on profile, where thinking consumes part
	// of max_tokens. Zero means no profile-specific cap (the item's own budget applies).
	MaxGenTokens int
}

// DeepLevels are the nominal depths of the standard and full profiles. A run measures those its server can hold.
var DeepLevels = []int{4096, 16384, 32768, 65536, 131072, 262144}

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
			Phases: []string{P0, P1, P2, P3, P5, P6, P3b},
			// P3 fits the extra pp2048 reps alongside pp512/tg128 (quick still has no P4/P7 and keeps its cap).
			Budgets: secs(map[string]int{P0: 25, P1: 20, P2: 10, P3: 150, P5: 30, P6: 60}),
			Depths:  []int{4096}, RequiredDepths: []int{4096}, LaunchCtx: 8192,
			// Three base reps (suite 1.5): the headline tg128/pp2048 (and secondary pp512) need a real median.
			Reps: map[string]int{"base": 3, "depth": 1},
		}
	case schema.ProfileReasoning:
		// Thinking stays on for perf and in P7, which has only the long tasks here, not for the engine checks (P5). The oracle (P6) is
		// deliberately omitted: greedy reference probes must keep thinking off to stay comparable with the other profiles.
		return ProfileDef{
			Name: p, Target: 12 * time.Minute, Cap: 16 * time.Minute,
			Phases:  []string{P0, P1, P2, P3, P5, P7},
			Budgets: secs(map[string]int{P0: 45, P1: 30, P2: 10, P3: 180, P5: 90}),
			Depths:  []int{4096}, RequiredDepths: []int{4096}, LaunchCtx: 16384, // the long tasks with thinking need about 12,000
			Reps:         map[string]int{"base": 2, "depth": 1},
			MaxGenTokens: 256,
		}
	case schema.ProfileFull:
		return ProfileDef{
			Name: p, Target: 45 * time.Minute, Cap: 60 * time.Minute,
			// P8 (qbench accuracy) is untimed and pauses the planner clock; the 60m cap applies to
			// the timed phases, and P8 runs after them.
			Phases:  []string{P0, P1, P2, P3, P3c, P5, P6, P7, P7b, P3b, P4, P8},
			Budgets: secs(map[string]int{P0: 60, P1: 60, P2: 15, P3: 300, P5: 480, P6: 360, P7: 900, P4: 360, P8: 1800}),
			Depths:  DeepLevels, RequiredDepths: []int{4096}, LaunchCtx: 135168,
			Reps:       map[string]int{"base": 3, "d4096": 2, "d16384": 2, "depth": 1},
			ConcLevels: []int{1, 2, 4, 8, 16, 32},
		}
	default:
		return ProfileDef{
			Name: schema.ProfileStandard, Target: 15 * time.Minute, Cap: 20 * time.Minute,
			// Risky sweeps last: base perf -> accuracy -> deep context -> concurrency. The planner
			// reserves P4 up front so earlier phases cannot starve it. P3b has no budget: it runs on its own time,
			// on top of the cap, for as deep as the server's context goes.
			Phases:  []string{P0, P1, P2, P3, P3c, P5, P6, P7, P7b, P3b, P4},
			Budgets: secs(map[string]int{P0: 45, P1: 45, P2: 15, P3: 150, P5: 120, P6: 120, P7: 210, P4: 90}),
			Depths:  DeepLevels, RequiredDepths: []int{4096}, LaunchCtx: 36864,
			Reps:       map[string]int{"base": 3, "d4096": 2, "d16384": 2, "depth": 1},
			ConcLevels: []int{1, 2, 4, 8},
		}
	}
}

func (p ProfileDef) repsForDepth(d int) int {
	if n, ok := p.Reps["d"+itoa(d)]; ok {
		return n
	}
	return p.Reps["depth"]
}

// untimed reports phases that are untimed accuracy work (BENCHMARK_SPEC §8.3, §8.5): their wall
// time is paused out of the planner clock and the hard cap does not truncate them.
func untimed(id string) bool { return id == P7 || id == P8 }

func (p ProfileDef) enabled(id string) bool {
	for _, x := range p.Phases {
		if x == id {
			return true
		}
	}
	return false
}
