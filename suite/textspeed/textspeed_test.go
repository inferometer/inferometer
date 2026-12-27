package textspeed

import (
	"crypto/sha256"
	"encoding/hex"
	"math"
	"slices"
	"testing"

	"github.com/inferometer/inferometer/schema"
)

// Another prompt measures something else. Changing one needs a suite MAJOR bump (BENCHMARK_SPEC §12).
func TestPromptsAreFrozen(t *testing.T) {
	want := map[string]string{
		schema.TextProse: "fce9aa7cafe7ce05",
		schema.TextCode:  "34ea6229ac951208",
		schema.TextJSON:  "7e8336da0cb1ed48",
	}
	var kinds []string
	for _, p := range Prompts() {
		kinds = append(kinds, p.Kind)
		h := sha256.Sum256([]byte(p.Text))
		if got := hex.EncodeToString(h[:8]); got != want[p.Kind] {
			t.Errorf("%s prompt changed: %s", p.Kind, got)
		}
	}
	if !slices.Equal(kinds, schema.TextKinds) {
		t.Errorf("kinds %v, want %v", kinds, schema.TextKinds)
	}
}

func timed(n, tokens int, ms float64, inFlight int) []schema.LongRound {
	out := make([]schema.LongRound, n)
	for i := range out {
		out[i] = schema.LongRound{Timing: &schema.ReplyTiming{GenTokens: tokens, DecodeMs: ms, InFlight: inFlight, Draft: &schema.DraftCounts{Offered: 10, Accepted: 6}}}
	}
	return out
}

func TestSummary(t *testing.T) {
	hit, skip := true, schema.SkipThinking
	st := &schema.Stat{Median: 50, N: 1}
	run := &schema.Run{TextSpeed: []schema.TextSpeed{
		{Kind: "prose", TG: st, GenTokens: 256, Reps: []schema.Rep{{}}},
		{Kind: "code", TG: st, CacheHit: &hit},
		{Kind: "json", Skipped: &skip},
	}, LongTasks: &schema.LongTasks{Tasks: []schema.LongTask{
		{ID: "faults", Rounds: slices.Concat(timed(6, 101, 1000, 4), timed(5, 101, 100, 1), timed(9, 40, 100, 4))},   // most ran four at once; 40 tokens are too few
		{ID: "boxes", Rounds: slices.Concat(timed(5, 101, 1000, 2), timed(5, 101, 500, 1))},                          // a tie: the less crowded ones
		{ID: "cheaper", Rounds: append(timed(4, 101, 1000, 1), schema.LongRound{Error: "http"}, schema.LongRound{})}, // too few
	}}}
	got := Summary(run)
	want := []Row{{Source: "test", Kind: "prose", TG: 50, Replies: 1, GenTokens: 256, InFlight: 1},
		{Source: "tasks", Kind: "faults", TG: 100, Replies: 6, GenTokens: 606, InFlight: 4, Draft: &schema.DraftCounts{Offered: 60, Accepted: 36}},
		{Source: "tasks", Kind: "boxes", TG: 200, Replies: 5, GenTokens: 505, InFlight: 1, Draft: &schema.DraftCounts{Offered: 50, Accepted: 30}}}
	if len(got) != len(want) {
		t.Fatalf("got %+v", got)
	}
	for i, w := range want {
		g := got[i]
		if (g.Draft == nil) != (w.Draft == nil) || g.Draft != nil && *g.Draft != *w.Draft || math.Abs(g.TG-w.TG) > 1e-9 {
			t.Errorf("row %d: %+v, want %+v", i, g, w)
		}
		g.Draft, w.Draft, g.TG, w.TG = nil, nil, 0, 0
		if g != w {
			t.Errorf("row %d: %+v, want %+v", i, g, w)
		}
	}
	// Four at once has only faults, two only boxes, one both: the comparison is made there.
	if g, ok := TaskGap(run); !ok || g.Fast != "faults" || g.Slow != "boxes" || math.Abs(g.FastTG-1000) > 1e-9 || math.Abs(g.SlowTG-200) > 1e-9 {
		t.Errorf("gap %+v %v", g, ok)
	}
	if _, ok := TaskGap(&schema.Run{}); ok {
		t.Error("a gap without replies")
	}
	if got := Summary(&schema.Run{}); got != nil {
		t.Errorf("a run without timings: %+v", got)
	}
}
