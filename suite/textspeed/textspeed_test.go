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

func timed(family string, n, tokens int, ms float64, inFlight int) []schema.TaskItem {
	out := make([]schema.TaskItem, n)
	for i := range out {
		out[i] = schema.TaskItem{Family: family, Index: i, Timing: &schema.ReplyTiming{GenTokens: tokens, DecodeMs: ms, InFlight: inFlight,
			Draft: &schema.DraftCounts{Offered: 10, Accepted: 6}}}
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
	}, Tasks: &schema.Tasks{Items: slices.Concat(
		timed("json_fill", 6, 101, 1000, 4), timed("json_fill", 5, 101, 100, 1), // most replies ran four at once
		timed("strings", 5, 101, 1000, 2), timed("strings", 5, 101, 500, 1), // a tie: the less crowded ones
		timed("trace", 4, 101, 1000, 1),         // too few
		timed("doc_qa", 9, 101, 1000, 1),        // long prompts
		timed("calendar", 9, 40, 100, 1),        // too short
		[]schema.TaskItem{{Family: "calendar"}}, // not timed
	)}}
	got := Summary(run)
	want := []Row{{Source: "test", Kind: "prose", TG: 50, Replies: 1, GenTokens: 256, InFlight: 1},
		{Source: "tasks", Kind: "json_fill", TG: 100, Replies: 6, GenTokens: 606, InFlight: 4, Draft: &schema.DraftCounts{Offered: 60, Accepted: 36}},
		{Source: "tasks", Kind: "strings", TG: 200, Replies: 5, GenTokens: 505, InFlight: 1, Draft: &schema.DraftCounts{Offered: 50, Accepted: 30}}}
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
	if got := Summary(&schema.Run{}); got != nil {
		t.Errorf("a run without timings: %+v", got)
	}
}
