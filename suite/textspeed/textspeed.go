// Package textspeed holds the fixed prompts of the speed-by-kind-of-text test (BENCHMARK_SPEC §6.7) and sums its results up. Everyone gets the
// same prompts: changing one changes what the test measures and needs a suite MAJOR bump (§12).
package textspeed

import (
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/tasks"
)

// GenTokens is the length of each reply. Every prompt asks for far more, so a model that follows it is cut off here
// and does not have to be forced past its natural end, where it would write repetitive text.
const GenTokens = 256

// Prompt is the request for one kind of text.
type Prompt struct {
	Kind string // schema.Text*
	Text string
}

// Prompts returns the prompts in the order they run.
func Prompts() []Prompt {
	return []Prompt{
		{schema.TextProse, "Write a short story of about 1000 words about a lighthouse keeper who finds a locked wooden box on the beach after a storm. " +
			"Use plain paragraphs only: no title, no headings, no lists. Start directly with the first sentence of the story."},
		{schema.TextCode, "Write a Python module of about 300 lines that manages the stock of a small shop in memory. It has a class for a product, " +
			"a class for a stock movement and a class for the inventory, with methods to add, remove, move, search, sort and report, " +
			"input checks, type hints and docstrings. After the classes, write a unit test for every method. " +
			"Output only the code, without any explanation. Start directly with the first line of the code."},
		{schema.TextJSON, "Output a JSON array of 40 made-up library books. Every element is an object with exactly these keys: " +
			"\"id\" (integer), \"title\" (string), \"author\" (string), \"year\" (integer), \"genre\" (string), \"pages\" (integer), " +
			"\"available\" (boolean) and \"tags\" (array of three strings). Indent with two spaces. " +
			"Output only the JSON, without any explanation. Start directly with the character [."},
	}
}

// Row is the decode speed of one kind of text in one run.
type Row struct {
	Source string `json:"source"` // SourceTest | SourceTasks
	// Kind is a schema.Text* kind for the test, a task family for the task replies.
	Kind string `json:"kind"`
	// TG is in tokens per second. For the task replies it is all their tokens over all their decode time.
	TG        float64 `json:"tg"`
	Replies   int     `json:"replies"`
	GenTokens int     `json:"gen_tokens"`
	// InFlight is how many replies the engine wrote at once. Only 1 is comparable with a single-stream decode speed.
	InFlight int                 `json:"in_flight"`
	Draft    *schema.DraftCounts `json:"draft,omitempty"`
}

const (
	SourceTest  = "test"
	SourceTasks = "tasks"
	// MinReplies is the fewest timed replies of a task family that give it a speed.
	MinReplies = 5
)

// longPromptFamily has prompts of thousands of tokens, which slow decoding down whatever the text is.
const longPromptFamily = "kv_retrieve"

// SuspectRatio is how much faster one kind of text must be before drafting is suspected (BENCHMARK_SPEC §6.7 has the
// measurements behind it).
const SuspectRatio = 1.25

// TaskGap returns the fastest and the slowest task family, among those timed with the same number of replies at once,
// when they are at least SuspectRatio apart.
func TaskGap(rows []Row) (schema.SpeedGap, bool) {
	load, most := map[int]int{}, 0
	for _, r := range rows {
		if r.Source == SourceTasks {
			if load[r.InFlight]++; load[r.InFlight] > load[most] || load[r.InFlight] == load[most] && r.InFlight < most {
				most = r.InFlight
			}
		}
	}
	var g schema.SpeedGap
	for _, r := range rows {
		if r.Source != SourceTasks || r.InFlight != most {
			continue
		}
		if r.TG > g.FastTG {
			g.Fast, g.FastTG = r.Kind, r.TG
		}
		if g.SlowTG == 0 || r.TG < g.SlowTG {
			g.Slow, g.SlowTG = r.Kind, r.TG
		}
	}
	return g, g.SlowTG > 0 && g.FastTG >= SuspectRatio*g.SlowTG
}

// TestGap returns JSON against prose in the fixed test, when JSON is at least SuspectRatio times as fast. Only this direction
// counts: a drafter guesses JSON best, while a disturbance hits any kind.
func TestGap(rows []Row) (schema.SpeedGap, bool) {
	tg := map[string]float64{}
	for _, r := range rows {
		if r.Source == SourceTest {
			tg[r.Kind] = r.TG
		}
	}
	g := schema.SpeedGap{Fast: schema.TextJSON, FastTG: tg[schema.TextJSON], Slow: schema.TextProse, SlowTG: tg[schema.TextProse]}
	return g, g.SlowTG > 0 && g.FastTG >= SuspectRatio*g.SlowTG
}

// Summary returns the usable speeds of a run: the fixed test first, then the task families in suite order. It leaves out
// what was skipped, served from a cache or disturbed by other traffic.
func Summary(run *schema.Run) []Row {
	var out []Row
	for _, t := range run.TextSpeed {
		if t.Skipped != nil || t.TG == nil || t.TG.Median <= 0 || t.Contaminated || (t.CacheHit != nil && *t.CacheHit) {
			continue
		}
		out = append(out, Row{Source: SourceTest, Kind: t.Kind, TG: t.TG.Median, Replies: len(t.Reps), GenTokens: t.GenTokens, InFlight: 1, Draft: drafted(t.Draft)})
	}
	if run.Tasks == nil {
		return out
	}
	by := map[string]map[int][]*schema.ReplyTiming{} // family, replies at once
	for i := range run.Tasks.Items {
		it := &run.Tasks.Items[i]
		tm := it.Timing
		if tm == nil || it.Errored || tm.GenTokens < schema.MinTimedTokens || tm.DecodeMs <= 0 {
			continue
		}
		if by[it.Family] == nil {
			by[it.Family] = map[int][]*schema.ReplyTiming{}
		}
		by[it.Family][tm.InFlight] = append(by[it.Family][tm.InFlight], tm)
	}
	for _, f := range tasks.Names() {
		// Speeds under different load are not one number: take the load that most replies had.
		var best []*schema.ReplyTiming
		for _, ts := range by[f] {
			if len(ts) > len(best) || len(ts) == len(best) && len(ts) > 0 && ts[0].InFlight < best[0].InFlight {
				best = ts
			}
		}
		if len(best) < MinReplies || f == longPromptFamily {
			continue
		}
		r := Row{Source: SourceTasks, Kind: f, Replies: len(best), InFlight: best[0].InFlight}
		intervals, ms, drafts := 0, 0.0, schema.DraftCounts{}
		for _, t := range best {
			r.GenTokens += t.GenTokens
			intervals += t.GenTokens - 1
			ms += t.DecodeMs
			if t.Draft != nil {
				drafts.Offered += t.Draft.Offered
				drafts.Accepted += t.Draft.Accepted
			}
		}
		r.TG = float64(intervals) / ms * 1000
		if drafts.Offered > 0 {
			r.Draft = &drafts
		}
		out = append(out, r)
	}
	return out
}

// drafted drops counts of an engine that sends them without having drafted.
func drafted(d *schema.DraftCounts) *schema.DraftCounts {
	if d == nil || d.Offered == 0 {
		return nil
	}
	return d
}
