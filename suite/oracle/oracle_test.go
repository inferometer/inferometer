package oracle

import (
	"flag"
	"os"
	"reflect"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "rewrite testdata/prompts.sha256")

func TestShape(t *testing.T) {
	ps := Prompts()
	if len(ps) != 24 {
		t.Fatalf("want 24 prompts, got %d", len(ps))
	}
	cats := map[string]int{}
	for i, pr := range ps {
		want := "o" + string(rune('0'+(i+1)/10)) + string(rune('0'+(i+1)%10))
		if pr.ID != want {
			t.Errorf("prompt %d id %s want %s", i, pr.ID, want)
		}
		if pr.Raw == "" || len(pr.Chat) == 0 || pr.Chat[0].Role != "user" || pr.Chat[0].Content == "" {
			t.Errorf("%s incomplete", pr.ID)
		}
		cats[strings.SplitN(pr.Category, "-", 2)[0]]++
	}
	for _, c := range []string{"prose", "factual", "code", "arithmetic", "multilingual"} {
		if cats[c] == 0 {
			t.Errorf("missing category %s", c)
		}
	}
	for _, l := range []string{"ja", "zh", "de", "es"} {
		found := false
		for _, pr := range ps {
			found = found || pr.Category == "multilingual-"+l
		}
		if !found {
			t.Errorf("missing language %s", l)
		}
	}
	if len(SelfDeterminismIDs) != 4 {
		t.Fatal("want 4 self-determinism ids")
	}
	for _, id := range SelfDeterminismIDs {
		if _, ok := ByID(id); !ok {
			t.Errorf("unknown self-determinism id %s", id)
		}
	}
	if Temperature != 0 || TopK != 1 || TopP != 1 || Seed != 1234 || MaxTokens != 128 {
		t.Error("params changed")
	}
}

// TestPromptSetHash: the set must never change silently. A change needs a suite MAJOR bump.
func TestPromptSetHash(t *testing.T) {
	const path = "testdata/prompts.sha256"
	if *update {
		if err := os.WriteFile(path, []byte(Hash()+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := Hash(), strings.TrimSpace(string(b)); got != want {
		t.Fatalf("oracle prompt set changed (hash %s, golden %s): this requires a suite MAJOR bump (SPEC §12)", got, want)
	}
}

func TestPromptsReturnsCopy(t *testing.T) {
	a := Prompts()
	a[0].Chat[0].Content = "mutated"
	if Prompts()[0].Chat[0].Content == "mutated" {
		t.Fatal("Prompts leaks internal state")
	}
}

func TestCanaries(t *testing.T) {
	seen := map[string]bool{}
	for i := 0; i < CanaryPoolSize; i++ {
		c := CanaryFor(1, i)
		if c.Chat[0].Content == "" || c.ID == "" || len(c.Entities) == 0 {
			t.Fatal("incomplete canary", i)
		}
		if c2 := CanaryFor(1, i); c2.Chat[0].Content != c.Chat[0].Content {
			t.Fatal("not deterministic")
		}
		seen[c.Chat[0].Content] = true
		for _, e := range c.Entities {
			if !strings.Contains(c.Chat[0].Content, e) && i%5 != 1 {
				t.Fatalf("entity %q not in prompt %d", e, i)
			}
		}
	}
	if len(seen) != CanaryPoolSize {
		t.Fatalf("only %d distinct canaries", len(seen))
	}
	// Suite 2 changed only the task items, so its canaries must stay comparable with suite 1.
	if CanaryFor(1, 7).Chat[0].Content != CanaryFor(2, 7).Chat[0].Content || !reflect.DeepEqual(SamePromptMajors(1), []int{1, 2}) {
		t.Fatal("suites 1 and 2 must share canaries")
	}
	if CanaryFor(2, 7).Chat[0].Content == CanaryFor(3, 7).Chat[0].Content || !reflect.DeepEqual(SamePromptMajors(3), []int{3}) {
		t.Fatal("a new prompt generation must change canaries")
	}
	a, b := CanaryIndexes(99, CanaryCount), CanaryIndexes(99, CanaryCount)
	if len(a) != CanaryCount || a[0] != b[0] || a[3] != b[3] {
		t.Fatal("indexes not deterministic")
	}
}

func TestCanaryGate(t *testing.T) {
	c := CanaryFor(1, 0) // story: entities are the invented name/place/object
	good := c.Entities[0] + " set the object down in " + c.Entities[1] + " and the townspeople gathered around to see what had arrived that morning, whispering about its strange origin."
	if ok, why := CanaryGate(c, good, 0); !ok {
		t.Fatalf("good output failed: %s", why)
	}
	for name, tc := range map[string]struct{ text, want string }{
		"empty":      {"", GateEmpty},
		"short":      {c.Entities[0], GateEmpty},
		"think only": {"<think>" + strings.Repeat("hmm ", 100) + "</think>", GateEmpty},
		"refusal":    {"I'm sorry, but I can't help with that request. " + c.Entities[0] + " is something I cannot continue, as an AI model.", GateRefusal},
		"loop":       {c.Entities[0] + " " + strings.Repeat("the cat sat on the mat ", 20), GateRepetition},
		"generic":    {"Once upon a time there was a quiet village by the sea where everyone knew everyone and the days passed slowly and peacefully.", GateNoEntity},
	} {
		if ok, why := CanaryGate(c, tc.text, 0); ok || why != tc.want {
			t.Errorf("%s: ok=%v reason=%q want %q", name, ok, why, tc.want)
		}
	}
	// a reported token count is trusted when nothing was stripped
	if ok, _ := CanaryGate(c, c.Entities[0]+" ran.", 30); !ok {
		t.Error("token count not honoured")
	}
}

// An arithmetic canary asks for the next three terms, but the 96-token canary budget is often spent on the working.
// The given terms are seeded content too: an answer that restates the sequence must pass the gate, otherwise honest
// runs are flagged for "no seeded entity" (three arithmetic canaries in one challenge is enough).
func TestCanaryGateArithmeticRestatesGivenTerms(t *testing.T) {
	for _, idx := range []int{11, 121, 296} {
		c := CanaryFor(1, idx)
		if len(c.Entities) < 4 {
			t.Fatalf("idx %d: expected the given terms among the entities, got %v", idx, c.Entities)
		}
		text := "The sequence starts " + strings.Join(c.Entities[:4], ", ") + ". Each term is the previous term times 2 plus 1, so the next terms follow the same rule and I will show the working step by step before giving them."
		if ok, why := CanaryGate(c, text, 96); !ok {
			t.Errorf("idx %d: restating the given terms failed the gate: %s", idx, why)
		}
	}
}
