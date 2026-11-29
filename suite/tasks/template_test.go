package tasks

import (
	"strings"
	"testing"
)

func TestTemplatePairsDeterministicAndShaped(t *testing.T) {
	a := TemplatePairs(1, 42, 3)
	b := TemplatePairs(1, 42, 3)
	if len(a) != 9 {
		t.Fatalf("want 9 pairs, got %d", len(a))
	}
	codes := map[string]bool{}
	for i, p := range a {
		if p.Structure != b[i].Structure || p.Code != b[i].Code || p.Plain[0].Content != b[i].Plain[0].Content {
			t.Fatalf("pair %d not deterministic", i)
		}
		if codes[p.Code] {
			t.Errorf("duplicate code %s", p.Code)
		}
		codes[p.Code] = true
		if len(p.Plain) != 1 || p.Plain[0].Role != "user" || !strings.Contains(p.Plain[0].Content, p.Code) {
			t.Errorf("%s/%d: plain twin must be one user message holding the code: %+v", p.Structure, p.Index, p.Plain)
		}
		in := 0
		for _, m := range p.Structured {
			if strings.Contains(m.Content, p.Code) {
				in++
			}
		}
		if in != 1 {
			t.Errorf("%s/%d: code must appear in exactly one structured message, got %d", p.Structure, p.Index, in)
		}
	}
	if c := TemplatePairs(1, 43, 3); c[0].Code == a[0].Code {
		t.Error("different run seed must change the code")
	}
	// Roles per structure.
	roles := func(p TemplatePair) string {
		var r []string
		for _, m := range p.Structured {
			r = append(r, m.Role)
		}
		return strings.Join(r, ",")
	}
	want := map[string]string{StructSystem: "system,user", StructAssistantTurn: "user,assistant,user", StructToolCall: "user,assistant,tool"}
	for _, p := range a {
		if roles(p) != want[p.Structure] {
			t.Errorf("%s roles %s", p.Structure, roles(p))
		}
	}
	tc := TemplatePairAt(1, 42, StructToolCall, 0)
	if tc.Tool == "" || tc.Structured[1].ToolName != tc.Tool || tc.Structured[1].ToolCallID != tc.Structured[2].ToolCallID {
		t.Errorf("tool pair malformed: %+v", tc)
	}
	if z := TemplatePairAt(1, 1, "nope", 0); z.Code != "" {
		t.Error("unknown structure must be zero")
	}
}

func TestTemplateCodePinned(t *testing.T) {
	// Frozen: changing the generator changes template-check content (suite MAJOR rules apply once released).
	p := TemplatePairAt(1, 7, StructSystem, 0)
	if len(p.Code) != 11 || p.Code[3] != '-' || p.Code[7] != '-' {
		t.Fatalf("code shape %q", p.Code)
	}
	if again := TemplatePairAt(1, 7, StructSystem, 0); again.Code != p.Code {
		t.Fatal("unstable")
	}
}

func TestGradeTemplate(t *testing.T) {
	const c = "K7Q-4MD-RT9"
	for _, tc := range []struct {
		out  string
		want bool
	}{
		{c, true}, {" " + c + "\n", true}, {"The code is `" + c + "`.", true}, {"**" + c + "**", true},
		{"K7Q-4MD-RT8", false}, {"K7Q-4MD-RT9X", false}, {"X" + c, false}, {c + "-1", false},
		{c + " and again " + c, false}, {"", false}, {"k7q-4md-rt9", false},
	} {
		if got := GradeTemplate(c, tc.out); got != tc.want {
			t.Errorf("GradeTemplate(%q) = %v, want %v", tc.out, got, tc.want)
		}
	}
	if GradeTemplate("", "anything") {
		t.Error("empty code never passes")
	}
}

func TestGradeTwoSided(t *testing.T) {
	it, _ := ItemAt(1, "arith_word", 0)
	good := "Final answer: " + it.Answer
	for _, tc := range []struct {
		name    string
		out     string
		item    []string
		extra   []string
		correct bool
		hits    []string
	}{
		{"match, nothing forbidden", good, nil, []string{"<|im_end|>"}, true, nil},
		{"match but control token leaked", good + "<|im_end|>", nil, []string{"<|im_end|>", "</s>"}, false, []string{"<|im_end|>"}},
		{"item forbidden hit", good + " banana", []string{"banana"}, nil, false, []string{"banana"}},
		{"dedupe across lists", good + "</s>", []string{"</s>"}, []string{"</s>"}, false, []string{"</s>"}},
		{"wrong and clean", "Final answer: nope", nil, []string{"</s>"}, false, nil},
	} {
		x := it
		x.Forbidden = tc.item
		ok, hits := GradeTwoSided(x, tc.out, tc.extra)
		if ok != tc.correct || strings.Join(hits, ",") != strings.Join(tc.hits, ",") {
			t.Errorf("%s: got %v %v, want %v %v", tc.name, ok, hits, tc.correct, tc.hits)
		}
	}
}
