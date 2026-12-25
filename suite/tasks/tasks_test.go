package tasks

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"os"
	"reflect"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "rewrite testdata/golden.json")

func fuzzN() int {
	if testing.Short() {
		return 100
	}
	return 1000
}

// reference returns a model-like reply that should grade as correct.
func reference(it Item) string {
	switch it.Family {
	case "constraints":
		return ConstraintsReference(it)
	case "minutes":
		return MinutesReference(it)
	case "json_fill":
		return "Here is the object:\n```json\n" + it.Answer + "\n```\nFinal answer: " + it.Answer
	}
	return "Let me think... step by step.\n**Final answer:** " + it.Answer + "."
}

// wrong returns a plausible wrong reply.
func wrong(it Item) string {
	switch it.Family {
	case "constraints":
		return "Some text, with commas, Capitals and nothing else."
	case "json_fill":
		return "Final answer: " + strings.Replace(it.Answer, "\"", "'", 1)
	}
	return "Final answer: definitely-not-" + it.Answer + "x"
}

func TestFamiliesRegistered(t *testing.T) {
	if len(Names(1)) != 8 {
		t.Fatal("want 8 families")
	}
	for _, n := range Names(1) {
		if _, ok := Get(n); !ok {
			t.Errorf("family %s not registered", n)
		}
	}
}

func TestDeterminismAndGrading(t *testing.T) {
	for _, name := range Names(1) {
		t.Run(name, func(t *testing.T) {
			f, _ := Get(name)
			for seed := uint64(0); seed < 40; seed++ {
				for d := 1; d <= 4; d++ {
					a, b := f.Generate(seed, d), f.Generate(seed, d)
					if !reflect.DeepEqual(a, b) {
						t.Fatalf("non-deterministic seed=%d d=%d", seed, d)
					}
					if a.MaxTokens < 64 || a.MaxTokens > 384 || a.Prompt == "" || a.Answer == "" {
						t.Fatalf("bad item %+v", a)
					}
					a.Family = name
					if !f.Grade(a, reference(a)) {
						t.Fatalf("reference rejected seed=%d d=%d\nanswer=%q\nreply=%q\nprompt=%s", seed, d, a.Answer, reference(a), a.Prompt)
					}
					if f.Grade(a, wrong(a)) {
						t.Fatalf("wrong accepted seed=%d d=%d answer=%q", seed, d, a.Answer)
					}
					if f.Grade(a, "") {
						t.Fatalf("empty accepted")
					}
				}
			}
		})
	}
}

func TestFuzzNoPanic(t *testing.T) {
	n := fuzzN()
	for _, name := range Names(1) {
		f, _ := Get(name)
		for i := 0; i < n; i++ {
			it := f.Generate(SeedFor(1, name, i), DifficultyFor(i))
			it.Family = name
			if !f.Grade(it, reference(it)) {
				t.Fatalf("%s index %d: reference rejected", name, i)
			}
			// junk outputs must not panic
			for _, junk := range []string{"", "Final answer", "Final answer:", "{", "}{[", "\x00\xff", "final answer:\n\n"} {
				f.Grade(it, junk)
			}
		}
	}
}

func TestItemsAndSeeds(t *testing.T) {
	if SeedFor(1, "trace", 0) == SeedFor(2, "trace", 0) || SeedFor(1, "trace", 0) == SeedFor(1, "trace", 1) {
		t.Fatal("seeds collide")
	}
	its := Items(1, "calendar", 9)
	if len(its) != 9 || its[5].Index != 5 || its[5].Difficulty != 2 || its[5].Family != "calendar" {
		t.Fatalf("bad items %+v", its[5])
	}
	if Items(1, "nope", 3) != nil {
		t.Fatal("unknown family")
	}
}

type goldenEntry struct {
	Family     string `json:"family"`
	Index      int    `json:"index"`
	Difficulty int    `json:"difficulty"`
	PromptSHA  string `json:"prompt_sha256"`
	PromptHead string `json:"prompt_head"`
	Answer     string `json:"answer"`
	MaxTokens  int    `json:"max_tokens"`
}

// TestGolden pins 3 items per family. If this fails after an intentional generator change,
// that change requires a suite MAJOR bump (SPEC §12); regenerate with `go test -run Golden -update`.
func TestGolden(t *testing.T) {
	var got []goldenEntry
	for _, name := range Names(1) {
		for _, it := range Items(1, name, 3) {
			h := sha256.Sum256([]byte(it.Prompt))
			head := it.Prompt
			if len(head) > 160 {
				head = head[:160]
			}
			got = append(got, goldenEntry{name, it.Index, it.Difficulty, hex.EncodeToString(h[:]), head, it.Answer, it.MaxTokens})
		}
	}
	const path = "testdata/golden.json"
	if *update {
		b, _ := json.MarshalIndent(got, "", " ")
		if err := os.WriteFile(path, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var want []goldenEntry
	if err := json.Unmarshal(b, &want); err != nil {
		t.Fatal(err)
	}
	if len(want) != len(got) {
		t.Fatalf("golden length %d != %d", len(want), len(got))
	}
	for i := range want {
		if want[i] != got[i] {
			t.Errorf("golden mismatch %s/%d:\nwant %+v\ngot  %+v", got[i].Family, got[i].Index, want[i], got[i])
		}
	}
}

func TestExtractAndNormalize(t *testing.T) {
	cases := []struct{ out, want string }{
		{"blah\nFinal answer: 42", "42"},
		{"Final answer: 1\nmore\nFinal answer: **1,234.**", "1,234"},
		{"**Final answer**: `abc`.", "abc"},
		{"FINAL ANSWER:\n  $5", "$5"},
		{"Final answer: \"Hello World\"", "Hello World"},
	}
	for _, c := range cases {
		got, ok := ExtractFinal(c.out)
		if !ok || got != c.want {
			t.Errorf("ExtractFinal(%q)=%q,%v want %q", c.out, got, ok, c.want)
		}
	}
	if _, ok := ExtractFinal("no marker"); ok {
		t.Error("unexpected match")
	}
	for _, s := range []string{"1,234", "1234.0", "$1234", "1234.", " 1234 ", "+1234", "01234", "**1,234.00**"} {
		if Normalize(s) != "1234" {
			t.Errorf("Normalize(%q)=%q", s, Normalize(s))
		}
	}
	if Normalize("-0.50") != "-0.5" || Normalize("-0") != "0" || Normalize("1,2,3") != "1,2,3" || Normalize("Abc  DEF") != "abc def" {
		t.Error("normalize edge cases")
	}
}

func TestWilsonAndMacro(t *testing.T) {
	lo, hi := Wilson(8, 10)
	if lo < 0.49 || lo > 0.50 || hi < 0.94 || hi > 0.95 {
		t.Errorf("wilson(8,10)=%v,%v", lo, hi)
	}
	if lo, hi := Wilson(0, 0); lo != 0 || hi != 1 {
		t.Error("wilson empty")
	}
	if lo, hi := Wilson(10, 10); hi < 0.9999 || lo < 0.7 {
		t.Errorf("wilson all %v %v", lo, hi)
	}
	m, _, _ := MacroAverage([]Result{{"a", 1, 2}, {"b", 3, 4}, {"c", 0, 0}})
	if m != 0.625 {
		t.Errorf("macro=%v", m)
	}
}

func TestRNGFrozen(t *testing.T) {
	r := NewRNG(1)
	if r.Next() != 0x910a2dec89025cc1 {
		t.Fatal("splitmix64 changed")
	}
}

// ---- trace ----

func num(n int64) *expr               { return &expr{k: 'n', n: n} }
func vr(s string) *expr               { return &expr{k: 'v', name: s} }
func bin(op string, l, r *expr) *expr { return &expr{k: 'b', op: op, l: l, r: r} }

func TestTraceInterpreter(t *testing.T) {
	e := &env{vars: map[string]int64{}, lists: map[string][]int64{"xs": {1, 2, 3}}}
	p := []stmt{
		{k: "assign", name: "a", e: num(0)},
		{k: "for", name: "i", n: 4, body: []stmt{
			{k: "aug", name: "a", op: "+", e: bin("*", vr("i"), num(2))},
			{k: "if", c: &cond{l: bin("%", vr("i"), num(2)), op: "==", r: num(0)},
				body: []stmt{{k: "append", name: "xs", e: vr("a")}},
				els:  []stmt{{k: "setidx", name: "xs", idx: vr("i"), e: num(9)}}},
		}},
		{k: "print", e: vr("a")},
		{k: "printlist", name: "xs"},
		{k: "print", e: bin("//", num(-7), num(2))},
		{k: "print", e: bin("%", num(-7), num(3))},
		{k: "print", e: &expr{k: 'i', name: "xs", l: num(-1)}},
		{k: "print", e: &expr{k: 'l', name: "xs"}},
	}
	if err := e.run(p); err != nil {
		t.Fatal(err)
	}
	// i=0: a=0, even -> append 0 -> [1 2 3 0]; i=1: a=2, odd -> xs[1]=9; i=2: a=6 append 6; i=3: a=12 xs[3]=9
	want := []string{"12", "[1, 9, 3, 9, 6]", "-4", "2", "6", "5"}
	if strings.Join(e.out, "|") != strings.Join(want, "|") {
		t.Fatalf("got %v want %v", e.out, want)
	}
	// limits
	if _, err := runProgram([]stmt{{k: "for", name: "i", n: 100000, body: []stmt{{k: "assign", name: "a", e: num(1)}}}}); err != errSteps {
		t.Errorf("want step limit, got %v", err)
	}
	if _, err := runProgram([]stmt{{k: "assign", name: "a", e: bin("//", num(1), num(0))}}); err == nil {
		t.Error("want div error")
	}
}

func TestTraceRenderMatches(t *testing.T) {
	it := Items(1, "trace", 8)[7]
	if !strings.Contains(it.Prompt, "```python") || !strings.Contains(it.Prompt, "print(") || !strings.Contains(it.Prompt, "for ") {
		t.Errorf("prompt missing code:\n%s", it.Prompt)
	}
}

func TestTraceGradeVersionedWhitespace(t *testing.T) {
	it := Item{Family: "trace", Answer: "5 | [1, 2, 3]"}
	out := "Final answer:  5 | [1,2, 3]"
	if GradeAt(1, 8, it, out) {
		t.Fatal("suite 1.8 trace grading must stay whitespace-strict")
	}
	if !GradeAt(1, 9, it, out) {
		t.Fatal("suite 1.9 trace grading must ignore whitespace")
	}
	if !GradeAt(2, 0, it, out) {
		t.Fatal("a later suite major must keep the 1.9+ behaviour")
	}
	// The unversioned grader keeps the original (1.8) behaviour for callers with no version.
	if (traceFamily{}).Grade(it, out) {
		t.Fatal("unversioned trace Grade must be strict")
	}
	if GradeAt(1, 9, Item{Family: "trace", Answer: "5 | [1, 23]"}, "Final answer: 5 | [12, 3]") {
		t.Fatal("different numbers accepted")
	}
	if ok, _ := GradeTwoSidedAt(1, 9, it, out, nil); !ok {
		t.Fatal("GradeTwoSidedAt did not apply the 1.9 grader")
	}
	if ok, _ := GradeTwoSidedAt(1, 8, it, out, nil); ok {
		t.Fatal("GradeTwoSidedAt did not preserve the 1.8 grader")
	}
}

// ---- logic_grid ----

func TestLogicGridUnique(t *testing.T) {
	n := fuzzN()
	if n > 300 {
		n = 300
	}
	for i := 0; i < n; i++ {
		d := DifficultyFor(i)
		_, size, clues := genLogic(SeedFor(1, "logic_grid", i), d)
		if c := countSolutions(size, clues, 3); c != 1 {
			t.Fatalf("seed idx %d: %d solutions", i, c)
		}
		for j := range clues { // minimality
			trial := append(append([]clue(nil), clues[:j]...), clues[j+1:]...)
			if countSolutions(size, trial, 2) == 1 {
				t.Fatalf("idx %d: clue %d redundant", i, j)
			}
		}
		if len(clues) < 2 {
			t.Fatalf("idx %d: too few clues", i)
		}
	}
}

// ---- constraints ----

func TestConstraintCheckers(t *testing.T) {
	cases := []struct {
		r    rule
		text string
		ok   bool
	}{
		{rule{"min_words", "5"}, "one two three four five", true},
		{rule{"min_words", "5"}, "one two", false},
		{rule{"max_words", "3"}, "one two three four", false},
		{rule{"lowercase", ""}, "abc def", true},
		{rule{"lowercase", ""}, "abC", false},
		{rule{"uppercase", ""}, "ABC D", true},
		{rule{"bullets", "2"}, "intro\n- a\n- b", true},
		{rule{"bullets", "2"}, "- a\n- b\n- c", false},
		{rule{"paragraphs", "2"}, "a b\n\nc d", true},
		{rule{"paragraphs", "2"}, "a b\nc d", false},
		{rule{"forbidden", "very"}, "a very good day", false},
		{rule{"forbidden", "very"}, "a every day", true},
		{rule{"keyword", "lantern"}, "The Lantern glows", true},
		{rule{"end_with", "the end"}, "blah The End.", true},
		{rule{"end_with", "the end"}, "the end of it", false},
		{rule{"no_commas", ""}, "a, b", false},
		{rule{"title", ""}, "<<hello>>\nbody", true},
		{rule{"title", ""}, "<<>>\nbody", false},
		{rule{"start_with", "today"}, "Today is fine", true},
		{rule{"start_with", "today"}, "It is today", false},
		{rule{"word_freq", "echo:2"}, "echo echo", true},
		{rule{"word_freq", "echo:2"}, "echo", false},
	}
	for _, c := range cases {
		if c.r.check(c.text) != c.ok {
			t.Errorf("%v on %q: want %v", c.r, c.text, c.ok)
		}
	}
	kinds := map[string]bool{}
	for i := 0; i < 300; i++ {
		for _, r := range decodeRules(Items(1, "constraints", 300)[i].Answer) {
			kinds[r.kind] = true
		}
	}
	if len(kinds) < 10 {
		t.Errorf("only %d rule kinds used", len(kinds))
	}
}

// ---- kv_retrieve ----

func TestKVLengthAndOrder(t *testing.T) {
	for d := 1; d <= 4; d++ {
		it := Items(1, "kv_retrieve", 4)[d-1]
		toks := len(it.Prompt) / 4
		want := KVTargetTokens(d)
		if toks < want*9/10 || toks > want*12/10 {
			t.Errorf("d=%d approx tokens %d want ~%d", d, toks, want)
		}
	}
	it := Items(1, "kv_retrieve", 1)[0]
	vs := strings.Split(it.Answer, ", ")
	if len(vs) != 3 {
		t.Fatal("want 3 values")
	}
	if kv := (kvRetrieve{}); kv.Grade(it, "Final answer: "+vs[1]+", "+vs[0]+", "+vs[2]) || kv.Grade(it, "Final answer: "+vs[0]+", "+vs[1]) {
		t.Error("order/length not enforced")
	}
}

func TestStrictCommonWrong(t *testing.T) {
	it := Items(1, "arith_word", 1)[0]
	if Grade(it, "Final answer: "+it.Answer) != true || Grade(it, "The answer is "+it.Answer) {
		t.Error("final answer marker required")
	}
}

func TestSeededItemsDeterministic(t *testing.T) {
	a := SeededItems(1, 424242, SeededCount)
	b := SeededItems(1, 424242, SeededCount)
	c := SeededItems(1, 424243, SeededCount)
	if len(a) != SeededCount || !reflect.DeepEqual(a, b) {
		t.Fatalf("same seed must give same items")
	}
	if reflect.DeepEqual(a, c) {
		t.Fatalf("different seeds gave identical items")
	}
	for _, it := range a {
		if it.Index < SeededBase || it.Index >= SeededBase+SeededSpan {
			t.Fatalf("index %d outside seeded range", it.Index)
		}
		fixed := Items(1, it.Family, 3)
		if it2, ok := ItemAt(1, it.Family, 2); !ok || !reflect.DeepEqual(it2, fixed[2]) {
			t.Fatalf("ItemAt disagrees with Items")
		}
	}
}
