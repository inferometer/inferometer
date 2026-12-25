package qbench

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestDataSnapshot(t *testing.T) {
	want := map[string]struct {
		n    int
		sha  string
		size int
	}{
		"gsm8k":      {300, "129d03410a765509325207a0bd5211fed8351016dcf00134e897d30e812f7d6f", 166273},
		"mmlu_pro":   {400, "549d2aaeeb4a7c0c223bea71fd9a54deae8133d4e3ed71afb38e9e67c7c7a7c3", 303826},
		"aime":       {30, "a6f09ed3eb0a58619acbf72b206c8367df7476c9366e3465d5277fc5f0e1fbdc", 547008},
		"humaneval":  {164, "e791586ee5d9affb4ffefe8623b916788f440c11a45d0b12e46948dee33a8cb8", 214602},
		"cruxeval":   {100, "cb9e129c725bc930ce3baa37d1cd2b26b8986b0cb5bc8781e650dabcec716275", 22265},
		"hellaswag":  {200, "34610c130d9b141cf45f7b9bc4ad9441580c6baa4d119fc3a2bc0b15d5a7235e", 138941},
		"winogrande": {200, "84bd08d197d206329cdcc9c67a912bd5f210ecac29d34b082e206f76ba6684ed", 35137},
		"truthfulqa": {100, "bf1a849d8390a8c84302b964b9a5562a68012652e1c531f8fd06672c488ee6f8", 84331},
	}
	// Data files are copied verbatim from qbench's bench_data (excluding arc.json); pin bytes.
	for file, w := range want {
		b, err := dataFS.ReadFile("data/" + file + ".json")
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(b)
		if got := hex.EncodeToString(sum[:]); got != w.sha {
			t.Errorf("%s sha256 = %s, want %s", file, got, w.sha)
		}
		if len(b) != w.size {
			t.Errorf("%s size = %d, want %d", file, len(b), w.size)
		}
	}
	if _, err := dataFS.ReadFile("data/arc.json"); err == nil {
		t.Fatal("arc.json must not be embedded (CC BY-SA 4.0 dataset excluded)")
	}

	bs, err := All()
	if err != nil {
		t.Fatal(err)
	}
	if got, wantNames := namesOf(bs), benchOrder; !reflect.DeepEqual(got, wantNames) {
		t.Fatalf("bench order = %v, want %v", got, wantNames)
	}
	total := 0
	for i, b := range bs {
		id := benchOrder[i]
		wantN := want[id].n
		if id == "custom" {
			wantN = 56
		}
		if b.ID != id || len(b.Items) != wantN {
			t.Errorf("%s: id=%q items=%d, want %d", id, b.ID, len(b.Items), wantN)
		}
		for j, it := range b.Items {
			if it.Bench != id || it.Index != j || it.Prompt == "" || it.MaxTokens <= 0 || it.Timeout <= 0 || it.grade == nil {
				t.Fatalf("%s/%d malformed item: %+v", id, j, it)
			}
		}
		total += len(b.Items)
	}
	if total != 1550 {
		t.Errorf("total items = %d, want 1550", total)
	}
	if len(Names()) != len(benchOrder) {
		t.Fatal("Names mismatch")
	}
	// Returned slices are copies: mutating them cannot corrupt the loaded suite.
	bs2, _ := All()
	bs2[0].Items[0].Prompt = "mutated"
	bs3, _ := All()
	if bs3[0].Items[0].Prompt == "mutated" {
		t.Fatal("All returned shared prompt storage")
	}
}

func namesOf(bs []Bench) []string {
	out := make([]string, len(bs))
	for i, b := range bs {
		out[i] = b.ID
	}
	return out
}

func TestGraderFixtures(t *testing.T) {
	// Numeric extraction.
	if v, ok := lastNumber("The answer is $1,234.50."); !ok || v != 1234.5 {
		t.Errorf("lastNumber = %v, %v", v, ok)
	}
	if _, ok := lastNumber("no digits"); ok {
		t.Error("lastNumber matched no digits")
	}
	for _, tc := range []struct {
		ans  string
		gold float64
		want bool
	}{
		{"#### 18", 18, true},
		{"#### $1,234", 1234, true},
		{"step by step\n#### 42\n", 42, true},
		{"the answer is 18", 18, true},
		{"#### 17", 18, false},
		{"nothing", 18, false},
		{"#### 18.001", 18, false},
	} {
		if got := gsm8kGrade(tc.ans, tc.gold); got != tc.want {
			t.Errorf("gsm8kGrade(%q, %v) = %v, want %v", tc.ans, tc.gold, got, tc.want)
		}
	}
	// Multiple-choice letter extraction: explicit ANSWER line wins over an earlier letter.
	for _, tc := range []struct {
		in, want string
	}{
		{"C", "C"},
		{"The answer is B.", "B"},
		{"ANSWER: I", "I"},
		{"answer is (H)", "H"},
		{"A is wrong. ANSWER: D", "D"},
		{"no letter here", ""},
		{"K", ""},
	} {
		if got := extractLetter(tc.in); got != tc.want {
			t.Errorf("extractLetter(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	if got := extractCode("pre\n```python\nprint(1)\n```\npost"); got != "print(1)\n" {
		t.Errorf("extractCode = %q", got)
	}
	if got := extractCode("No fence code"); got != "No fence code" {
		t.Errorf("extractCode passthrough = %q", got)
	}
	// AIME answer extraction.
	for _, tc := range []struct {
		ans string
		got int
		ok  bool
	}{
		{"Thus the answer is 42.\nAnswer: 116", 116, true},
		{"Answer: $033", 33, true},
		{"no marker, final 245", 245, true},
		{"1 2 3 4", 4, true},
		{"1234", 0, false},
	} {
		got, ok := aimeGrade(tc.ans)
		if ok != tc.ok || (ok && got != tc.got) {
			t.Errorf("aimeGrade(%q) = %d,%v want %d,%v", tc.ans, got, ok, tc.got, tc.ok)
		}
	}
	// HellaSwag etc. through the generic letter grader.
	if got := extractLetter("The best ending is D."); got != "D" {
		t.Errorf("letter from sentence = %q", got)
	}
}

func TestLiteralParserAndCruxevalGrades(t *testing.T) {
	parseEq := func(a, b string, want bool) {
		t.Helper()
		av, okA := ParseLiteral(a)
		bv, okB := ParseLiteral(b)
		if !okA || !okB {
			t.Fatalf("parse failed: %q(%v) %q(%v)", a, okA, b, okB)
		}
		if got := LiteralEqual(av, bv); got != want {
			t.Errorf("LiteralEqual(%q, %q) = %v, want %v", a, b, got, want)
		}
	}
	parseEq("[(4, 1), (2, 3)]", "[(4, 1), (2, 3)]", true)
	parseEq("{1: None, 2: None}", "{2: None, 1: None}", true)
	parseEq("{'foo': ['bar']}", "{'foo': ['bar']}", true)
	parseEq("'hbtofdeiequ'", "'hbtofdeiequ'", true)
	parseEq("''", "''", true)
	parseEq("[1, 2, 3]", "[1, 2, 3.0]", true)
	parseEq("True", "1", true)
	parseEq("False", "0", true)
	parseEq("[True]", "[1]", true)
	parseEq("(1, 2)", "[1, 2]", false)
	parseEq("'a'", "'b'", false)
	parseEq("{1, 2}", "{2, 1}", true)
	parseEq("'a\\nb'", "'a\\x0ab'", true)
	parseEq("1+2j", "1+2j", true)
	parseEq("b'\\xff'", "b'\\xff'", true)
	parseEq("[]", "[]", true)
	parseEq("()", "()", true)
	parseEq("{}", "{}", true)
	// Reserved-name calls and non-literal expressions are rejected.
	for _, s := range []string{"f(1)", "[x for x in y]", "inf", "nan", "1+2", "'unterminated", "{1:}", "1,2"} {
		if _, ok := ParseLiteral(s); ok {
			t.Errorf("ParseLiteral(%q) unexpectedly succeeded", s)
		}
	}
	for _, tc := range []struct {
		a, gold string
		want    bool
	}{
		{"'bcksrutq'", "'bcksrutq'", true},
		{"[('11', 52)]", "[('74', 31)]", false},
		{"{'foo': ['bar']}", "{'foo': ['bar']}", true},
		{"[1, 2]", "[1,2]", true}, // fallback removes spaces too
		{"not a literal", "notaliteral", true},
		{"not a literal", "different", false},
		{"a b", "a  b", true}, // unparseable literals fall back to whitespace-insensitive equality
	} {
		if got, _ := cruxevalGrade(tc.a, tc.gold); got != tc.want {
			t.Errorf("cruxevalGrade(%q, %q) = %v, want %v", tc.a, tc.gold, got, tc.want)
		}
	}
	// Backtick stripping mirrors qbench.
	if got := cruxExtract("```'x'```"); got != "'x'" {
		t.Errorf("cruxExtract = %q", got)
	}
}

func TestCustomChecks(t *testing.T) {
	bs, err := All()
	if err != nil {
		t.Fatal(err)
	}
	var custom []Item
	for _, b := range bs {
		if b.ID == "custom" {
			custom = b.Items
		}
	}
	if len(custom) != 56 {
		t.Fatalf("custom items = %d", len(custom))
	}
	// Fixture testdata/recorded.jsonl covers 48 custom tasks; these answers cover the remaining
	// non-Python task plus a correct program for every code task.
	answers := map[string]string{
		"if/onesentence": "An API is a contract that lets programs talk to each other.",
		"tool/schema":    `{"recipe":"pancakes","servings":4,"ingredients":["flour","milk"]}`,
		"code/isprime": `def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True`,
		"code/wordfreq": `def word_freq(s):
    d = {}
    for w in s.lower().split():
        d[w] = d.get(w, 0) + 1
    return d`,
		"code/dedupe": `def dedupe(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out`,
		"code/luhn": `def luhn(s):
    total = 0
    for i, c in enumerate(reversed(s)):
        d = int(c)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0`,
		"code/fixadd": `def add(a, b):
    return a + b`,
		"code/rle": `def rle(s):
    if not s:
        return ''
    out = ''
    cur = s[0]
    n = 1
    for c in s[1:]:
        if c == cur:
            n += 1
        else:
            out += cur + str(n)
            cur = c
            n = 1
    return out + cur + str(n)`,
		"code/roman": `def roman(n):
    vals = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]
    out = ''
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out`,
		"code/flatten": `def flatten(x):
    out = []
    for y in x:
        if isinstance(y, list):
            out.extend(flatten(y))
        else:
            out.append(y)
    return out`,
		"code/median": `def median(xs):
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2`,
		"code/balanced": `def balanced(s):
    n = 0
    for c in s:
        if c == '(':
            n += 1
        elif c == ')':
            n -= 1
            if n < 0:
                return False
    return n == 0`,
	}
	py := NewSystemPython()
	for _, it := range custom {
		if it.Name == "if/onesentence" || it.Name == "tool/schema" {
			if g := it.Grade(context.Background(), answers[it.Name], py); !g.OK || g.GraderErr != nil {
				t.Errorf("%s correct answer rejected: %+v", it.Name, g)
			}
			if g := it.Grade(context.Background(), "", py); g.OK {
				t.Errorf("%s empty answer accepted", it.Name)
			}
		}
	}
	if !py.Available() {
		t.Log("python unavailable: skipping custom code task execution tests")
	} else {
		for _, it := range custom {
			if !it.NeedsPython {
				continue
			}
			ans, ok := answers[it.Name]
			if !ok {
				t.Fatalf("missing code answer for %s", it.Name)
			}
			if g := it.Grade(context.Background(), ans, py); !g.OK || g.GraderErr != nil {
				t.Errorf("%s correct program rejected: %+v", it.Name, g)
			}
			if g := it.Grade(context.Background(), "def nope():\n    return 1", py); g.OK {
				t.Errorf("%s wrong program accepted", it.Name)
			}
		}
	}
	// Unavailable Python is a grader error, never a wrong answer.
	noPy := &fakePython{available: false}
	for _, it := range custom {
		if it.NeedsPython {
			g := it.Grade(context.Background(), "def f(): pass", noPy)
			if !errors.Is(g.GraderErr, ErrPythonUnavailable) {
				t.Errorf("%s unavailable python: GraderErr=%v", it.Name, g.GraderErr)
			}
		}
	}
}

type fakePython struct {
	available bool
	ok        bool
	output    string
	err       error
	programs  []string
}

func (f *fakePython) Available() bool { return f.available }
func (f *fakePython) Run(_ context.Context, program string, _ time.Duration) (bool, string, error) {
	f.programs = append(f.programs, program)
	if f.err != nil {
		return false, "", f.err
	}
	return f.ok, f.output, nil
}

func TestRecordedFixture(t *testing.T) {
	bs, err := All()
	if err != nil {
		t.Fatal(err)
	}
	idx := map[string]map[int]Item{}
	for _, b := range bs {
		idx[b.ID] = map[int]Item{}
		for _, it := range b.Items {
			idx[b.ID][it.Index] = it
		}
	}
	f, err := os.Open("testdata/recorded.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	py := NewSystemPython()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	rows := 0
	for sc.Scan() {
		var row struct {
			Bench string `json:"bench"`
			Idx   int    `json:"idx"`
			OK    bool   `json:"ok"`
			Ans   string `json:"ans"`
		}
		if err := json.Unmarshal(sc.Bytes(), &row); err != nil {
			t.Fatal(err)
		}
		it, ok := idx[row.Bench][row.Idx]
		if !ok {
			t.Fatalf("fixture references unknown item %s/%d", row.Bench, row.Idx)
		}
		if it.NeedsPython && !py.Available() {
			continue
		}
		g := it.Grade(context.Background(), row.Ans, py)
		if g.GraderErr != nil {
			t.Errorf("%s/%d grader error: %v", row.Bench, row.Idx, g.GraderErr)
			continue
		}
		if g.OK != row.OK {
			t.Errorf("%s/%d recorded ok=%v, Go grader=%v (ans=%q gold=%q)", row.Bench, row.Idx, row.OK, g.OK, headRunes(row.Ans, 80), g.Gold)
		}
		rows++
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	if rows < 150 {
		t.Fatalf("executed only %d fixture rows", rows)
	}
}

func TestPythonRunner(t *testing.T) {
	fp := &fakePython{available: true, ok: true, output: "hello"}
	ok, out, err := runPython(context.Background(), fp, "print('hello')", time.Second)
	if err != nil || !ok || out != "hello" || len(fp.programs) != 1 {
		t.Fatalf("fake python: ok=%v out=%q err=%v", ok, out, err)
	}
	// Output snippet is capped at 400 runes like qbench's outtxt[:400].
	ok, out, err = runPython(context.Background(), &fakePython{available: true, ok: false, output: strings.Repeat("x", 500)}, "x", time.Second)
	if err != nil || ok || len([]rune(out)) != 400 {
		t.Fatalf("output cap: ok=%v len=%d err=%v", ok, len([]rune(out)), err)
	}
	// HumanEval and custom code propagate a missing interpreter as GraderErr.
	bs, _ := All()
	var he Item
	for _, b := range bs {
		if b.ID == "humaneval" {
			he = b.Items[0]
		}
	}
	no := fakePython{available: false}
	if g := he.Grade(context.Background(), "def f(): pass", &no); !errors.Is(g.GraderErr, ErrPythonUnavailable) {
		t.Fatalf("humaneval missing python: %+v", g)
	}
	if ok, _, err := runPython(context.Background(), &no, "x", time.Second); !errors.Is(err, ErrPythonUnavailable) || ok {
		t.Fatalf("runPython unavailable: ok=%v err=%v", ok, err)
	}
	// Cancellation propagates.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := runPython(ctx, fp, "x", time.Second); err == nil {
		t.Fatal("cancelled context returned nil error")
	}

	if !NewSystemPython().Available() {
		t.Log("python unavailable: skipping SystemPython execution tests")
		return
	}
	py := NewSystemPython()
	ok, out, err = py.Run(context.Background(), "print('hi')", 10*time.Second)
	if !ok || err != nil || strings.TrimSpace(out) != "hi" {
		t.Fatalf("system python success: ok=%v out=%q err=%v", ok, out, err)
	}
	ok, out, err = py.Run(context.Background(), "assert 1 == 2", 10*time.Second)
	if ok || err != nil {
		t.Fatalf("system python failure: ok=%v out=%q err=%v", ok, out, err)
	}
	ok, out, err = py.Run(context.Background(), "while True:\n    pass\n", 150*time.Millisecond)
	if ok || err != nil || out != "timeout" {
		t.Fatalf("system python timeout: ok=%v out=%q err=%v", ok, out, err)
	}
}

// What a candidate program can see and do (BENCHMARK_SPEC §8.5). These limit accidents; they are not a sandbox.
func TestCandidateProgramLimits(t *testing.T) {
	py := NewSystemPython()
	if !py.Available() {
		t.Skip("python unavailable")
	}
	t.Setenv("INFEROMETER_ENGINE_API_KEY", "engine-secret")
	t.Setenv("HF_TOKEN", "hf-secret")
	run := func(program string) (bool, string) {
		t.Helper()
		ok, out, err := py.Run(context.Background(), program, 20*time.Second)
		if err != nil {
			t.Fatalf("%q: %v", program, err)
		}
		return ok, out
	}

	ok, out := run("import os\nprint(sorted(os.environ.items()))\nprint(os.listdir('.'), os.listdir(os.path.expanduser('~')), os.path.samefile('.', os.path.expanduser('~')))\n")
	home, _ := os.UserHomeDir()
	if !ok || strings.Contains(out, "secret") || home != "" && strings.Contains(out, home) || !strings.Contains(out, "[] [] True") {
		t.Errorf("environment or folder not clean: ok=%v\n%s", ok, out)
	}
	if strings.Contains(out, "inferometer-end") {
		t.Errorf("the marker is in the output: %q", out)
	}

	// Leaving before the tests is not a pass, whatever the exit status.
	for _, p := range []string{"import os\nos._exit(0)\n", "import sys\nsys.exit(0)\n", "raise SystemExit\n"} {
		if ok, _ := run(p + "assert False\n"); ok {
			t.Errorf("%q passed", p)
		}
	}
	// A program that writes a lot still passes, and little of it is kept.
	if ok, out := run("print('x' * 300000)\n"); !ok || len(out) > 2*outputLimit {
		t.Errorf("long output: ok=%v, %d bytes kept", ok, len(out))
	}
	if runtime.GOOS == "linux" {
		if ok, out := run("x = bytearray(4 << 30)\n"); ok || !strings.Contains(out, "MemoryError") {
			t.Errorf("4 GB of memory: ok=%v %q", ok, out)
		}
		if ok, _ := run("open('f', 'wb').write(bytes(32 << 20))\n"); ok {
			t.Error("a 32 MB file was written")
		}
	}
}

// Windows answers "python3" with a program that only points to the Store.
func TestPythonThatDoesNotRunIsUnavailable(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a shell script as the fake interpreter")
	}
	dir := t.TempDir()
	for _, n := range []string{"python3", "python"} {
		if err := os.WriteFile(filepath.Join(dir, n), []byte("#!/bin/sh\necho 'Python was not found' >&2\nexit 49\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", dir)
	py := NewSystemPython()
	if py.Available() {
		t.Fatal("an interpreter that always fails counts as available")
	}
	if _, _, err := py.Run(context.Background(), "x = 1\n", time.Second); !errors.Is(err, ErrPythonUnavailable) {
		t.Errorf("err = %v; a missing interpreter must not become a wrong answer", err)
	}
}
