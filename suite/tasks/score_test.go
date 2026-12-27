package tasks

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"
)

func TestForbiddenForIgnoresUnsafeRunTokens(t *testing.T) {
	it := Item{Family: "strings", Answer: "abc"}
	reply := "Final answer: abc"
	for _, tok := range []string{"Final answer:", "x", "abc", "answer", "<" + strings.Repeat("a", 200) + ">"} {
		if ok, _ := GradeReply(1, 10, it, reply, []string{tok}); !ok {
			t.Errorf("run token %q broke a correct answer", tok)
		}
	}
	if ok, hits := GradeReply(1, 10, it, reply+"<custom_end>", []string{"<custom_end>"}); ok || len(hits) != 1 {
		t.Errorf("leak not found: %v %v", ok, hits)
	}
}

// ---- score ----

func grades(major, n int, right func(f string, i int) bool) RunGrades {
	r := RunGrades{SuiteMajor: major, Items: map[string]string{}}
	for _, f := range Names(major) {
		b := make([]byte, n)
		for i := range b {
			b[i] = ItemFail
			if right(f, i) {
				b[i] = ItemPass
			}
		}
		r.Items[f] = string(b)
	}
	return r
}

// with returns a copy of r with the first k items of one family replaced by c.
func (r RunGrades) with(fam string, k int, c string) RunGrades {
	out := RunGrades{SuiteMajor: r.SuiteMajor, Items: map[string]string{}}
	for f, g := range r.Items {
		out.Items[f] = g
	}
	out.Items[fam] = strings.Repeat(c, k) + out.Items[fam][k:]
	return out
}

func tally(r RunGrades) []Result {
	var rs []Result
	for _, f := range Names(r.SuiteMajor) {
		pass := strings.Count(r.Items[f], "1")
		rs = append(rs, Result{Family: f, Correct: pass, Total: pass + strings.Count(r.Items[f], "0")})
	}
	return rs
}

func TestCoverageGap(t *testing.T) {
	full := func(major, n int) []Result {
		var rs []Result
		for _, f := range Names(major) {
			rs = append(rs, Result{Family: f, Total: n})
		}
		return rs
	}
	set := func(ns ...int) []Result {
		rs := full(2, 50)
		for i, n := range ns {
			rs[i].Total = n
		}
		return rs
	}
	for _, c := range []struct {
		name  string
		major int
		rs    []Result
		ok    bool
	}{
		{"complete", 2, full(2, 50), true},
		{"twelve errors in one kind", 2, set(38), true},
		{"twelve errors here and there", 2, set(44, 49, 45), true},
		{"thirteen errors", 2, set(44, 48, 45), false},
		{"thirteen errors in one kind", 2, set(37), false},
		{"half of the answers", 2, full(2, 25), false},
		{"kind missing", 2, full(2, 50)[1:], false},
		{"the families of the other major", 2, full(1, 50), false},
		{"1.x floor", 1, full(1, 8), true},
		{"1.x with extras", 1, full(1, 42), true},
		{"1.x below the floor", 1, append(full(1, 8)[1:], Result{Family: "trace", Total: 7}), false},
		{"nothing", 2, nil, false},
	} {
		if got := CoverageGap(c.major, c.rs); (got == "") != c.ok {
			t.Errorf("%s: %q", c.name, got)
		}
	}
}

func TestQuickScore(t *testing.T) {
	rs := tally(grades(2, 50, func(_ string, i int) bool { return i%2 == 0 }))
	if s, ok := QuickScore(rs); !ok || s != 50 {
		t.Errorf("%v %v", s, ok)
	}
	rs[0] = Result{Family: rs[0].Family, Correct: 25, Total: 38} // 12 answers did not come: they are not wrong
	if s, ok := QuickScore(rs); !ok || s != 100*300.0/588 {
		t.Errorf("with errors: %v %v", s, ok)
	}
	rs[0].Total--
	if _, ok := QuickScore(rs); ok {
		t.Error("a score with more than 2% errors")
	}
}

func TestScoreInterval(t *testing.T) {
	m, lo, hi := MacroAverage(tally(grades(1, 40, func(_ string, i int) bool { return i%4 != 0 })))
	// 320 items at 75%: the standard error is 2.4 points, so the interval is about ±4.7. The old band was ±13.
	if m != 0.75 || hi-lo < 0.08 || hi-lo > 0.10 || lo >= m || hi <= m {
		t.Errorf("score %v [%v, %v]", m, lo, hi)
	}
	m, lo, hi = MacroAverage(tally(grades(1, 40, func(string, int) bool { return true })))
	if m != 1 || hi != 1 || lo > 0.995 || lo < 0.97 {
		t.Errorf("perfect score [%v, %v]", lo, hi)
	}
	if m, lo, hi := MacroAverage(nil); m != 0 || lo != 0 || hi != 1 {
		t.Error("empty score")
	}
}

func TestComparePaired(t *testing.T) {
	all := FixedPerFamily * len(Names(1))
	one := func(r RunGrades) []RunGrades { return []RunGrades{r} }
	base := grades(1, 40, func(_ string, i int) bool { return i%3 != 0 })
	same, err := ComparePaired(one(base), one(base))
	if err != nil || same.Diff != 0 || same.Items != all || same.Verdict != VerdictNoDifference || same.Hi <= 0 || same.Hi > 0.02 || same.Lo != -same.Hi {
		t.Errorf("identical runs: %+v %v", same, err)
	}
	worse := grades(1, 40, func(_ string, i int) bool { return i%3 != 0 && i%8 != 1 })
	p, _ := ComparePaired(one(base), one(worse))
	q, _ := ComparePaired(one(worse), one(base))
	if p.Verdict != VerdictAHigher || q.Verdict != VerdictBHigher || p.Diff != -q.Diff || p.ABetter != q.BBetter || p.Lo != -q.Hi {
		t.Errorf("worse run: %+v / %+v", p, q)
	}
	// Repeating a run adds no information; a run that differs from its repeat counts half.
	rep, _ := ComparePaired([]RunGrades{base, base, base}, one(worse))
	if rep != p {
		t.Errorf("repeated runs changed the result: %+v, want %+v", rep, p)
	}
	half, _ := ComparePaired([]RunGrades{base, worse}, one(worse))
	if d := half.Diff - p.Diff/2; d > 1e-12 || d < -1e-12 || half.Hi-half.Lo >= p.Hi-p.Lo {
		t.Errorf("group mean: %+v", half)
	}
	if p, _ := ComparePaired(one(base.with("trace", 32, "-")), one(base)); p.Items != all-32 || p.Verdict != VerdictNoDifference {
		t.Errorf("eight shared items: %+v", p)
	}
	if p, _ := ComparePaired(one(base.with("trace", 33, "-")), one(base)); p.Items != all-33 || p.Verdict != VerdictNotEnoughData {
		t.Errorf("seven shared items: %+v", p)
	}
	v2 := grades(2, 50, func(string, int) bool { return true })
	for _, pair := range [][2][]RunGrades{{one(base), one(v2)}, {{base, v2}, one(base)}, {one(v2), one(v2)}} {
		if _, err := ComparePaired(pair[0], pair[1]); err != ErrSuiteMajor {
			t.Errorf("suite 2 compared: %v", err)
		}
	}
	if p, _ := ComparePaired(one(base), nil); p.Verdict != VerdictNotEnoughData || p.Lo != -1 || p.Hi != 1 {
		t.Errorf("nothing to compare: %+v", p)
	}
}

// ---- files shared with other languages and versions ----

type scoreVector struct {
	Name      string      `json:"name"`
	A         []RunGrades `json:"a"`
	B         []RunGrades `json:"b"`
	ResultsA  []Result    `json:"results_a"` // of the first run in A
	CompleteA bool        `json:"complete_a"`
	ScoreA    [3]float64  `json:"score_a"` // mean, lo, hi
	Paired    *Paired     `json:"paired"`  // null: the suite majors differ, no comparison
}

func scoreVectors() []scoreVector {
	r := NewRNG(2026)
	// flip returns from with each item changed with probability pct.
	flip := func(from RunGrades, pct int) RunGrades {
		return grades(from.SuiteMajor, len(from.Items["trace"]), func(f string, i int) bool { return (from.Items[f][i] == ItemPass) != r.Chance(pct) })
	}
	a := grades(1, 40, func(string, int) bool { return r.Chance(75) })
	short := grades(1, 12, func(string, int) bool { return r.Chance(60) })
	near, far := flip(a, 4), flip(a, 30)
	vs := []scoreVector{
		{Name: "identical runs", A: []RunGrades{a}, B: []RunGrades{a}},
		{Name: "a few items differ", A: []RunGrades{a}, B: []RunGrades{near}},
		{Name: "many items differ", A: []RunGrades{a}, B: []RunGrades{far}},
		{Name: "two runs against one", A: []RunGrades{a, near}, B: []RunGrades{far}},
		{Name: "one harness error", A: []RunGrades{a.with("trace", 1, "-")}, B: []RunGrades{a}},
		{Name: "too many errors", A: []RunGrades{a.with("kv_retrieve", 33, "-")}, B: []RunGrades{a}},
		{Name: "perfect run", A: []RunGrades{grades(1, 40, func(string, int) bool { return true })}, B: []RunGrades{a}},
		{Name: "12 items per family", A: []RunGrades{short}, B: []RunGrades{flip(short, 10)}},
		{Name: "different suite majors", A: []RunGrades{a}, B: []RunGrades{grades(2, 50, func(string, int) bool { return true })}},
	}
	for i := range vs {
		v := &vs[i]
		v.ResultsA = tally(v.A[0])
		v.CompleteA = CoverageGap(v.A[0].SuiteMajor, v.ResultsA) == ""
		v.ScoreA[0], v.ScoreA[1], v.ScoreA[2] = MacroAverage(v.ResultsA)
		if p, err := ComparePaired(v.A, v.B); err == nil {
			v.Paired = &p
		}
	}
	return vs
}

func checkFile(t *testing.T, path string, got []byte) {
	t.Helper()
	if *update {
		if err := os.WriteFile(path, got, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(want) != string(got) {
		t.Errorf("%s is out of date; if the change is intended, run go test -run %s -update", path, t.Name())
	}
}

func TestScoreVectors(t *testing.T) {
	var sb strings.Builder
	sb.WriteString("[\n")
	vs := scoreVectors()
	for i, v := range vs {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		sb.Write(b)
		if i < len(vs)-1 {
			sb.WriteByte(',')
		}
		sb.WriteByte('\n')
	}
	sb.WriteString("]\n")
	checkFile(t, "testdata/score_vectors.json", []byte(sb.String()))
}

// TestGoldenV1Full pins every fixed major 1 item: the server regrades old runs with them.
func TestGoldenV1Full(t *testing.T) {
	h := sha256.New()
	for _, fam := range Names(1) {
		for _, it := range Items(1, fam, 40) {
			fmt.Fprintf(h, "%s\x00%d\x00%s\x00%s\x00%d\x00", fam, it.Index, it.Prompt, it.Answer, it.MaxTokens)
		}
		for i := 0; i < 50; i++ {
			it, _ := ItemAt(1, fam, SeededBase+i*104729%SeededSpan)
			fmt.Fprintf(h, "%s\x00%d\x00%s\x00%s\x00%d\x00", fam, it.Index, it.Prompt, it.Answer, it.MaxTokens)
		}
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != goldenV1Full {
		t.Errorf("major 1 items changed: %s", got)
	}
}

// Computed from the code of suite 1.10, before the major 2 generators were added.
const goldenV1Full = "19d7aa69aa551b335fce49acb5dd42cf13645a02e3951743cedc713a64d9affb"
