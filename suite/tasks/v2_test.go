package tasks

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// ---- independent solvers: they read only the prompt text ----

func must(t *testing.T, ok bool, format string, args ...any) {
	t.Helper()
	if !ok {
		t.Fatalf(format, args...)
	}
}

var (
	lgV1Head  = regexp.MustCompile(`Their names are ([^.]*)\. The (\w+)s used are ([^,;]*(?:, [^,;]*)*), and the (\w+)s used are ([^;]*); each`)
	lgV2Head  = regexp.MustCompile(`The people are ([^(]*) \(in no particular order\)\. Each person has a different (\w+) \(([^)]*)\) and a different (\w+) \(([^)]*)\)`)
	lgOrder   = regexp.MustCompile(`From house 1 to house \d, the people are: ([^.]*)\.`)
	lgClue    = regexp.MustCompile(`(?m)^\d+\. (.*)$`)
	lgPos     = regexp.MustCompile(`^(.*) lives in house (\d)\.$`)
	lgLeft    = regexp.MustCompile(`^(.*) lives directly to the left of (.*) \(in the next lower-numbered house\)\.$`)
	lgNext    = regexp.MustCompile(`^(.*) lives right next to (.*?)(?: \(on either side\))?\.$`)
	lgNot     = regexp.MustCompile(`^(.*) is not (.*)\.$`)
	lgSame    = regexp.MustCompile(`^(.*) is (.*)\.$`)
	lgAsk     = regexp.MustCompile(`(?m)^(Who|Which pet|What|Which fruit|Which sport)\b.*house (\d).*\?`)
	lgRole    = regexp.MustCompile(`^(?i:the) (\w+) (?:owner|drinker|eater|player)$`)
	lgAskNoun = map[string]string{"Which pet": "pet", "What": "drink", "Which fruit": "fruit", "Which sport": "sport"}
)

// solveLogicPrompt returns every answer to the question that is consistent with the prompt, and the number of
// complete placements.
func solveLogicPrompt(t *testing.T, prompt string) (answers map[string]bool, placements int) {
	t.Helper()
	m := lgV2Head.FindStringSubmatch(prompt)
	if m == nil {
		m = lgV1Head.FindStringSubmatch(prompt)
	}
	must(t, m != nil, "cannot parse:\n%s", prompt)
	groups := [][]string{strings.Split(m[1], ", "), strings.Split(m[3], ", "), strings.Split(m[5], ", ")}
	nouns := []string{"", m[2], m[4]}
	n := len(groups[0])
	ask := lgAsk.FindStringSubmatch(prompt)
	must(t, ask != nil, "no question:\n%s", prompt)
	askHouse, _ := strconv.Atoi(ask[2])
	askGroup := 0
	for g := 1; g < 3; g++ {
		if ask[1] != "Who" && lgAskNoun[ask[1]] == nouns[g] {
			askGroup = g
		}
	}
	name := func(s string) string {
		if r := lgRole.FindStringSubmatch(s); r != nil {
			return r[1]
		}
		return s
	}
	type test func(h map[string]int) bool
	var tests []test
	if o := lgOrder.FindStringSubmatch(prompt); o != nil {
		for i, p := range strings.Split(o[1], ", ") {
			tests = append(tests, func(h map[string]int) bool { return h[p] == i+1 })
		}
	}
	for _, c := range lgClue.FindAllStringSubmatch(prompt, -1) {
		if x := lgPos.FindStringSubmatch(c[1]); x != nil {
			a := name(x[1])
			k, _ := strconv.Atoi(x[2])
			tests = append(tests, func(h map[string]int) bool { return h[a] == k })
		} else if x := lgLeft.FindStringSubmatch(c[1]); x != nil {
			a, b := name(x[1]), name(x[2])
			tests = append(tests, func(h map[string]int) bool { return h[a]+1 == h[b] })
		} else if x := lgNext.FindStringSubmatch(c[1]); x != nil {
			a, b := name(x[1]), name(x[2])
			tests = append(tests, func(h map[string]int) bool { return h[a]-h[b] == 1 || h[b]-h[a] == 1 })
		} else if x := lgNot.FindStringSubmatch(c[1]); x != nil {
			a, b := name(x[1]), name(x[2])
			tests = append(tests, func(h map[string]int) bool { return h[a] != h[b] })
		} else if x := lgSame.FindStringSubmatch(c[1]); x != nil {
			a, b := name(x[1]), name(x[2])
			tests = append(tests, func(h map[string]int) bool { return h[a] == h[b] })
		} else {
			t.Fatalf("unknown clue %q", c[1])
		}
	}
	answers = map[string]bool{}
	h := map[string]int{}
	var place func(g, house, used int)
	place = func(g, house, used int) {
		if house > n {
			if g < 2 {
				place(g+1, 1, 0)
				return
			}
			for _, f := range tests {
				if !f(h) {
					return
				}
			}
			placements++
			for _, v := range groups[askGroup] {
				if h[v] == askHouse {
					answers[strings.ToLower(v)] = true
				}
			}
			return
		}
		for i, v := range groups[g] {
			if used&(1<<i) == 0 {
				h[v] = house
				place(g, house+1, used|1<<i)
			}
		}
	}
	place(0, 1, 0)
	for _, s := range groups {
		for _, v := range s {
			must(t, h[v] > 0, "value %q never placed", v)
		}
	}
	return answers, placements
}

func seedsFor(t *testing.T, n int) int {
	if testing.Short() {
		return n / 10
	}
	return n
}

func TestLogicGridV2UniqueByIndependentSolver(t *testing.T) {
	kinds := map[string]int{}
	check := func(it Item) {
		ans, placements := solveLogicPrompt(t, it.Prompt)
		if placements != 1 || len(ans) != 1 || !ans[it.Answer] {
			t.Fatalf("index %d: %d placements, answers %v, key %q\n%s", it.Index, placements, ans, it.Answer, it.Prompt)
		}
		kinds[lgAsk.FindStringSubmatch(it.Prompt)[1]]++
		if regexp.MustCompile(`(?m)^\d+\. .*lives in house ` + lgAsk.FindStringSubmatch(it.Prompt)[2] + `\.$`).MatchString(it.Prompt) {
			// a direct placement in the asked house must be about another category
			for _, c := range lgClue.FindAllStringSubmatch(it.Prompt, -1) {
				if x := lgPos.FindStringSubmatch(c[1]); x != nil && x[2] == lgAsk.FindStringSubmatch(it.Prompt)[2] && strings.Contains(strings.ToLower(x[1]), it.Answer) {
					t.Fatalf("index %d: a clue states the answer\n%s", it.Index, it.Prompt)
				}
			}
		}
	}
	for i := 0; i < seedsFor(t, 2000); i++ {
		it, _ := ItemAt(2, "logic_grid", i)
		check(it)
		x, _ := ItemAt(2, "logic_grid", SeededBase+i*7919%SeededSpan)
		check(x)
	}
	if len(kinds) != 5 {
		t.Errorf("question kinds %v", kinds)
	}
}

// The major 1 puzzles are kept as they are, but they are not fair: this documents why 1.x and 2.x differ.
func TestLogicGridV1WasAmbiguous(t *testing.T) {
	bad := 0
	for _, it := range Items(1, "logic_grid", 40) {
		if ans, _ := solveLogicPrompt(t, it.Prompt); len(ans) > 1 {
			bad++
		}
	}
	if bad != 33 {
		t.Errorf("%d of 40 major 1 puzzles have more than one valid answer, expected 33", bad)
	}
}

func atoi(s string) int { n, _ := strconv.Atoi(s); return n }

var arithRules = []struct {
	re *regexp.Regexp
	f  func(m []string, own map[string]int)
}{
	{regexp.MustCompile(`^(\w+) starts with (\d+) \w+$`), func(m []string, o map[string]int) { o[m[1]] = atoi(m[2]) }},
	{regexp.MustCompile(`^(\w+) buys (\d+) more \w+$`), func(m []string, o map[string]int) { o[m[1]] += atoi(m[2]) }},
	{regexp.MustCompile(`^(\w+) loses (\d+) \w+$`), func(m []string, o map[string]int) { o[m[1]] -= atoi(m[2]) }},
	{regexp.MustCompile(`^(\w+) receives (\d+) bags with (\d+) \w+ in each bag$`), func(m []string, o map[string]int) { o[m[1]] += atoi(m[2]) * atoi(m[3]) }},
	{regexp.MustCompile(`^(\w+)'s number of \w+ doubles$`), func(m []string, o map[string]int) { o[m[1]] *= 2 }},
	{regexp.MustCompile(`^(\w+)'s number of \w+ triples$`), func(m []string, o map[string]int) { o[m[1]] *= 3 }},
	{regexp.MustCompile(`^(\w+) gives (\d+) \w+ to (\w+)$`), func(m []string, o map[string]int) { o[m[1]] -= atoi(m[2]); o[m[3]] += atoi(m[2]) }},
	{regexp.MustCompile(`^(\w+) gives exactly one (half|third|quarter|fifth) of all their \w+ to (\w+)$`), func(m []string, o map[string]int) {
		g := map[string]int{"half": 2, "third": 3, "quarter": 4, "fifth": 5}[m[2]]
		if o[m[1]]%g != 0 {
			panic("not divisible")
		}
		k := o[m[1]] / g
		o[m[1]] -= k
		o[m[3]] += k
	}},
	{regexp.MustCompile(`^(\w+) buys as many \w+ as (\w+) has at this moment$`), func(m []string, o map[string]int) { o[m[1]] += o[m[2]] }},
	{regexp.MustCompile(`^(\w+) sells exactly half of their \w+$`), func(m []string, o map[string]int) {
		if o[m[1]]%2 != 0 {
			panic("odd half")
		}
		o[m[1]] /= 2
	}},
	{regexp.MustCompile(`^\w+ also owns \d+ \w+$`), func([]string, map[string]int) {}},
	{regexp.MustCompile(`^\w+ is \d+ years old$`), func([]string, map[string]int) {}},
}

func TestArithV2IndependentSolver(t *testing.T) {
	total := regexp.MustCompile(`^How many \w+ do (.*) have in total at the end\?$`)
	more := regexp.MustCompile(`^At the end, how many more \w+ does (\w+) have than (\w+)\?$`)
	one := regexp.MustCompile(`^How many \w+ does (\w+) have at the end\?$`)
	aside := regexp.MustCompile(`^(\w+) (also owns|is \d+ years)`)
	digits := regexp.MustCompile(`\d+`)
	for i := 0; i < seedsFor(t, 20000); i++ {
		it, _ := ItemAt(2, "arith_word", i)
		parts := strings.Split(it.Prompt, "\n\n")
		own, asides := map[string]int{}, map[string]bool{}
		for _, s := range strings.Split(strings.TrimSuffix(parts[0], "."), ". ") {
			hit := false
			for _, r := range arithRules {
				if m := r.re.FindStringSubmatch(s); m != nil {
					r.f(m, own)
					hit = true
					break
				}
			}
			must(t, hit, "index %d: unknown sentence %q", i, s)
			if m := aside.FindStringSubmatch(s); m != nil {
				must(t, !asides[m[1]+digits.ReplaceAllString(m[2], "")], "index %d: %q contradicts an earlier sentence", i, s)
				asides[m[1]+digits.ReplaceAllString(m[2], "")] = true
			}
			for n, v := range own {
				must(t, v >= 0 && v <= 10000, "index %d: %s has %d", i, n, v)
			}
		}
		got := 0
		if m := total.FindStringSubmatch(parts[1]); m != nil {
			names := strings.Split(strings.ReplaceAll(m[1], " and ", ", "), ", ")
			must(t, len(names) == len(own), "index %d: total over %v of %v", i, names, own)
			for _, n := range names {
				got += own[n]
			}
		} else if m := more.FindStringSubmatch(parts[1]); m != nil {
			got = own[m[1]] - own[m[2]]
			must(t, got > 0, "index %d: difference %d", i, got)
		} else if m := one.FindStringSubmatch(parts[1]); m != nil {
			got = own[m[1]]
		} else {
			t.Fatalf("index %d: unknown question %q", i, parts[1])
		}
		if strconv.Itoa(got) != it.Answer {
			t.Fatalf("index %d: solver %d, key %s\n%s", i, got, it.Answer, it.Prompt)
		}
	}
}

func TestKVV2IndependentSolver(t *testing.T) {
	say := regexp.MustCompile(`(The access code for|Correction: the access code for) ([a-z]+-[a-z]+-\d+) is (?:now )?([a-z0-9]{6})\.`)
	ask := regexp.MustCompile(`What are the access codes for (.*)\? Finish`)
	for i := 0; i < seedsFor(t, 800); i++ {
		it, _ := ItemAt(2, "kv_retrieve", i)
		doc, tail, _ := strings.Cut(it.Prompt, "--- DOCUMENT END ---")
		_, doc, _ = strings.Cut(doc, "--- DOCUMENT START ---")
		codes, stem, fixes := map[string]string{}, map[string]int{}, 0
		for _, m := range say.FindAllStringSubmatch(doc, -1) {
			_, known := codes[m[2]]
			fix := strings.HasPrefix(m[1], "Corr")
			must(t, known == fix, "index %d: %q out of order", i, m[0])
			if fix {
				fixes++
			} else {
				stem[m[2][:strings.LastIndex(m[2], "-")]]++
			}
			codes[m[2]] = m[3]
		}
		keys := strings.Split(strings.ReplaceAll(ask.FindStringSubmatch(tail)[1], " and ", ", "), ", ")
		var vals []string
		for _, k := range keys {
			must(t, codes[k] != "", "index %d: no code for %s", i, k)
			must(t, stem[k[:strings.LastIndex(k, "-")]] >= 4, "index %d: %s has no look-alikes", i, k)
			vals = append(vals, codes[k])
		}
		if strings.Join(vals, ", ") != it.Answer {
			t.Fatalf("index %d: solver %v, key %s", i, vals, it.Answer)
		}
		if want := []int{0, 1, 1, 2}[it.Difficulty-1]; fixes != want {
			t.Fatalf("index %d: %d corrections, want %d", i, fixes, want)
		}
		if toks, want := len(it.Prompt)/4, KVTargetTokensV2(it.Difficulty); toks < want*9/10 || toks > want*115/100 {
			t.Fatalf("index %d: about %d tokens, want about %d", i, toks, want)
		}
	}
}

func TestJSONV2IndependentSolver(t *testing.T) {
	for i := 0; i < seedsFor(t, 10000); i++ {
		it, _ := ItemAt(2, "json_fill", i)
		factText, rest, _ := strings.Cut(strings.TrimPrefix(it.Prompt, "Facts:\n- "), "\n\nFill in a JSON object about ")
		who := rest[:strings.Index(rest, " with exactly")]
		find := func(pat string) []string {
			re := regexp.MustCompile("^" + strings.ReplaceAll(pat, "WHO", who) + `\.$`)
			var hit []string
			for _, f := range strings.Split(factText, "\n- ") {
				if m := re.FindStringSubmatch(f); m != nil {
					must(t, hit == nil, "index %d: two facts match %s", i, pat)
					hit = m
				}
			}
			return hit
		}
		got := map[string]any{}
		for _, m := range regexp.MustCompile(`(?m)^- "(\w+)": (.*)$`).FindAllStringSubmatch(rest, -1) {
			switch k := m[1]; k {
			case "name":
				got[k] = who
			case "age":
				if y := regexp.MustCompile(`reached in (\d+)`).FindStringSubmatch(m[2]); y != nil {
					got[k] = atoi(y[1]) - atoi(find(`WHO was born in (\d+)`)[1])
				} else {
					got[k] = atoi(find(`WHO is (\d+) years old`)[1])
				}
			case "city":
				got[k] = find(`WHO lives in (\w+)`)[1]
			case "job":
				got[k] = find(`By trade, WHO works as a (\w+)`)[1]
			case "languages":
				l := strings.Split(strings.ReplaceAll(find(`WHO speaks (.*)`)[1], " and ", ", "), ", ")
				sort.Strings(l)
				got[k] = l
			case "email", "phone", "nickname":
				must(t, !strings.Contains(factText, k), "index %d: %s is stated", i, k)
				got[k] = nil
			case "siblings":
				x := find(`WHO has (\d+) brothers and (\d+) sisters`)
				got[k] = atoi(x[1]) + atoi(x[2])
			case "address":
				x := find(`The home address of WHO is (\d+ [\w ]+), postal code (\d+)`)
				got[k] = map[string]string{"street": x[1], "zip": x[2]}
			case "manager":
				x := find(`WHO reports to (\w+), who runs the (\w+) department`)
				got[k] = map[string]string{"name": x[1], "department": x[2]}
			case "has_car":
				got[k] = find(`WHO bought a car (.*)`)[1] == "and still has it"
			default:
				t.Fatalf("index %d: unknown key %s", i, k)
			}
		}
		b, _ := json.Marshal(got)
		if !GradeAt(2, 0, it, "Final answer: "+string(b)) {
			t.Fatalf("index %d: solver %s, key %s\n%s", i, b, it.Answer, it.Prompt)
		}
	}
}

func TestV2GenerationAndGrading(t *testing.T) {
	budget := map[string]int{"trace": 768, "arith_word": 512, "kv_retrieve": 256, "constraints": 384, "json_fill": 384, "strings": 256, "calendar": 384, "logic_grid": 1024}
	for _, fam := range Names() {
		n := seedsFor(t, 3000)
		if fam == "kv_retrieve" || fam == "logic_grid" {
			n = seedsFor(t, 400)
		}
		for i := 0; i < n; i++ {
			it, _ := ItemAt(2, fam, i)
			again, _ := ItemAt(2, fam, i)
			if it.Prompt != again.Prompt || it.Answer != again.Answer || it.MaxTokens != budget[fam] {
				t.Fatalf("%s/%d: not deterministic, or budget %d", fam, i, it.MaxTokens)
			}
			if !GradeAt(2, 0, it, reference(it)) {
				t.Fatalf("%s/%d: reference rejected: %q for %q\n%s", fam, i, reference(it), it.Answer, it.Prompt)
			}
			// Two weak rules can accept any text, so constraints has no generic wrong reply.
			if (fam != "constraints" && GradeAt(2, 0, it, wrong(it))) || GradeAt(2, 0, it, "") {
				t.Fatalf("%s/%d: wrong reply accepted", fam, i)
			}
		}
	}
}

// Rule counts rise with difficulty and no item combines rules that the prompt leaves open.
func TestConstraintsV2Rules(t *testing.T) {
	for i := 0; i < seedsFor(t, 5000); i++ {
		it, _ := ItemAt(2, "constraints", i)
		k := map[string]bool{}
		for _, r := range decodeRules(it.Answer) {
			k[r.kind] = true
		}
		if len(k) != 1+it.Difficulty || (k["title"] && k["paragraphs"]) {
			t.Fatalf("index %d: rules %v", i, k)
		}
	}
}

func TestGradeV2Decoration(t *testing.T) {
	for _, c := range []struct {
		fam, answer, reply string
		want               bool
	}{
		{"calendar", "Monday", "<answer>Monday", true},
		{"calendar", "Monday", "<answer>Monday</answer>", true},
		{"calendar", "184", "<184>", true},
		{"calendar", "190", "190 days", true},
		{"calendar", "190", "191 days", false},
		{"calendar", "190", "190 or 191", false},
		{"calendar", "2020-01-02", "2020-01-03", false},
		{"arith_word", "42", `$\boxed{42}$`, true},
		{"arith_word", "42", `\(42\)`, true},
		{"arith_word", "42", "42 marbles", true},
		{"arith_word", "42", "-42", false},
		{"arith_word", "42", "4 2", false},
		{"arith_word", "1042", "1,042", true},
		{"strings", "nar", "n a r", false},
		{"logic_grid", "alice", "**Alice**.", true},
		{"logic_grid", "alice", "Alice or Bob", false},
		{"trace", "5 | [1, 2]", "`5|[1,2]`", true},
		{"trace", "5 | [1, 2]", "5 | [12]", false},
		{"kv_retrieve", "a1b2cd, x1y2zz", "a1b2cd,x1y2zz", true},
		{"kv_retrieve", "a1b2cd, x1y2zz", "x1y2zz, a1b2cd", false},
	} {
		if got := GradeAt(2, 0, Item{Family: c.fam, Answer: c.answer}, "Final answer: "+c.reply); got != c.want {
			t.Errorf("%s: %q for %q = %v", c.fam, c.reply, c.answer, got)
		}
	}
	// Major 1 keeps its stricter matching.
	if GradeAt(1, 10, Item{Family: "calendar", Answer: "190"}, "Final answer: 190 days") {
		t.Error("major 1 grading changed")
	}
}

func TestAnswerFinishedAndClip(t *testing.T) {
	for _, c := range []struct {
		fam, out string
		want     bool
	}{
		{"arith_word", "work", false},
		{"arith_word", "Final answer:", false},
		{"arith_word", "Final answer: 12", false}, // may be the start of 123
		{"arith_word", "Final answer: 12\n", true},
		{"arith_word", "Final answer: 12\n\nLet me check. Final answer: 1", false},
		{"arith_word", "**Final answer:** 12.\nmore", true},
		{"constraints", "a text\n", false},
	} {
		if got := AnswerFinished(c.fam, c.out); got != c.want {
			t.Errorf("AnswerFinished(%s, %q) = %v", c.fam, c.out, got)
		}
	}
	long := strings.Repeat("é", 100) + "Final answer: 7"
	got, clipped := ClipReply(long, 32)
	if !clipped || len(got) > 32 || !strings.HasSuffix(got, "Final answer: 7") || strings.ContainsRune(got, '\uFFFD') {
		t.Errorf("clip = %q %v", got, clipped)
	}
	if got, clipped := ClipReply("short", 32); got != "short" || clipped {
		t.Error("short text changed")
	}
}

func TestForbiddenForIgnoresUnsafeRunTokens(t *testing.T) {
	it := Item{Family: "strings", Answer: "abc"}
	reply := "Final answer: abc"
	for _, tok := range []string{"Final answer:", "x", "abc", "answer", "<" + strings.Repeat("a", 200) + ">"} {
		if ok, _ := GradeReply(2, 0, it, reply, []string{tok}); !ok {
			t.Errorf("run token %q broke a correct answer", tok)
		}
	}
	if ok, hits := GradeReply(2, 0, it, reply+"<custom_end>", []string{"<custom_end>"}); ok || len(hits) != 1 {
		t.Errorf("leak not found: %v %v", ok, hits)
	}
}

// ---- score ----

func outcomes(n int, right func(f string, i int) bool) []Outcome {
	var out []Outcome
	for _, f := range Names() {
		for i := 0; i < n; i++ {
			out = append(out, Outcome{Family: f, Index: i, Scored: true, Correct: right(f, i)})
		}
	}
	return out
}

func tally(os []Outcome) []Result {
	var rs []Result
	for _, f := range Names() {
		r := Result{Family: f}
		for _, o := range os {
			if o.Family == f && o.Scored && o.Index < SeededBase {
				r.Total++
				if o.Correct {
					r.Correct++
				}
			}
		}
		rs = append(rs, r)
	}
	return rs
}

func TestCoverageGap(t *testing.T) {
	full := func(n int) []Result {
		var rs []Result
		for _, f := range Names() {
			rs = append(rs, Result{Family: f, Total: n})
		}
		return rs
	}
	set := func(ns ...int) []Result {
		rs := full(40)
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
		{"complete", 2, full(40), true},
		{"two errors in two families", 2, set(38, 38), true},
		{"three errors in one family", 2, set(37), false},
		{"five errors in total", 2, set(38, 38, 39), false},
		{"eight items is a 1.x rule", 2, full(8), false},
		{"extras counted in", 2, set(41), false},
		{"family missing", 2, full(40)[1:], false},
		{"family twice", 2, append(full(40), full(40)[0]), false},
		{"unknown family", 2, append(full(40), Result{Family: "x", Total: 40}), false},
		{"1.x floor", 1, full(8), true},
		{"1.x with extras", 1, full(42), true},
		{"1.x below the floor", 1, append(full(8)[1:], Result{Family: "trace", Total: 7}), false},
		{"nothing", 2, nil, false},
	} {
		if got := CoverageGap(c.major, c.rs); (got == "") != c.ok {
			t.Errorf("%s: %q", c.name, got)
		}
	}
}

func TestScoreInterval(t *testing.T) {
	os := outcomes(40, func(_ string, i int) bool { return i%4 != 0 })
	m, lo, hi := MacroAverage(tally(os))
	// 320 items at 75%: the standard error is 2.4 points, so the interval is about ±4.7. The old band was ±13.
	if m != 0.75 || hi-lo < 0.085 || hi-lo > 0.10 || lo >= m || hi <= m {
		t.Errorf("score %v [%v, %v]", m, lo, hi)
	}
	m, lo, hi = MacroAverage(tally(outcomes(40, func(string, int) bool { return true })))
	if m != 1 || hi != 1 || lo > 0.995 || lo < 0.97 {
		t.Errorf("perfect score [%v, %v]", lo, hi)
	}
	if m, lo, hi := MacroAverage(nil); m != 0 || lo != 0 || hi != 1 {
		t.Error("empty score")
	}
}

func TestComparePaired(t *testing.T) {
	base := RunOutcomes{2, outcomes(40, func(_ string, i int) bool { return i%3 != 0 })}
	same, err := ComparePaired(base, base)
	if err != nil || same.Diff != 0 || same.Shared != 320 || same.Verdict != VerdictNoDifference || same.Hi <= 0 || same.Hi > 0.02 || same.Lo != -same.Hi {
		t.Errorf("identical runs: %+v %v", same, err)
	}
	worse := RunOutcomes{2, outcomes(40, func(_ string, i int) bool { return i%3 != 0 && i%8 != 1 })}
	p, _ := ComparePaired(base, worse)
	q, _ := ComparePaired(worse, base)
	if p.Verdict != VerdictAHigher || q.Verdict != VerdictBHigher || p.Diff != -q.Diff || p.OnlyA != q.OnlyB {
		t.Errorf("worse run: %+v / %+v", p, q)
	}
	// Extras and unscored items are ignored; a family without enough shared items gives no verdict.
	noisy := RunOutcomes{2, append([]Outcome(nil), base.Items...)}
	noisy.Items = append(noisy.Items, Outcome{Family: "trace", Index: SeededBase + 1, Scored: true})
	for i := 0; i < 5; i++ {
		noisy.Items[i].Scored = false
	}
	if p, _ := ComparePaired(base, noisy); p.Shared != 315 || p.Verdict != VerdictNotEnoughData {
		t.Errorf("missing items: %+v", p)
	}
	if _, err := ComparePaired(base, RunOutcomes{1, base.Items}); err != ErrSuiteMajor {
		t.Errorf("majors compared: %v", err)
	}
	if p, _ := ComparePaired(base, RunOutcomes{2, nil}); p.Verdict != VerdictNotEnoughData || p.Lo != -1 || p.Hi != 1 {
		t.Errorf("nothing shared: %+v", p)
	}
}

// ---- files shared with other languages and versions ----

// vectorRun is a compact RunOutcomes: one character per index 0..n-1 of a family, "1" right, "0" wrong, "x" not
// scored. Extras are challenge-seeded items, which both functions must ignore.
type vectorRun struct {
	SuiteMajor int               `json:"suite_major"`
	Items      map[string]string `json:"items"`
	Extras     []Outcome         `json:"extras,omitempty"`
}

func compact(r RunOutcomes) vectorRun {
	v := vectorRun{SuiteMajor: r.SuiteMajor, Items: map[string]string{}}
	for _, o := range r.Items {
		switch {
		case o.Index >= SeededBase:
			v.Extras = append(v.Extras, o)
		case !o.Scored:
			v.Items[o.Family] += "x"
		case o.Correct:
			v.Items[o.Family] += "1"
		default:
			v.Items[o.Family] += "0"
		}
	}
	return v
}

type scoreVector struct {
	Name      string      `json:"name"`
	RunA      RunOutcomes `json:"-"`
	RunB      RunOutcomes `json:"-"`
	A         vectorRun   `json:"a"`
	B         vectorRun   `json:"b"`
	ResultsA  []Result    `json:"results_a"`
	CompleteA bool        `json:"complete_a"`
	ScoreA    [3]float64  `json:"score_a"` // mean, lo, hi
	Paired    *Paired     `json:"paired"`  // null: the suite majors differ, no comparison
}

func scoreVectors() []scoreVector {
	r := NewRNG(2026)
	noisy := func(major, n, pct, errPct int, from []Outcome) RunOutcomes {
		out := RunOutcomes{SuiteMajor: major}
		for i, o := range outcomes(n, func(_ string, i int) bool { return r.Chance(pct) }) {
			if from != nil {
				o.Correct = from[i].Correct != r.Chance(pct)
			}
			if r.Chance(errPct) {
				o.Scored, o.Correct = false, false
			}
			out.Items = append(out.Items, o)
		}
		return out
	}
	a := noisy(2, 40, 75, 0, nil)
	holes := RunOutcomes{2, append([]Outcome(nil), a.Items...)}
	holes.Items[3] = Outcome{Family: "trace", Index: 3}
	holes.Items = append(holes.Items, Outcome{Family: "trace", Index: SeededBase + 9, Scored: true, Correct: true})
	v1 := noisy(1, 12, 60, 0, nil)
	vs := []scoreVector{
		{Name: "identical runs", RunA: a, RunB: a},
		{Name: "a few items differ", RunA: a, RunB: noisy(2, 40, 4, 0, a.Items)},
		{Name: "many items differ", RunA: a, RunB: noisy(2, 40, 30, 0, a.Items)},
		{Name: "one harness error and one extra", RunA: holes, RunB: a},
		{Name: "too many errors", RunA: noisy(2, 40, 75, 12, nil), RunB: a},
		{Name: "perfect run", RunA: RunOutcomes{2, outcomes(40, func(string, int) bool { return true })}, RunB: a},
		{Name: "suite 1 pair", RunA: v1, RunB: noisy(1, 12, 10, 0, v1.Items)},
		{Name: "different suite majors", RunA: a, RunB: v1},
	}
	for i := range vs {
		v := &vs[i]
		v.A, v.B = compact(v.RunA), compact(v.RunB)
		v.ResultsA = tally(v.RunA.Items)
		v.CompleteA = CoverageGap(v.RunA.SuiteMajor, v.ResultsA) == ""
		v.ScoreA[0], v.ScoreA[1], v.ScoreA[2] = MacroAverage(v.ResultsA)
		if p, err := ComparePaired(v.RunA, v.RunB); err == nil {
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

// TestGoldenV2 pins every fixed major 2 item by hash. A change here after release needs a new suite MAJOR.
func TestGoldenV2(t *testing.T) {
	var sb strings.Builder
	for _, fam := range Names() {
		for _, it := range Items(2, fam, FixedPerFamily) {
			h := sha256.Sum256([]byte(it.Prompt + "\x00" + it.Answer + "\x00" + strconv.Itoa(it.MaxTokens)))
			fmt.Fprintf(&sb, "%s %d %s\n", fam, it.Index, hex.EncodeToString(h[:12]))
		}
	}
	checkFile(t, "testdata/golden_v2.txt", []byte(sb.String()))
}

// TestGoldenV1Full pins every fixed major 1 item: the server regrades old runs with them.
func TestGoldenV1Full(t *testing.T) {
	h := sha256.New()
	for _, fam := range Names() {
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
