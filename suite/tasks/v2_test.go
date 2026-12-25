package tasks

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"slices"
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
	lgV2Head  = regexp.MustCompile(`The people are ([^(.]*?)(?: \(in no particular order\))?\. Each person has a different (\w+) \(([^)]*)\) and a different (\w+) \(([^)]*)\)`)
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
		shape := logicShapes[it.Difficulty-1]
		direct := len(regexp.MustCompile(`(?m)^\d+\. .* lives in house \d\.$`).FindAllString(it.Prompt, -1))
		if !strings.HasPrefix(it.Prompt, fmt.Sprintf("There are %d houses", shape.houses)) || direct != shape.direct || strings.Contains(it.Prompt, "From house 1") != shape.ordered || strings.Contains(it.Prompt, "no particular order") == shape.ordered {
			t.Fatalf("index %d: not the shape of its difficulty\n%s", it.Index, it.Prompt)
		}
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
	{regexp.MustCompile(`^(\w+) gives (\w+) exactly (half|one third|one quarter|one fifth) of the \w+ that (\w+) has at this moment$`), func(m []string, o map[string]int) {
		g := map[string]int{"half": 2, "one third": 3, "one quarter": 4, "one fifth": 5}[m[3]]
		if o[m[1]]%g != 0 || m[4] != m[1] {
			panic("not divisible, or somebody else's")
		}
		k := o[m[1]] / g
		o[m[1]] -= k
		o[m[2]] += k
	}},
	{regexp.MustCompile(`^(\w+) buys as many \w+ as (\w+) has at this moment$`), func(m []string, o map[string]int) { o[m[1]] += o[m[2]] }},
	{regexp.MustCompile(`^(\w+) sells exactly half of the \w+ that (\w+) has at this moment$`), func(m []string, o map[string]int) {
		if o[m[1]]%2 != 0 || m[2] != m[1] {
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
	for i := 0; i < seedsFor(t, 10000); i++ {
		it, _ := ItemAt(2, "arith_word", i)
		parts := strings.Split(it.Prompt, "\n\n")
		own, asides, said, steps := map[string]int{}, map[string]bool{}, map[string]bool{}, 0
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
			must(t, !said[s], "index %d: %q is said twice", i, s)
			said[s] = true
			if !aside.MatchString(s) && !strings.Contains(s, " starts with ") {
				steps++
			}
			if m := aside.FindStringSubmatch(s); m != nil {
				must(t, !asides[m[1]+digits.ReplaceAllString(m[2], "")], "index %d: %q contradicts an earlier sentence", i, s)
				asides[m[1]+digits.ReplaceAllString(m[2], "")] = true
			}
			for n, v := range own {
				must(t, v >= 0 && v <= 10000, "index %d: %s has %d", i, n, v)
			}
		}
		must(t, len(asides) == []int{0, 2, 3, 4}[it.Difficulty-1], "index %d: %d irrelevant numbers", i, len(asides))
		must(t, steps == 2+3*it.Difficulty && len(own) == min(it.Difficulty+1, 3) && !strings.Contains(it.Prompt, "their"), "index %d: %d steps, %d people", i, steps, len(own))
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
				y := regexp.MustCompile(`reached in (\d+)`).FindStringSubmatch(m[2])
				born := 0
				if x := find(`WHO was born in (\d+)`); x != nil {
					born = atoi(x[1])
				} else {
					x := find(`WHO was born (\d+) years (before|after) (\w+)`)
					other := regexp.MustCompile(`(?m)^(?:- )?` + x[3] + ` was born in (\d+)\.$`).FindStringSubmatch(factText)
					born = atoi(other[1]) + atoi(x[1])
					if x[2] == "before" {
						born = atoi(other[1]) - atoi(x[1])
					}
				}
				got[k] = atoi(y[1]) - born
			case "city":
				last := 0
				for _, x := range regexp.MustCompile(`(?m)^(?:- )?`+who+` moved to (\w+) in (\d+)\.$`).FindAllStringSubmatch(factText, -1) {
					must(t, atoi(x[2]) != last, "index %d: two moves in one year", i)
					if atoi(x[2]) > last {
						last, got[k] = atoi(x[2]), x[1]
					}
				}
			case "job":
				got[k] = find(`By trade, WHO works as an? (\w+)`)[1]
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
				x := find(`WHO has a manager called (\w+) \(department: (\w+)\)`)
				got[k] = map[string]string{"name": x[1], "department": x[2]}
			case "has_car":
				got[k] = find(`WHO bought a car (.*)`)[1] == "and still has it"
			default:
				t.Fatalf("index %d: unknown key %s", i, k)
			}
		}
		b, _ := json.Marshal(got)
		must(t, len(got) == []int{4, 6, 8, 10}[it.Difficulty-1], "index %d: %d keys", i, len(got))
		must(t, !regexp.MustCompile(`\ba [aeiou]`).MatchString(it.Prompt), "index %d: wrong article", i)
		if !GradeAt(2, 0, it, "Final answer: "+string(b)) {
			t.Fatalf("index %d: solver %s, key %s\n%s", i, b, it.Answer, it.Prompt)
		}
	}
}

func TestV2GenerationAndGrading(t *testing.T) {
	for fam := range generatorsV2 {
		n := seedsFor(t, 3000)
		if fam == "doc_qa" || fam == "logic_grid" || fam == "trace" {
			n = seedsFor(t, 400)
		}
		for i := 0; i < n; i++ {
			it, _ := ItemAt(2, fam, i)
			again, _ := ItemAt(2, fam, i)
			if it.Prompt != again.Prompt || it.Answer != again.Answer || (fam != "doc_qa" && it.Difficulty != DifficultyFor(i)) || it.MaxTokens < 256 {
				t.Fatalf("%s/%d: not deterministic, or budget %d", fam, i, it.MaxTokens)
			}
			if !GradeAt(2, 0, it, reference(it)) {
				t.Fatalf("%s/%d: reference rejected: %q for %q\n%s", fam, i, reference(it), it.Answer, it.Prompt)
			}
			// Two weak rules can accept any text, so constraints has no generic wrong reply.
			if (fam != "constraints" && fam != "minutes" && GradeAt(2, 0, it, wrong(it))) || GradeAt(2, 0, it, "") {
				t.Fatalf("%s/%d: wrong reply accepted", fam, i)
			}
		}
	}
}

func TestConstraintsV2Checks(t *testing.T) {
	for _, c := range []struct {
		rules, reply string
		want         bool
	}{
		{"max_words:4", "one two-three four five", true}, // 4 words between spaces, 5 words of letters
		{"max_words:4", "one two three four five", false},
		{"words_range:3-4", "one two", false},
		{"words_range:3-4", "one two three", true},
		{"words_range:3-4", "one two three four five", false},
		{"word_exact:echo:2", "Echo and echo, not echoes.", true},
		{"word_exact:echo:2", "echo echoes", false},
		{"word_exact:echo:2", "echo echo echo", false},
		{"title", "**<<Night>>**\ntext", true},
		{"title", "text <<Night>>", false},
		{"title", "<<>> text", false},
	} {
		if got := GradeAt(2, 0, Item{Family: "constraints", Answer: c.rules}, c.reply); got != c.want {
			t.Errorf("%s: %q = %v", c.rules, c.reply, got)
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
		{"calendar", "3", "3 days (2026-02-08 − 2026-02-05)", true},
		{"calendar", "3", "4 days (not 3)", false},
		{"calendar", "3", "(3)", false},
		{"strings", "bridge dragon", "bridge, dragon", true},
		{"strings", "bridge dragon", "dragon, bridge", false},
		{"strings", "nar", "n, a, r", false},
		{"json_fill", `{"department":"sales","zip":"12"}`, `{"zip":"12","department":"Sales"}`, true},
		{"json_fill", `{"department":"sales","zip":"12"}`, `{"zip":"12","department":"sales department"}`, false},
		{"json_fill", `{"department":"sales","zip":"12"}`, `{"zip":12,"department":"sales"}`, false},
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
		{"doc_qa", "AB-1234", "badge AB-1234", true},
		{"doc_qa", "AB-1234", "AB-1235", false},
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

func TestAnswerFinished(t *testing.T) {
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
		{"doc_qa", "Final answer:\n```\nAB-1", false},
		{"trace", "Final answer:\n4\n[1, 2", false},
		{"trace", "Final answer: 4 | [1, 2]", true},
		{"json_fill", "Final answer:\n{\"a\": 1,\n", false},
		{"json_fill", "Final answer: {\"a\": 1}", true},
		{"minutes", "The budget is 59,500 euros.\n", false},
		{"constraints", "a text\n", false},
	} {
		if got := AnswerFinished(c.fam, c.out); got != c.want {
			t.Errorf("AnswerFinished(%s, %q) = %v", c.fam, c.out, got)
		}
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
		rs := full(2, 40)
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
		{"complete", 2, full(2, 40), true},
		{"two errors in two families", 2, set(38, 38), true},
		{"three errors in one family", 2, set(37), false},
		{"five errors in total", 2, set(38, 38, 39), false},
		{"eight items is a 1.x rule", 2, full(2, 8), false},
		{"family missing", 2, full(2, 40)[1:], false},
		{"the families of the other major", 2, full(1, 40), false},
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

func TestScoreInterval(t *testing.T) {
	m, lo, hi := MacroAverage(tally(grades(2, 40, func(_ string, i int) bool { return i%4 != 0 })))
	// 360 items at 75%: the standard error is 2.3 points, so the interval is about ±4.5. The old band was ±13.
	if m != 0.75 || hi-lo < 0.08 || hi-lo > 0.10 || lo >= m || hi <= m {
		t.Errorf("score %v [%v, %v]", m, lo, hi)
	}
	m, lo, hi = MacroAverage(tally(grades(2, 40, func(string, int) bool { return true })))
	if m != 1 || hi != 1 || lo > 0.995 || lo < 0.97 {
		t.Errorf("perfect score [%v, %v]", lo, hi)
	}
	if m, lo, hi := MacroAverage(nil); m != 0 || lo != 0 || hi != 1 {
		t.Error("empty score")
	}
}

func TestComparePaired(t *testing.T) {
	all := FixedPerFamily * len(Names(2))
	one := func(r RunGrades) []RunGrades { return []RunGrades{r} }
	base := grades(2, 40, func(_ string, i int) bool { return i%3 != 0 })
	same, err := ComparePaired(one(base), one(base))
	if err != nil || same.Diff != 0 || same.Items != all || same.Verdict != VerdictNoDifference || same.Hi <= 0 || same.Hi > 0.02 || same.Lo != -same.Hi {
		t.Errorf("identical runs: %+v %v", same, err)
	}
	worse := grades(2, 40, func(_ string, i int) bool { return i%3 != 0 && i%8 != 1 })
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
	// Two complete runs that miss different items still get a verdict; more missing items do not.
	if p, _ := ComparePaired(one(base.with("trace", 2, "-")), one(base)); p.Items != all-2 || p.Verdict != VerdictNoDifference {
		t.Errorf("two missing items: %+v", p)
	}
	if p, _ := ComparePaired(one(base.with("trace", 5, "-")), one(base)); p.Items != all-5 || p.Verdict != VerdictNotEnoughData {
		t.Errorf("five missing items: %+v", p)
	}
	v1 := grades(1, 40, func(string, int) bool { return true })
	for _, pair := range [][2][]RunGrades{{one(base), one(v1)}, {{base, v1}, one(base)}} {
		if _, err := ComparePaired(pair[0], pair[1]); err != ErrSuiteMajor {
			t.Errorf("majors compared: %v", err)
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
	a := grades(2, 40, func(string, int) bool { return r.Chance(75) })
	v1 := grades(1, 12, func(string, int) bool { return r.Chance(60) })
	near, far := flip(a, 4), flip(a, 30)
	vs := []scoreVector{
		{Name: "identical runs", A: []RunGrades{a}, B: []RunGrades{a}},
		{Name: "a few items differ", A: []RunGrades{a}, B: []RunGrades{near}},
		{Name: "many items differ", A: []RunGrades{a}, B: []RunGrades{far}},
		{Name: "two runs against one", A: []RunGrades{a, near}, B: []RunGrades{far}},
		{Name: "one harness error", A: []RunGrades{a.with("trace", 1, "-")}, B: []RunGrades{a}},
		{Name: "too many errors", A: []RunGrades{a.with("doc_qa", 10, "-")}, B: []RunGrades{a}},
		{Name: "perfect run", A: []RunGrades{grades(2, 40, func(string, int) bool { return true })}, B: []RunGrades{a}},
		{Name: "suite 1 pair", A: []RunGrades{v1}, B: []RunGrades{flip(v1, 10)}},
		{Name: "different suite majors", A: []RunGrades{a}, B: []RunGrades{v1}},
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

// TestGoldenV2 pins every fixed major 2 item by hash. A change here after release needs a new suite MAJOR.
func TestGoldenV2(t *testing.T) {
	var sb strings.Builder
	for _, fam := range Names(2) {
		for _, it := range Items(2, fam, FixedPerFamily) {
			h := sha256.Sum256([]byte(it.Prompt + "\x00" + it.Answer + "\x00" + strconv.Itoa(it.MaxTokens)))
			fmt.Fprintf(&sb, "%s %d %s", fam, it.Index, hex.EncodeToString(h[:12]))
			if fam == "doc_qa" { // the document itself is too long for this file
				_, q, _ := strings.Cut(it.Prompt, docTail)
				fmt.Fprintf(&sb, " %s -> %s", strings.TrimSuffix(q, docAsk), it.Answer)
			}
			sb.WriteByte('\n')
		}
	}
	checkFile(t, "testdata/golden_v2.txt", []byte(sb.String()))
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

// A model that counts an irrelevant number, or does two neighbouring steps in the wrong order, gets another answer.
func TestArithV2SlipsMatter(t *testing.T) {
	aside := regexp.MustCompile(`^(\w+) (?:also owns|is) (\d+)`)
	question := regexp.MustCompile(`does (\w+) have(?: than (\w+))?`)
	solve := func(said []string, ask string) (n int, ok bool) {
		defer func() { ok = recover() == nil && ok }() // a step that cannot happen, such as half of an odd count
		own := map[string]int{}
		for _, s := range said {
			for _, r := range arithRules {
				if m := r.re.FindStringSubmatch(s); m != nil {
					r.f(m, own)
				}
			}
		}
		m := question.FindStringSubmatch(ask)
		if m == nil {
			for _, v := range own {
				n += v
			}
			return n, true
		}
		return own[m[1]] - own[m[2]], true
	}
	for i := 0; i < seedsFor(t, 3000); i++ {
		it, _ := ItemAt(2, "arith_word", i)
		parts := strings.Split(it.Prompt, "\n\n")
		var steps []string
		misled := it.Difficulty == 1
		all := strings.Split(strings.TrimSuffix(parts[0], "."), ". ")
		differs := func(said []string) bool {
			n, ok := solve(said, parts[1])
			return !ok || strconv.Itoa(n) != it.Answer
		}
		for k, s := range all {
			m := aside.FindStringSubmatch(s)
			if m == nil {
				steps = append(steps, s)
				continue
			}
			counted := slices.Clone(all)
			counted[k] = m[1] + " buys " + m[2] + " more things"
			misled = misled || differs(counted)
		}
		ordered := 0
		for k := min(it.Difficulty+1, 3) + 1; k < len(steps); k++ {
			swapped := slices.Clone(steps)
			swapped[k-1], swapped[k] = swapped[k], swapped[k-1]
			if differs(swapped) {
				ordered++
			}
		}
		must(t, misled && ordered > it.Difficulty, "index %d: irrelevant numbers matter: %v, the order matters in %d places\n%s", i, misled, ordered, it.Prompt)
	}
}
