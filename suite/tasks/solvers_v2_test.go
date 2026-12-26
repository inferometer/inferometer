package tasks

import (
	"encoding/json"
	"fmt"
	"os/exec"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/inferometer/inferometer/suite/corpus"
)

// More solvers that read only the prompt text (arith_word, json_fill and logic_grid are in v2_test.go), and the
// properties each difficulty must have.

// traceSample is made once, because drawing a program that fits takes some 10 ms.
var traceSample = sync.OnceValue(func() []Item {
	n := 6000
	if testing.Short() {
		n = 300
	}
	return Items(2, "trace", n)
})

// The programs are run by a real Python: its // and % on negative numbers, its slices and its break are what the
// question is about. The second run has the mistake that the program is made for (traceMistakes), which must print something else.
var traceMistakes = [][2]string{
	{`break`, `pass`},                        // the loop goes on
	{`ys = xs\n`, "ys = xs[:]\n"},            // two names, one list
	{`step\(xs, `, `step(xs[:], `},           // the function changes its argument
	{`in xs\[:\]:`, `in xs:`},                // the loop goes over a copy
	{`u = s\[(\d):(\d)\]`, `u = s[$1:$2+1]`}, // a slice leaves out its end
	{`(?s)for k in ("\w+"):(.*)list\(d\.values\(\)\)`, `for k in $1:${2}[d[k] for k in dict.fromkeys("ab" + $1) if k in d]`}, // a key that was deleted comes back last
	{`if n <= \d`, `if n <= 0`},                             // where the recursion ends
	{`lambda j:`, `lambda j, i=i:`},                         // the lambda sees the last i
	{`key=lambda v: v % (\d)`, `key=lambda v: (v % $1, v)`}, // equal keys keep their order
	{`for i, v in enumerate\(xs, (\d)\) if (.*)\]`, `for i, v in enumerate([v for i, v in enumerate(xs, $1) if $2], $1)]`},
	{`\brow([,\]])`, `row[:]$1`}, // the same row more than once
}

func TestTraceV2InPython(t *testing.T) {
	its := traceSample()
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not installed")
	}
	code := regexp.MustCompile("(?s)```python\n(.*)```")
	var programs, answers []string
	for i := 0; i < seedsFor(t, len(its)); i++ {
		it := its[i]
		p := code.FindStringSubmatch(it.Prompt)[1]
		wrong := p
		for _, m := range traceMistakes {
			wrong = regexp.MustCompile(m[0]).ReplaceAllString(wrong, m[1])
		}
		must(t, (wrong != p) == (it.Difficulty != 2), "index %d: no mistake for this program\n%s", i, p)
		programs = append(programs, p, wrong)
		answers = append(answers, it.Answer)
	}
	in, _ := json.Marshal(programs)
	cmd := exec.Command(py, "-I", "-c", `
import sys, json, io, contextlib
out = []
for p in json.load(sys.stdin):
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        try:
            exec(p, {})
        except Exception as e:
            print(type(e))
    out.append(" | ".join(b.getvalue().splitlines()))
json.dump(out, sys.stdout)`)
	cmd.Stdin = strings.NewReader(string(in))
	b, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	if err := json.Unmarshal(b, &got); err != nil || len(got) != len(programs) {
		t.Fatalf("%d results, %v", len(got), err)
	}
	for i, want := range answers {
		must(t, got[2*i] == want, "index %d: Python prints %q, key %q\n%s", i, got[2*i], want, programs[2*i])
		must(t, got[2*i+1] != want || its[i].Difficulty == 2, "index %d: the usual mistake prints the same\n%s", i, programs[2*i])
	}
}

// Every program has the size and the parts its difficulty asks for, never the fixed fallback, and no printed line shows
// an initial value.
func TestTraceV2Shape(t *testing.T) {
	code := regexp.MustCompile("(?s)```python\n(.*)```")
	assign := regexp.MustCompile(`(?m)^(\w+) = (.*)$`)
	idle := regexp.MustCompile(`(?m)^\s*(a = a|b = b|c = c)$`)
	most := 0
	its := traceSample()
	for i := 0; i < seedsFor(t, len(its)); i++ {
		it := its[i]
		m := code.FindStringSubmatch(it.Prompt)
		must(t, m != nil, "index %d: fallback item", i)
		lines := strings.Count(m[1], "\n")
		for _, n := range regexp.MustCompile(`\d+`).FindAllString(it.Answer, -1) {
			most = max(most, atoi(n))
		}
		if it.Difficulty > len(traceShapes) {
			must(t, lines >= 8 && lines <= 22, "index %d: %d lines\n%s", i, lines, m[1])
			must(t, strings.Contains(it.Prompt, fmt.Sprintf("prints %d lines", strings.Count(m[1], "print("))) && strings.Count(it.Answer, " | ") == strings.Count(m[1], "print(")-1, "index %d: line count", i)
			continue
		}
		shape := traceShapes[it.Difficulty-1]
		must(t, lines <= shape.lines, "index %d: %d lines", i, lines)
		must(t, !idle.MatchString(m[1]), "index %d: a statement that does nothing\n%s", i, m[1])
		printed := strings.Split(it.Answer, " | ")
		must(t, strings.Contains(it.Prompt, fmt.Sprintf("prints %d lines", len(printed))), "index %d: line count", i)
		must(t, strings.Count(m[1], "print(") == len(printed) && len(printed) == 2+shape.lists, "index %d: prints", i)
		must(t, strings.Contains(m[1], "break") != shape.while && strings.Contains(m[1], "while") == shape.while && regexp.MustCompile(`//|%`).MatchString(m[1]), "index %d:\n%s", i, m[1])
		must(t, !shape.slice || strings.Contains(m[1], ":]") || regexp.MustCompile(`\[\d*:-?\d+\]`).MatchString(m[1]), "index %d: no slice\n%s", i, m[1])
		first := map[string]string{}
		for _, x := range assign.FindAllStringSubmatch(m[1], 3+shape.lists) {
			first[x[1]] = x[2]
		}
		for k, name := range []string{"a", "b", "xs", "ys"}[:len(printed)] {
			must(t, first[name] != "" && printed[k] != first[name], "index %d: %s did not change", i, name)
		}
		must(t, printed[0] != printed[1], "index %d: a line is printed twice", i)
	}
	must(t, most <= traceMaxVal, "a value of %d", most)
}

func TestStringsV2IndependentSolver(t *testing.T) {
	type solver struct {
		re *regexp.Regexp
		f  func(m []string) string
	}
	solvers := []solver{
		{regexp.MustCompile(`^Reverse the string "([a-z]+)"`), func(m []string) string {
			out := ""
			for _, c := range m[1] {
				out = string(c) + out
			}
			return out
		}},
		{regexp.MustCompile(`^Apply a Caesar cipher to "([a-z]+)", shifting every letter (forward|backward) by (\d+) `), func(m []string) string {
			const abc = "abcdefghijklmnopqrstuvwxyz"
			k := atoi(m[3])
			if m[2] == "backward" {
				k = 26 - k
			}
			out := ""
			for _, c := range m[1] {
				out += string((abc + abc)[strings.IndexRune(abc, c)+k])
			}
			return out
		}},
		{regexp.MustCompile(`^How many times does the letter "([a-z])" appear in the following text\?\n\n(.*)$`), func(m []string) string {
			return strconv.Itoa(len(strings.Split(m[2], m[1])) - 1)
		}},
		{regexp.MustCompile(`^Sort these words in alphabetical order: (.*)\.\nGive`), func(m []string) string {
			w := strings.Split(m[1], ", ")
			slices.Sort(w)
			return strings.Join(w, " ")
		}},
		{regexp.MustCompile(`^Copy this line exactly, character by character:\n\n(.*)$`), func(m []string) string { return m[1] }},
	}
	count := map[[2]int]int{} // difficulty, kind
	for i := 0; i < seedsFor(t, 10000); i++ {
		it, _ := ItemAt(2, "strings", i)
		ask := strings.TrimSuffix(it.Prompt, "\n\nFinish with `Final answer: <answer>`.")
		hits := 0
		for k, s := range solvers {
			if m := s.re.FindStringSubmatch(ask); m != nil {
				hits++
				must(t, s.f(m) == it.Answer, "index %d: solver %q, key %q", i, s.f(m), it.Answer)
				if i < FixedPerFamily {
					count[[2]int{it.Difficulty, k}]++
				}
				if k == 4 {
					must(t, utf8.RuneCountInString(it.Answer) == 20*it.Difficulty && !isASCII(it.Answer) && copied(it.Answer) == it.Answer && unwrapAnswer(it.Answer) == it.Answer, "index %d: line %q", i, it.Answer)
				}
			}
		}
		must(t, hits == 1, "index %d: %d kinds fit\n%s", i, hits, it.Prompt)
	}
	for d := 1; d <= 4; d++ {
		for k := range solvers {
			must(t, count[[2]int{d, k}] == 2, "difficulty %d has %d items of kind %d", d, count[[2]int{d, k}], k)
		}
	}
}

func TestCopiedLineForms(t *testing.T) {
	it := Item{Family: "strings", Answer: "žuñé 7340 강산가 βγ さか"}
	// The same line with every accent and Hangul syllable taken apart, as some engines write it (Unicode NFD).
	apart := "z\u030cun\u0303e\u0301 7340 \u1100\u1161\u11bc\u1109\u1161\u11ab\u1100\u1161 βγ さか"
	for reply, want := range map[string]bool{
		it.Answer: true, "`" + it.Answer + "`": true, "\"" + it.Answer + "\"": true, apart: true, "<" + it.Answer + ">": true, // the prompt shows `<answer>`
		"<" + it.Answer + ">x": false,
		"žune 7340 강산가 βγ さか":  false, "žuñé 7340 강산가 βγ さ": false, "Žuñé 7340 강산가 βγ さか": false, "žuñé7340 강산가 βγ さか": false,
	} {
		if got := GradeAt(2, 0, it, "Final answer: "+reply); got != want {
			t.Errorf("%q = %v", reply, got)
		}
	}
}

func TestCalendarV2IndependentSolver(t *testing.T) {
	// Days since 0000-03-01 by the civil calendar formula; no use of package time.
	days := func(s string) int {
		y, m, d := atoi(s[:4]), atoi(s[5:7]), atoi(s[8:])
		if m <= 2 {
			y, m = y-1, m+12
		}
		return 365*y + y/4 - y/100 + y/400 + (153*(m-3)+2)/5 + d - 1
	}
	names := []string{"Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Monday", "Tuesday"} // 0000-03-01 was a Wednesday
	date := func(n int) string {
		for y := n/366 - 1; ; y++ {
			for m := 1; m <= 12; m++ {
				for d := 1; d <= 31; d++ {
					s := fmt.Sprintf("%04d-%02d-%02d", y, m, d)
					if days(s) == n && isoValid(s) {
						return s
					}
				}
			}
		}
	}
	after := regexp.MustCompile(`^What date is (\d+) days (after|before) ([\d-]+)\?`)
	diff := regexp.MustCompile(`^How many days are there from ([\d-]+) to ([\d-]+) `)
	ahead := regexp.MustCompile(`^Today is (\w+), ([\d-]+)\. Which date is (\d+) working days later\?`)
	was := regexp.MustCompile(`^([\d-]+) was a (\w+)\. Which day of the week was ([\d-]+)\?`)
	count := map[string]int{}
	for i := 0; i < seedsFor(t, 2000); i++ {
		it, _ := ItemAt(2, "calendar", i)
		must(t, strings.HasSuffix(it.Prompt, stepByStep), "index %d: %s", i, it.Prompt)
		var got, kind string
		span := 0
		if m := after.FindStringSubmatch(it.Prompt); m != nil {
			kind, span = m[2], atoi(m[1])
			// dates are compared as day numbers, which is quick; the first ones also as text
			sign := map[string]int{"after": 1, "before": -1}[m[2]]
			must(t, days(it.Answer) == days(m[3])+sign*span && isoValid(it.Answer), "index %d: key %s\n%s", i, it.Answer, it.Prompt)
			if got = it.Answer; i < 20 {
				got = date(days(m[3]) + sign*span)
			}
		} else if m := diff.FindStringSubmatch(it.Prompt); m != nil {
			kind, span = "between", days(m[2])-days(m[1])
			got = strconv.Itoa(span)
		} else if m := ahead.FindStringSubmatch(it.Prompt); m != nil {
			kind = "ahead"
			from, n := days(m[2]), atoi(m[3])
			at := slices.Index(names, m[1])
			must(t, names[from%7] == m[1] && !strings.HasPrefix(m[1], "S"), "index %d: %s", i, it.Prompt)
			monday := (at + 2) % 7 // 0 for Monday
			span = n/5*7 + n%5     // whole weeks, then the rest, with a weekend in between if it passes Friday
			if monday+n%5 > 4 {
				span += 2
			}
			must(t, isoValid(it.Answer), "index %d: key %s", i, it.Answer)
			if got = "another date"; days(it.Answer) == from+span {
				got = it.Answer
			}
			year, feb := it.Answer[:4] > m[2][:4], false
			for _, y := range []string{m[2][:4], it.Answer[:4]} {
				leap := y + "-02-29"
				feb = feb || isoValid(leap) && m[2] < leap && leap <= it.Answer
			}
			w := [][2]int{{2, 15}, {16, 30}, {31, 45}, {50, 60}}[it.Difficulty-1]
			must(t, n >= w[0] && n <= w[1], "index %d: %d working days", i, n)
			must(t, it.Difficulty < 3 || it.Difficulty == 3 && (year || feb) || year && feb, "index %d: crosses a year: %v, February 29: %v", i, year, feb)
			span = []int{2, 31, 121, 401}[it.Difficulty-1] // has its own range
		} else if m := was.FindStringSubmatch(it.Prompt); m != nil {
			kind, span = "was", days(m[3])-days(m[1])
			must(t, names[days(m[1])%7] == m[2] && span%7 != 0 && m[1] < "2026" && m[3] < "2026", "index %d: %s", i, it.Prompt)
			got = names[days(m[3])%7]
			span = max(span, -span)
		} else {
			t.Fatalf("index %d: unknown question\n%s", i, it.Prompt)
		}
		must(t, got == it.Answer, "index %d: solver %s, key %s\n%s", i, got, it.Answer, it.Prompt)
		want := [][2]int{{2, 30}, {31, 120}, {121, 400}, {401, 2000}}[it.Difficulty-1]
		must(t, span >= want[0] && span <= want[1], "index %d: %d days at difficulty %d", i, span, it.Difficulty)
		if i < FixedPerFamily {
			count[fmt.Sprint(it.Difficulty, kind)]++
		}
	}
	for k, n := range count {
		must(t, n == 2 && len(count) == 20, "%d items of %s, %d groups", n, k, len(count))
	}
}

func isoValid(s string) bool { _, err := time.Parse("2006-01-02", s); return err == nil }

// The rules can be read back from the prompt, they have the number and mix of their difficulty, no two contradict each
// other (a reference text follows them all, TestV2GenerationAndGrading), and nothing is left open.
func TestConstraintsV2Rules(t *testing.T) {
	read := []struct {
		re   *regexp.Regexp
		kind string
	}{
		{regexp.MustCompile(`^Use at most (\d+) words in total`), "max_words"},
		{regexp.MustCompile(`^Use between (\d+) and (\d+) words in total`), "words_range"},
		{regexp.MustCompile(`^Use the exact word "(\w+)" exactly (\d) times \(other forms, such as "(?:echoes|sparks|stones|clouds)", do not count\)\.$`), "word_exact"},
		{regexp.MustCompile(`^Include exactly (\d) bullet points`), "bullets"},
		{regexp.MustCompile(`^Write exactly (\d) paragraphs`), "paragraphs"},
		{regexp.MustCompile(`^Write entirely in lowercase`), "lowercase"},
		{regexp.MustCompile(`^WRITE ENTIRELY IN UPPERCASE`), "uppercase"},
		{regexp.MustCompile(`^Do not use the word "(\w+)"`), "forbidden"},
		{regexp.MustCompile(`^Include the word "(\w+)"`), "keyword"},
		{regexp.MustCompile(`^End the text with the phrase "([a-z ]+)"`), "end_with"},
		{regexp.MustCompile(`^Do not use any commas`), "no_commas"},
		{regexp.MustCompile(`^Start with a title`), "title"},
		{regexp.MustCompile(`^Begin the text with the word "(\w+)"`), "start_with"},
	}
	seen := map[string]bool{}
	for i := 0; i < seedsFor(t, 5000); i++ {
		it, _ := ItemAt(2, "constraints", i)
		d := it.Difficulty
		var got []string
		p := map[string]string{}
		for _, line := range regexp.MustCompile(`(?m)^\d\. (.*)$`).FindAllStringSubmatch(it.Prompt, -1) {
			for _, r := range read {
				if m := r.re.FindStringSubmatch(line[1]); m != nil {
					p[r.kind] = strings.Join(m[1:], map[string]string{"words_range": "-"}[r.kind]+map[string]string{"word_exact": ":"}[r.kind])
					got = append(got, strings.TrimSuffix(r.kind+":"+p[r.kind], ":"))
				}
			}
		}
		must(t, strings.Join(got, ";") == it.Answer && len(p) == []int{2, 3, 4, 4}[d-1], "index %d: read %v, key %s\n%s", i, got, it.Answer, it.Prompt)
		has := func(kinds ...string) (n int) {
			for _, k := range kinds {
				if _, ok := p[k]; ok {
					n++
				}
			}
			return n
		}
		must(t, has("max_words", "words_range", "word_exact", "bullets", "paragraphs") == []int{1, 1, 2, 3}[d-1], "index %d: %s", i, it.Answer)
		must(t, has("max_words") == 0 || d == 1, "index %d: %s", i, it.Answer)
		must(t, has("words_range", "word_exact") == 0 || d > 1, "index %d: %s", i, it.Answer)
		must(t, has("bullets", "paragraphs") == 1 || d <= 2, "index %d: %s", i, it.Answer)
		must(t, has("uppercase") == 0 || d >= 3, "index %d: %s", i, it.Answer)
		must(t, has("title", "paragraphs") < 2, "index %d: %s", i, it.Answer)
		if w := p["words_range"]; w != "" {
			lo, hi, _ := strings.Cut(w, "-")
			must(t, atoi(hi)-atoi(lo) == []int{0, 20, 20, 20}[d-1], "index %d: %s", i, w)
		}
		if w := p["word_exact"]; w != "" {
			n := atoi(w[len(w)-1:])
			must(t, n >= 2 && n <= d, "index %d: %s", i, w)
		}
		if has("max_words", "words_range") > 0 {
			must(t, (has("title") > 0) == strings.Contains(it.Prompt, "including the title"), "index %d: does the title count?\n%s", i, it.Prompt)
		}
		if i < FixedPerFamily {
			slices.Sort(got)
			must(t, !seen[strings.Join(got, ";")], "index %d: the rules of an earlier item", i)
			seen[strings.Join(got, ";")] = true
		}
	}
}

func TestDocNamesAreNotInTheCorpus(t *testing.T) {
	prose := corpus.Text(corpus.KindProse)
	for _, n := range slices.Concat(docStems, docFirst, docLast, []string{"Archive note"}) {
		if regexp.MustCompile(`(?i)\b` + n + `\b`).MatchString(prose) {
			t.Errorf("%q is in the corpus", n)
		}
	}
}

var docNote = regexp.MustCompile(`(?m)^Archive note (\d+): (Correction: )?(.*)\.$`)

// readDoc answers a doc_qa prompt from its text. hops is the number of facts that the answer needs, fixed how many of
// them were replaced.
func readDoc(t *testing.T, i int, prompt string) (answer string, hops, fixed int) {
	doc, ask, ok := strings.Cut(prompt, "\n--- TEXT END ---\n\nQuestion: ")
	must(t, ok, "index %d: no question", i)
	ask, _, _ = strings.Cut(ask, "\n")
	facts := []struct {
		rel string
		re  *regexp.Regexp
	}{
		{"stored", regexp.MustCompile(`^The (.+) is (?:now )?stored in the (.+)$`)}, {"keeper", regexp.MustCompile(`^The (.+) is (?:now )?run by (.+)$`)},
		{"badge", regexp.MustCompile(`^(.+) carries badge (.+)$`)}, {"weight", regexp.MustCompile(`^The (.+) weighs (\d+) kilograms$`)},
	}
	know, was := map[string]string{}, map[string]string{}
	var items []string
	notes := docNote.FindAllStringSubmatch(doc, -1)
	must(t, len(notes) == 48 && strings.Count(doc, "Archive note") == 48, "index %d: %d notes", i, len(notes))
	for n, m := range notes {
		must(t, atoi(m[1]) == n+1, "index %d: note %s is number %d", i, m[1], n+1)
		hit := false
		for _, f := range facts {
			if x := f.re.FindStringSubmatch(m[3]); x != nil {
				k := f.rel + " " + x[1]
				must(t, !hit && (know[k] != "") == (m[2] != "") && was[k] == "" && know[k] != x[2], "index %d: %q", i, m[0])
				was[k], know[k], hit = know[k], x[2], true
				if f.rel == "weight" {
					items = append(items, x[1])
				}
			}
		}
		must(t, hit, "index %d: unknown note %q", i, m[0])
	}
	get := func(rel, key string) string {
		v := know[rel+" "+key]
		must(t, v != "", "index %d: nothing about %s %s", i, rel, key)
		hops++
		if was[rel+" "+key] != "" {
			fixed++
		}
		return v
	}
	for _, q := range []struct {
		re string
		f  func(x string) string
	}{
		{`^Which badge does the person who runs the place where the (.+) is stored carry\?$`, func(x string) string { return get("badge", get("keeper", get("stored", x))) }},
		{`^Which badge does the person who runs the (.+) carry\?$`, func(x string) string { return get("badge", get("keeper", x)) }},
		{`^Which badge does (\w+ \w+) carry\?$`, func(x string) string { return get("badge", x) }},
		{`^Where is the (.+) stored\?$`, func(x string) string { return "the " + get("stored", x) }},
		{`^How many kilograms does the (.+) weigh\?$`, func(x string) string { return get("weight", x) }},
		{`^Who runs the place where the (.+) is stored\?$`, func(x string) string { return get("keeper", get("stored", x)) }},
		{`^What is the total weight in kilograms of all items that are stored in the (.+)\?$`, func(x string) string {
			sum := 0
			for _, it := range items {
				if know["stored "+it] == x {
					get("stored", it)
					sum += atoi(get("weight", it))
				} else if was["stored "+it] == x {
					hops, fixed = hops+1, fixed+1 // must be left out
				}
			}
			return strconv.Itoa(sum)
		}},
	} {
		if m := regexp.MustCompile(q.re).FindStringSubmatch(ask); m != nil {
			return q.f(m[1]), hops, fixed
		}
	}
	t.Fatalf("index %d: unknown question %q", i, ask)
	return "", 0, 0
}

func TestDocQAIndependentSolver(t *testing.T) {
	kinds := map[string]int{}
	check := func(i int) {
		it, _ := ItemAt(2, "doc_qa", i)
		got, hops, fixed := readDoc(t, i, it.Prompt)
		must(t, got == it.Answer, "index %d: solver %q, key %q", i, got, it.Answer)
		ok := false
		switch it.Difficulty {
		case 1:
			ok = hops == 1
		case 2:
			ok = hops == 2 && fixed == 0
		case 3:
			ok = hops == 2 && fixed == 1 || hops == 3 && fixed == 0
		case 4:
			ok = hops == 3 && fixed > 0 || hops >= 4 && fixed > 0
		}
		must(t, ok, "index %d: %d facts, %d replaced at difficulty %d", i, hops, fixed, it.Difficulty)
		_, tokens := DocOf(i)
		if n := len(it.Prompt) / 4; n < tokens*95/100 || n > tokens*108/100+80 {
			t.Fatalf("index %d: about %d tokens, want about %d", i, n, tokens)
		}
		kinds[fmt.Sprint(it.Difficulty, hops)]++
	}
	for i := 0; i < seedsFor(t, 2000); i++ {
		check(i)
		check(SeededBase + i*7919%SeededSpan)
	}
	for _, k := range []string{"1 1", "2 2", "3 2", "3 3", "4 3", "4 5"} {
		if kinds[k] == 0 {
			t.Errorf("no question with difficulty and facts %s: %v", k, kinds)
		}
	}
}

// The ten questions of a document share everything up to the question, cover all difficulties and differ.
func TestDocQASharesItsDocument(t *testing.T) {
	its := Items(2, "doc_qa", FixedPerFamily)
	for doc := 0; doc < len(its)/docQuestions; doc++ {
		prefix, _, _ := strings.Cut(its[doc*docQuestions].Prompt, docTail)
		levels, asked := map[int]int{}, map[string]bool{}
		for i, it := range its[doc*docQuestions : (doc+1)*docQuestions] {
			q, ok := strings.CutPrefix(it.Prompt, prefix+docTail)
			must(t, ok && !asked[q], "document %d, question %d: another text, or asked before", doc, i)
			asked[q] = true
			levels[it.Difficulty]++
		}
		must(t, fmt.Sprint(levels) == "map[1:1 2:3 3:3 4:3]", "document %d has difficulties %v", doc, levels)
	}
}

// A second reader takes the final decisions from the transcript. A summary with any single outdated value must fail.
func TestMinutesIndependentReader(t *testing.T) {
	labels := map[string]string{"budget": "the budget", "units": "the number of units in the first order", "date": "the launch date", "vendor": "the vendor", "site": "the pilot site"}
	for i := 0; i < seedsFor(t, 800); i++ {
		it, _ := ItemAt(2, "minutes", i)
		talk, ask, _ := strings.Cut(it.Prompt, "\n\nWrite a summary of the decisions for project ")
		project, _, _ := strings.Cut(ask, " ")
		now, stale := map[string]string{}, map[string][]string{}
		lines := map[string]bool{}
		for _, ln := range strings.Split(talk, "\n")[2:] {
			_, s, ok := strings.Cut(ln, ": ")
			must(t, ok && !lines[s], "index %d: %q is no line, or said twice", i, ln)
			lines[s] = true
			if m := regexp.MustCompile(`^For ` + project + `, (\w+) owns the testing\. Agreed by all\.$`).FindStringSubmatch(s); m != nil {
				now["owner"] = m[1]
			}
			for k, l := range labels {
				for _, re := range []string{`^Decision for ` + project + `: ` + l + ` is (.+)\.$`, `^One change for ` + project + `: ` + l + ` is now (.+), not what we said before\.$`, `^I have to correct ` + l + ` for ` + project + `: it is (.+) now\.$`} {
					if m := regexp.MustCompile(re).FindStringSubmatch(s); m != nil {
						must(t, (now[k] == "") == strings.HasPrefix(s, "Decision"), "index %d: %q before the decision, or decided twice", i, s)
						if now[k] != "" {
							stale[k] = append(stale[k], now[k])
						}
						now[k] = m[1]
					}
				}
				for _, re := range []string{`^For ` + project + `, I propose (.+) for ` + l + `\.$`, `^On the other project, \w+: ` + l + ` is (.+)\.$`} {
					if m := regexp.MustCompile(re).FindStringSubmatch(s); m != nil {
						stale[k] = append(stale[k], m[1])
						if strings.HasPrefix(re, "^For") {
							must(t, strings.Contains(talk, "No. "+m[1]+" is rejected for "+project+"."), "index %d: %s was not rejected", i, m[1])
						}
					}
				}
			}
		}
		shape := minutesShapes[it.Difficulty-1]
		n := 0
		for k, v := range now {
			must(t, k == "owner" || strings.Contains(ask, labels[k]), "index %d: %s is decided but not asked for", i, k)
			for _, old := range stale[k] {
				must(t, old != v, "index %d: %s is final and outdated", i, v)
			}
		}
		for _, l := range stale {
			n += len(l)
		}
		want := shape.changed + shape.rejected + shape.other
		if it.Difficulty == 4 {
			want++ // one value changes twice
		}
		must(t, len(now) == shape.facts && n == want, "index %d: %d decisions, %d outdated values, want %d", i, len(now), n, want)
		summary := func(vals map[string]string) string {
			var parts []string
			for _, k := range []string{"budget", "units", "date", "vendor", "site", "owner"} {
				if vals[k] != "" {
					parts = append(parts, k+" "+vals[k])
				}
			}
			return project + ": " + strings.Join(parts, ", ")
		}
		must(t, GradeAt(2, 0, it, summary(now)) && GradeAt(2, 0, it, Reference(it)), "index %d: a right summary fails: %s\n%s", i, summary(now), it.Answer)
		for k, l := range stale {
			for _, old := range l {
				must(t, !GradeAt(2, 0, it, summary(now)+". Before: "+old), "index %d: %s passes", i, old)
				if now[k] != "" {
					right := now[k]
					now[k] = old
					must(t, !GradeAt(2, 0, it, summary(now)), "index %d: %s instead of %s passes", i, old, right)
					now[k] = right
				}
			}
		}
		for k, v := range now {
			now[k] = ""
			must(t, !GradeAt(2, 0, it, summary(now)), "index %d: a summary without %s passes", i, k)
			now[k] = v
		}
	}
}

func TestV2ItemsAreDistinct(t *testing.T) {
	seen := map[string]string{}
	for fam := range generatorsV2 {
		for _, it := range Items(2, fam, FixedPerFamily) {
			id := fmt.Sprint(fam, "/", it.Index)
			must(t, seen[it.Prompt] == "", "%s has the prompt of %s", id, seen[it.Prompt])
			seen[it.Prompt] = id
		}
	}
	for _, major := range []int{1, 2} {
		for _, f := range Names(major) {
			if _, ok := ItemAt(major, f, 0); !ok {
				t.Errorf("suite %d has no generator for %s", major, f)
			}
		}
	}
	for major, fam := range map[int]string{1: "doc_qa", 2: "kv_retrieve"} {
		if _, ok := ItemAt(major, fam, 0); ok || Items(major, fam, 3) != nil {
			t.Errorf("suite %d has %s", major, fam)
		}
	}
}
