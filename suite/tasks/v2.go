package tasks

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// Suite major 2 generators and answer matching (BENCHMARK_SPEC §8.1). The major 1 generators are frozen: the
// server still needs them to regrade stored runs.

// ---------- answer matching ----------

var (
	v2TagRE     = regexp.MustCompile(`^<([A-Za-z0-9_ ,.-]+)>$`)
	v2TagPairRE = regexp.MustCompile(`^<[A-Za-z]+>(.*?)(?:</[A-Za-z]+>)?$`)
	v2BoxedRE   = regexp.MustCompile(`^\\(?:boxed|text|mathrm)\{(.*)\}$`)
	v2UnitRE    = regexp.MustCompile(`^([-+]?[0-9][0-9,]*)\s+[a-z ]+$`)
)

// unwrapAnswer removes decoration that a reply may put around a correct value: the angle brackets of the
// `<answer>` placeholder, a tag pair, TeX math delimiters and \boxed{}. It never changes the value itself.
func unwrapAnswer(s string) string {
	for {
		t := cleanAnswer(s)
		for _, d := range [][2]string{{"$", "$"}, {`\(`, `\)`}, {`\[`, `\]`}} {
			if len(t) > len(d[0])+len(d[1]) && strings.HasPrefix(t, d[0]) && strings.HasSuffix(t, d[1]) {
				t = t[len(d[0]) : len(t)-len(d[1])]
			}
		}
		if m := v2BoxedRE.FindStringSubmatch(t); m != nil {
			t = m[1]
		} else if m := v2TagRE.FindStringSubmatch(t); m != nil {
			t = m[1]
		} else if m := v2TagPairRE.FindStringSubmatch(t); m != nil && m[1] != "" {
			t = m[1]
		}
		if t == s {
			return t
		}
		s = t
	}
}

// v2NoteRE is a remark in brackets after an answer: "3 days (2026-02-08 - 2026-02-05)".
var v2NoteRE = regexp.MustCompile(`^([^()]*[^()\s])\s*\([^()]*\)$`)

// foldJSON lower-cases every string value, so "Sales" equals "sales".
func foldJSON(v any) any {
	switch x := v.(type) {
	case string:
		return strings.ToLower(x)
	case []any:
		out := make([]any, len(x))
		for i := range x {
			out[i] = foldJSON(x[i])
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, e := range x {
			out[k] = foldJSON(e)
		}
		return out
	}
	return v
}

// gradeV2 is the major 2 grader. It differs from major 1 only in tolerated decoration (a unit after a number, a
// remark in brackets, commas between sorted words, letter case in JSON values, how words are counted); a different
// value is always wrong.
func gradeV2(item Item, output string) bool {
	switch item.Family {
	case "constraints":
		return gradeConstraintsV2(item, output)
	case "json_fill":
		want, ok := firstJSONObject(item.Answer)
		got, ok2 := jsonReply(output)
		return ok && ok2 && jsonEqual(foldJSON(want), foldJSON(got))
	}
	got, ok := ExtractFinal(output)
	if !ok {
		return false
	}
	got = unwrapAnswer(got)
	if got == "" {
		return false
	}
	switch item.Family {
	case "trace":
		return normalizeTrace(got) == normalizeTrace(item.Answer)
	case "kv_retrieve":
		g, w := splitCodes(got), splitCodes(item.Answer)
		if len(g) != len(w) {
			return false
		}
		for i := range g {
			if g[i] != w[i] {
				return false
			}
		}
		return true
	}
	want := Normalize(item.Answer)
	if m := v2NoteRE.FindStringSubmatch(got); m != nil {
		got = cleanAnswer(m[1])
	}
	if item.Family == "strings" && strings.Contains(want, " ") { // a word list
		got = strings.ReplaceAll(got, ",", " ")
	}
	if Normalize(got) == want {
		return true
	}
	if _, isNum := normNumber(want); isNum {
		if m := v2UnitRE.FindStringSubmatch(NormalizeText(got)); m != nil {
			return Normalize(m[1]) == want
		}
	}
	return false
}

// ---------- trace ----------

// traceShape bounds one difficulty of the major 2 programs: statements at the top level, executed statements without
// the initial values and the prints (each loop round counts as one), and program lines.
type traceShape struct {
	top, steps [2]int
	lines      int
}

// The number of executed statements decides how hard a program is. In public suite 1 runs a 35B model solved 9 of 10
// programs of up to 30 statements and almost none above 70, and most of the failures there were replies cut off by the
// token limit, not wrong values. Major 1 programs ran 12 to 259.
var traceShapes = [4]traceShape{
	{top: [2]int{2, 4}, steps: [2]int{3, 5}, lines: 14},
	{top: [2]int{3, 6}, steps: [2]int{7, 10}, lines: 18},
	{top: [2]int{3, 7}, steps: [2]int{12, 20}, lines: 24},
	{top: [2]int{4, 9}, steps: [2]int{24, 44}, lines: 32},
}

const (
	traceTries  = 20000
	traceMaxVal = 999 // larger numbers test long multiplication, not tracing
	traceMaxLen = 10  // elements of a printed list
)

// traceSmall reports whether every printed value is easy to write down.
func traceSmall(e *env) bool {
	for _, v := range e.vars {
		if v > traceMaxVal || v < -traceMaxVal {
			return false
		}
	}
	for _, l := range e.lists {
		if len(l) > traceMaxLen {
			return false
		}
		for _, v := range l {
			if v > traceMaxVal || v < -traceMaxVal {
				return false
			}
		}
	}
	return true
}

// GenerateV2 draws programs until one has the size of its difficulty. The first variable and the list, which are
// printed, must differ from their initial values.
func (traceFamily) GenerateV2(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	shape := traceShapes[d-1]
	g := &tgen{r: r, d: d, ints: []string{"a", "b"}, lists: []string{"xs"}}
	if d >= 3 {
		g.ints = append(g.ints, "c")
	}
	nInit := len(g.ints) + 3*len(g.lists)
	for try := 0; try < traceTries; try++ {
		var prog []stmt
		for _, v := range g.ints {
			prog = append(prog, stmt{k: "assign", name: v, e: &expr{k: 'n', n: int64(r.Range(0, 9))}})
		}
		for i := 0; i < 3; i++ {
			prog = append(prog, stmt{k: "append", name: "xs", e: &expr{k: 'n', n: int64(r.Range(0, 9))}})
		}
		prog = append(prog, g.block(r.Range(shape.top[0], shape.top[1]), 0, 1, g.ints)...)
		prints := 1 + len(g.lists)
		prog = append(prog, stmt{k: "print", e: &expr{k: 'v', name: "a"}})
		if d >= 2 {
			prog = append(prog, stmt{k: "print", e: &expr{k: 'v', name: "b"}})
			prints++
		}
		prog = append(prog, stmt{k: "printlist", name: "xs"})
		e := &env{vars: map[string]int64{}, lists: map[string][]int64{}}
		if e.run(prog) != nil || !traceSmall(e) {
			continue
		}
		if n := e.stmts - nInit - prints; n < shape.steps[0] || n > shape.steps[1] {
			continue
		}
		var sb strings.Builder
		renderInit(&sb, prog, len(g.ints), len(g.lists))
		if strings.Count(sb.String(), "\n") > shape.lines {
			continue
		}
		start := []int64{prog[len(g.ints)].e.n, prog[len(g.ints)+1].e.n, prog[len(g.ints)+2].e.n}
		if e.vars["a"] == prog[0].e.n || fmtList(e.lists["xs"]) == fmtList(start) {
			continue
		}
		prompt := "What does the following Python program print?\n\n```python\n" + sb.String() + "```\n\n" +
			fmt.Sprintf("The program prints %d lines. Think step by step, then finish with `Final answer: <answer>` where <answer> is the printed lines in order, separated by ` | ` (for example `5 | [1, 2, 3]`).", len(e.out))
		return Item{Family: "trace", Difficulty: d, Prompt: prompt, Answer: strings.Join(e.out, " | "), MaxTokens: 1024}
	}
	// Not reached for any tested seed (TestTraceV2Shape); a fixed item keeps the function total.
	return Item{Family: "trace", Difficulty: d, Prompt: "What does the Python program `print(1)` print?\n\nFinish with `Final answer: <answer>`.", Answer: "1", MaxTokens: 1024}
}

// ---------- strings ----------

// GenerateV2 keeps the five kinds of major 1. Sorting and picking the nth word were right in over 90% of public suite 1
// answers, so their lists grow with the difficulty.
func (stringsFamily) GenerateV2(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	const oneWord = " Write the result as one word, without spaces or hyphens."
	var prompt, ans string
	switch r.Intn(5) {
	case 0:
		w := pseudoWord(r, 1+2*d)
		prompt = fmt.Sprintf("Reverse the string \"%s\" character by character (the last character becomes the first).", w) + oneWord
		ans = reverseString(w)
	case 1:
		w := pseudoWord(r, 1+d)
		k, dir, wrap, sign := r.Range(1, 25), "forward", "z to a", 1
		if r.Chance(50) {
			dir, wrap, sign = "backward", "a to z", -1
		}
		prompt = fmt.Sprintf("Apply a Caesar cipher to \"%s\", shifting every letter %s by %d positions in the alphabet (wrapping %s).", w, dir, k, wrap) + oneWord
		ans = caesar(w, sign*k)
	case 2:
		text := strings.Join(sentenceOf(r, 6+3*d), " ")
		letter := string("aeiortn"[r.Intn(7)])
		prompt = fmt.Sprintf("How many times does the letter \"%s\" appear in the following text?\n\n%s", letter, text)
		ans = strconv.Itoa(strings.Count(text, letter))
	case 3:
		words := append([]string(nil), strWords...)
		shuffle(r, words)
		words = words[:4+3*d]
		sorted := append([]string(nil), words...)
		sort.Strings(sorted)
		prompt = fmt.Sprintf("Sort these words in alphabetical order: %s.\nGive them separated by single spaces.", strings.Join(words, ", "))
		ans = strings.Join(sorted, " ")
	default:
		words := sentenceOf(r, 8*d)
		n := r.Range(1+len(words)/3, len(words))
		prompt = fmt.Sprintf("What is word number %d (counting from 1) in this sentence?\n\n%s", n, strings.Join(words, " "))
		ans = words[n-1]
	}
	return Item{Family: "strings", Difficulty: d, Prompt: prompt + "\n\nFinish with `Final answer: <answer>`.", Answer: ans, MaxTokens: 512}
}

// ---------- constraints ----------

// Only these rule groups need counting. In public suite 1 runs they (and "uppercase") caused every failure; the other
// groups were followed in 99-100% of cases.
var (
	cCountGroups = []string{"length", "structure", "freq"}
	cPlainGroups = []string{"case", "start", "forbid", "keyword", "end", "punct"}
)

// GenerateV2 uses 2 to 5 rules by difficulty (major 1: 2 or 3), of which 1, 1, 2 and 3 need counting. It never
// combines a title with a paragraph count, because the prompt does not say whether the title is a paragraph.
func (constraintsFamily) GenerateV2(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	counting, plain := append([]string(nil), cCountGroups...), append([]string(nil), cPlainGroups...)
	shuffle(r, counting)
	shuffle(r, plain)
	nc := []int{1, 1, 2, 3}[d-1]
	groups := append(counting[:nc:nc], plain[:1+d-nc]...)
	shuffle(r, groups)
	var rules []rule
	has := func(kind string) bool {
		for _, x := range rules {
			if x.kind == kind {
				return true
			}
		}
		return false
	}
	for _, g := range groups {
		coin := r.Chance(50)
		switch g {
		case "length":
			if d <= 2 {
				rules = append(rules, rule{"max_words", strconv.Itoa(pick(r, []int{30, 40, 50}))})
			} else {
				lo := pick(r, []int{30, 40, 50})
				rules = append(rules, rule{"words_range", fmt.Sprintf("%d-%d", lo, lo+10)})
			}
		case "case":
			rules = append(rules, rule{pick(r, []string{"lowercase", "uppercase"}), ""})
		case "structure":
			if coin || has("title") {
				rules = append(rules, rule{"bullets", strconv.Itoa(r.Range(2, 5))})
			} else {
				rules = append(rules, rule{"paragraphs", strconv.Itoa(r.Range(2, 4))})
			}
		case "start":
			if coin && !has("paragraphs") {
				rules = append(rules, rule{"title", ""})
			} else {
				rules = append(rules, rule{"start_with", pick(r, cStarts)})
			}
		case "forbid":
			rules = append(rules, rule{"forbidden", pick(r, cForbidden)})
		case "keyword":
			rules = append(rules, rule{"keyword", pick(r, cKeywords)})
		case "end":
			rules = append(rules, rule{"end_with", pick(r, cEnds)})
		case "punct":
			rules = append(rules, rule{"no_commas", ""})
		case "freq":
			rules = append(rules, rule{"word_exact", pick(r, cFreq) + ":" + strconv.Itoa(r.Range(2, 4))})
		}
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "Write a short text about %s. Follow ALL of these rules:\n", pick(r, cTopics))
	for i, ru := range rules {
		fmt.Fprintf(&sb, "%d. %s\n", i+1, describeV2(ru, has("title")))
	}
	sb.WriteString("\nOutput only the text itself, with no preamble and no explanation.")
	return Item{Family: "constraints", Difficulty: d, Prompt: sb.String(), Answer: encodeRules(rules), MaxTokens: 512}
}

// describeV2 words a rule so that nothing the checker looks at is left open.
func describeV2(r rule, title bool) string {
	total := "in total"
	if title {
		total = "in total, including the title"
	}
	switch r.kind {
	case "max_words":
		return fmt.Sprintf("Use at most %s words %s.", r.param, total)
	case "words_range":
		lo, hi, _ := strings.Cut(r.param, "-")
		return fmt.Sprintf("Use between %s and %s words %s.", lo, hi, total)
	case "word_exact":
		w, k, _ := strings.Cut(r.param, ":")
		return fmt.Sprintf("Use the exact word \"%s\" exactly %s times (other forms, such as \"%ss\", do not count).", w, k, w)
	case "end_with":
		return fmt.Sprintf("End the text with the phrase \"%s\" (a final period is allowed; the case rule, if any, also applies to it).", r.param)
	}
	return r.describe()
}

// gradeConstraintsV2 checks every rule. A word count is right when either usual way of counting is: "store-bought" is
// one word between spaces and two words of letters.
func gradeConstraintsV2(it Item, out string) bool {
	rules := decodeRules(it.Answer)
	if len(rules) == 0 || strings.TrimSpace(out) == "" {
		return false
	}
	spaced := 0
	for _, w := range strings.Fields(out) {
		if len(wordsOf(w)) > 0 {
			spaced++
		}
	}
	for _, r := range rules {
		ok := false
		switch r.kind {
		case "max_words":
			n, _ := strconv.Atoi(r.param)
			ok = spaced <= n || r.check(out)
		case "words_range":
			a, b, _ := strings.Cut(r.param, "-")
			lo, _ := strconv.Atoi(a)
			hi, _ := strconv.Atoi(b)
			n := len(wordsOf(out))
			ok = lo <= spaced && spaced <= hi || lo <= n && n <= hi
		case "word_exact":
			w, k, _ := strings.Cut(r.param, ":")
			n, _ := strconv.Atoi(k)
			ok = countWord(out, w) == n
		case "title": // at the start, as the rule says; major 1 accepts it anywhere
			ok = strings.HasPrefix(strings.TrimLeft(out, "#*_ \t\r\n"), "<<") && r.check(out)
		default:
			ok = r.check(out)
		}
		if !ok {
			return false
		}
	}
	return true
}

// ---------- arith_word ----------

// GenerateV2 keeps two or three people's counts at once. Difficulty adds steps (4, 6, 8, 10), transfers between
// people, steps that refer to another person's current count, and numbers that do not matter.
func (arithWord) GenerateV2(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	names := append([]string(nil), awNames...)
	shuffle(r, names)
	np := 2
	if d >= 3 {
		np = 3
	}
	names = names[:np]
	things := append([]string(nil), awItems...)
	shuffle(r, things)
	thing, other := things[0], things[1]
	cur := make([]int, np)
	var s []string
	for i := range names {
		cur[i] = r.Range(12, 90)
		s = append(s, fmt.Sprintf("%s starts with %d %s.", names[i], cur[i], thing))
	}
	told := map[int]bool{}
	const maxCount = 2000
	for step := 0; step < 2+2*d; {
		a := r.Intn(np)
		b := (a + 1 + r.Intn(np-1)) % np
		A, B := names[a], names[b]
		switch r.Intn(8) {
		case 0:
			k := r.Range(13, 97)
			cur[a] += k
			s = append(s, fmt.Sprintf("%s buys %d more %s.", A, k, thing))
		case 1:
			k := r.Range(7, 60)
			if k >= cur[a] {
				continue
			}
			cur[a] -= k
			s = append(s, fmt.Sprintf("%s loses %d %s.", A, k, thing))
		case 2:
			m, c := r.Range(3, 9), r.Range(4, 15)
			cur[a] += m * c
			s = append(s, fmt.Sprintf("%s receives %d bags with %d %s in each bag.", A, m, c, thing))
		case 3:
			if cur[a]*3 > maxCount {
				continue
			}
			m := r.Range(2, 3)
			cur[a] *= m
			s = append(s, fmt.Sprintf("%s's number of %s %s.", A, thing, []string{"doubles", "triples"}[m-2]))
		case 4:
			k := r.Range(5, 50)
			if k >= cur[a] {
				continue
			}
			cur[a] -= k
			cur[b] += k
			s = append(s, fmt.Sprintf("%s gives %d %s to %s.", A, k, thing, B))
		case 5:
			var divs []int
			for g := 2; g <= 5; g++ {
				if cur[a]%g == 0 && cur[a]/g >= 3 {
					divs = append(divs, g)
				}
			}
			if len(divs) == 0 {
				continue
			}
			g := pick(r, divs)
			k := cur[a] / g
			cur[a] -= k
			cur[b] += k
			s = append(s, fmt.Sprintf("%s gives exactly one %s of all their %s to %s.", A, []string{"half", "third", "quarter", "fifth"}[g-2], thing, B))
		case 6:
			if cur[a]+cur[b] > maxCount {
				continue
			}
			cur[a] += cur[b]
			s = append(s, fmt.Sprintf("%s buys as many %s as %s has at this moment.", A, thing, B))
		default:
			if cur[a]%2 != 0 || cur[a] < 8 {
				continue
			}
			cur[a] /= 2
			s = append(s, fmt.Sprintf("%s sells exactly half of their %s.", A, thing))
		}
		step++
		if d >= 2 && r.Chance(15*d-15) { // irrelevant numbers
			c, about := r.Intn(np), r.Intn(2)
			if !told[2*c+about] { // say each thing once per person, or the numbers contradict each other
				told[2*c+about] = true
				s = append(s, []string{
					fmt.Sprintf("%s also owns %d %s.", names[c], r.Range(5, 80), other),
					fmt.Sprintf("%s is %d years old.", names[c], r.Range(20, 70)),
				}[about])
			}
		}
	}
	var q string
	var ans int
	hi, lo := 0, 1
	if cur[1] > cur[0] {
		hi, lo = 1, 0
	}
	switch {
	case d >= 2 && r.Chance(40):
		names2 := strings.Join(names[:np-1], ", ") + " and " + names[np-1]
		q = fmt.Sprintf("How many %s do %s have in total at the end?", thing, names2)
		for _, c := range cur {
			ans += c
		}
	case d >= 2 && cur[hi] != cur[lo] && r.Chance(50):
		q = fmt.Sprintf("At the end, how many more %s does %s have than %s?", thing, names[hi], names[lo])
		ans = cur[hi] - cur[lo]
	default:
		c := r.Intn(np)
		q = fmt.Sprintf("How many %s does %s have at the end?", thing, names[c])
		ans = cur[c]
	}
	prompt := strings.Join(s, " ") + "\n\n" + q + "\n\nThink step by step, then finish with `Final answer: <number>` (an integer, digits only)."
	return Item{Family: "arith_word", Difficulty: d, Prompt: prompt, Answer: strconv.Itoa(ans), MaxTokens: 1024}
}

// ---------- kv_retrieve ----------

// KVTargetTokensV2 maps difficulty 1..4 to the approximate document size (chars/4). The largest item, its reply
// and one retry fit a 16,384-token context; major 1's largest item did not.
func KVTargetTokensV2(d int) int { return []int{2048, 4096, 8192, 12288}[clampDiff(d)-1] }

// GenerateV2 asks for 3 to 5 codes. Every requested key has three look-alike keys that differ only in the number,
// and from difficulty 2 one or two requested codes are corrected later in the document.
func (kvRetrieve) GenerateV2(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	target := KVTargetTokensV2(d) * 4
	npairs := KVTargetTokensV2(d) / 128
	if npairs < 24 {
		npairs = 24
	}
	nq := []int{3, 3, 4, 5}[d-1]
	nfix := []int{0, 1, 1, 2}[d-1]
	type pair struct{ key, val string }
	seen := map[string]bool{}
	seenVal := map[string]bool{}
	code := func() string {
		for {
			v := []byte{'a' + byte(r.Intn(26))}
			for i := 0; i < 4; i++ {
				v = append(v, b36[r.Intn(36)])
			}
			v = append(v, 'a'+byte(r.Intn(26)))
			if !seenVal[string(v)] {
				seenVal[string(v)] = true
				return string(v)
			}
		}
	}
	var pairs []pair
	add := func(k string) bool {
		if seen[k] {
			return false
		}
		seen[k] = true
		pairs = append(pairs, pair{k, code()})
		return true
	}
	// pairs[0], pairs[4], pairs[8], ... are the requested keys, each followed by its look-alikes.
	for len(pairs) < nq*4 {
		stem := pick(r, kvAdj) + "-" + pick(r, kvNoun)
		if seen[stem] {
			continue
		}
		seen[stem] = true
		n := []int{r.Range(1, 9), r.Range(0, 9), r.Range(0, 9)}
		num := func(x []int) string { return fmt.Sprintf("%s-%d%d%d", stem, x[0], x[1], x[2]) }
		add(num(n))
		for pos := 0; pos < 3; pos++ { // change one digit each time
			x := append([]int(nil), n...)
			if pos == 0 {
				x[0] = 1 + (n[0]-1+r.Range(1, 8))%9
			} else {
				x[pos] = (n[pos] + r.Range(1, 9)) % 10
			}
			add(num(x))
		}
	}
	for len(pairs) < npairs {
		add(fmt.Sprintf("%s-%s-%d", pick(r, kvAdj), pick(r, kvNoun), r.Range(100, 999)))
	}
	var filler []string
	chars := 0
	for chars < target-(npairs+nfix)*48 {
		n := r.Range(9, 18)
		w := make([]string, n)
		for i := range w {
			w[i] = pick(r, kvWords)
		}
		s := strings.ToUpper(w[0][:1]) + strings.Join(w, " ")[1:] + "."
		filler = append(filler, s)
		chars += len(s) + 1
	}
	// Lay the sentences out, then put each correction somewhere after the sentence it corrects.
	total := len(filler) + npairs
	slots := make([]int, total)
	for i := range slots {
		slots[i] = i
	}
	shuffle(r, slots)
	text := make([]string, total)
	slotOf := make([]int, npairs)
	for i := 0; i < npairs; i++ {
		slotOf[i] = slots[i]
		text[slots[i]] = fmt.Sprintf("The access code for %s is %s.", pairs[i].key, pairs[i].val)
	}
	fi := 0
	for i := range text {
		if text[i] == "" {
			text[i] = filler[fi]
			fi++
		}
	}
	fixAfter := map[int][]string{} // slot -> corrections placed after it
	for i := 0; i < nfix; i++ {
		p := i * 4
		pairs[p].val = code()
		at := r.Range(slotOf[p], total-1)
		fixAfter[at] = append(fixAfter[at], fmt.Sprintf("Correction: the access code for %s is now %s.", pairs[p].key, pairs[p].val))
	}
	var sb strings.Builder
	for i, t := range text {
		sb.WriteString(t)
		for _, c := range fixAfter[i] {
			sb.WriteString(" " + c)
		}
		if i%6 == 5 {
			sb.WriteString("\n\n")
		} else {
			sb.WriteByte(' ')
		}
	}
	q := make([]int, nq)
	for i := range q {
		q[i] = i * 4
	}
	shuffle(r, q)
	var keys, vals, ph []string
	for i, p := range q {
		keys, vals, ph = append(keys, pairs[p].key), append(vals, pairs[p].val), append(ph, fmt.Sprintf("<code%d>", i+1))
	}
	prompt := "Below is a long document. Scattered inside it are sentences of the form \"The access code for <key> is <value>.\" " +
		"Some codes are corrected later in the document; then the corrected code is the right one.\n\n--- DOCUMENT START ---\n" +
		strings.TrimSpace(sb.String()) + "\n--- DOCUMENT END ---\n\n" +
		fmt.Sprintf("What are the access codes for %s and %s? Finish with `Final answer: %s` listing the %d codes in that order, separated by commas.",
			strings.Join(keys[:nq-1], ", "), keys[nq-1], strings.Join(ph, ", "), nq)
	return Item{Family: "kv_retrieve", Difficulty: d, Prompt: prompt, Answer: strings.Join(vals, ", "), MaxTokens: 256}
}

// ---------- json_fill ----------

// GenerateV2 mixes facts about two people and asks for one of them. From difficulty 2 some values must be
// derived (age from a year of birth, the city from the latest of two moves, a sum of siblings, a sorted list) and one
// key has no fact and must be null. From difficulty 3 the year of birth follows from the other person's.
func (jsonFill) GenerateV2(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	people := append([]string(nil), jfFirst...)
	shuffle(r, people)
	name, rival := people[0], people[1]
	city, city2 := pick(r, jfCities), pick(r, jfCities)
	job, job2 := pick(r, jfJobs), pick(r, jfJobs)
	var fs []jfField
	fs = append(fs, jfField{"name", "string", jsonStr(name), ""})
	year := r.Range(2015, 2026)
	born := year - r.Range(19, 74)
	rivalBorn := year - r.Range(19, 74)
	for rivalBorn-born < 2 && born-rivalBorn < 2 {
		rivalBorn = year - r.Range(19, 74)
	}
	if d == 1 {
		fs = append(fs, jfField{"age", "integer", strconv.Itoa(year - born), fmt.Sprintf("%s is %d years old.", name, year-born)})
	} else {
		fact := fmt.Sprintf("%s was born in %d.", name, born)
		if d >= 3 { // two steps: the other person's year of birth is stated
			gap, side := rivalBorn-born, "before"
			if gap < 0 {
				gap, side = -gap, "after"
			}
			fact = fmt.Sprintf("%s was born %d years %s %s.", name, gap, side, rival)
		}
		fs = append(fs, jfField{"age", fmt.Sprintf("integer, the age reached in %d", year), strconv.Itoa(year - born), fact})
	}
	var moved []string
	if d == 1 {
		fs = append(fs, jfField{"city", "string", jsonStr(city), fmt.Sprintf("%s lives in %s.", name, city)})
	} else { // the latest move counts, wherever it stands in the list
		old := pick(r, jfCities)
		for old == city {
			old = pick(r, jfCities)
		}
		y := year - r.Range(1, 4)
		fs = append(fs, jfField{"city", fmt.Sprintf("string, the home city in %d", year), jsonStr(city), fmt.Sprintf("%s moved to %s in %d.", name, city, y)})
		moved = append(moved, fmt.Sprintf("%s moved to %s in %d.", name, old, y-r.Range(1, 9)))
	}
	fs = append(fs, jfField{"job", "string", jsonStr(job), fmt.Sprintf("By trade, %s works as a %s.", name, job)})
	facts := []string{
		fmt.Sprintf("%s lives in %s.", rival, city2),
		fmt.Sprintf("By trade, %s works as a %s.", rival, job2),
		fmt.Sprintf("%s was born in %d.", rival, rivalBorn),
	}
	facts = append(facts, moved...)
	if d >= 2 {
		langs := append([]string(nil), jfLangs...)
		shuffle(r, langs)
		n := 1 + d // 3..5
		l := append([]string(nil), langs[:n]...)
		srt := append([]string(nil), l...)
		sort.Strings(srt)
		q := make([]string, n)
		for i := range srt {
			q[i] = jsonStr(srt[i])
		}
		fs = append(fs, jfField{"languages", "array of strings, sorted alphabetically", "[" + strings.Join(q, ",") + "]",
			fmt.Sprintf("%s speaks %s and %s.", name, strings.Join(l[:n-1], ", "), l[n-1])})
		facts = append(facts, fmt.Sprintf("%s speaks %s and %s.", rival, langs[n%len(langs)], langs[(n+1)%len(langs)]))
		miss := pick(r, []string{"email", "phone", "nickname"})
		fs = append(fs, jfField{miss, "string, or null when the facts do not state it", "null", ""})
	}
	if d >= 3 {
		b, s := r.Range(2, 6), r.Range(2, 6)
		fs = append(fs, jfField{"siblings", "integer, brothers and sisters together", strconv.Itoa(b + s), fmt.Sprintf("%s has %d brothers and %d sisters.", name, b, s)})
		facts = append(facts, fmt.Sprintf("%s has %d brothers and %d sisters.", rival, r.Range(2, 6), r.Range(2, 6)))
		st := pick(r, []string{"Elm Street", "Mill Road", "Harbor Lane", "Pine Avenue"})
		no, zip := r.Range(1, 200), r.Range(10000, 99999)
		fs = append(fs, jfField{"address", "object with string fields \"street\" (number, then name) and \"zip\"",
			fmt.Sprintf(`{"street":%s,"zip":%s}`, jsonStr(strconv.Itoa(no)+" "+st), jsonStr(strconv.Itoa(zip))),
			fmt.Sprintf("The home address of %s is %d %s, postal code %d.", name, no, st, zip)})
	}
	if d >= 4 {
		boss := people[2]
		dept := pick(r, jfDepts)
		fs = append(fs, jfField{"manager", "object with string fields \"name\" and \"department\"",
			fmt.Sprintf(`{"department":%s,"name":%s}`, jsonStr(dept), jsonStr(boss)),
			fmt.Sprintf("%s has a manager called %s (department: %s).", name, boss, dept)})
		facts = append(facts, fmt.Sprintf("%s has a manager called %s (department: %s).", rival, people[3], pick(r, jfDepts)))
		sells := r.Chance(50)
		s := "bought a car and still has it"
		if sells {
			s = "bought a car but sold it again"
		}
		fs = append(fs, jfField{"has_car", "boolean", strconv.FormatBool(!sells), fmt.Sprintf("%s %s.", name, s)})
	}
	var parts, lines []string
	for _, f := range fs {
		parts = append(parts, jsonStr(f.key)+":"+f.json)
		lines = append(lines, fmt.Sprintf("- \"%s\": %s", f.key, f.typ))
		if f.fact != "" {
			facts = append(facts, f.fact)
		}
	}
	shuffle(r, facts)
	prompt := "Facts:\n- " + strings.Join(facts, "\n- ") + "\n\nFill in a JSON object about " + name + " with exactly these keys and types:\n" +
		strings.Join(lines, "\n") + "\n\nUse only the facts above and do not add other keys. Finish with `Final answer:` followed by the JSON object on a single line."
	return Item{Family: "json_fill", Difficulty: d, Prompt: prompt, Answer: "{" + strings.Join(parts, ",") + "}", MaxTokens: 512}
}

// ---------- logic_grid ----------

// solveV2 counts the solutions of a clue list over all placements of all three categories, up to limit. Unlike
// the major 1 solver it does not assume where any person lives.
func solveV2(n int, clues []clue, limit int) int {
	perms := permutations(n)
	var a assignment
	count := 0
	for _, p0 := range perms {
		copy(a[0][:], p0)
		for _, p1 := range perms {
			copy(a[1][:], p1)
		next:
			for _, p2 := range perms {
				copy(a[2][:], p2)
				for i := range clues {
					if !clues[i].holds(&a) {
						continue next
					}
				}
				if count++; count >= limit {
					return count
				}
			}
		}
	}
	return count
}

// GenerateV2 fixes the major 1 puzzles, whose solver knew the house order that the prompt never stated. Difficulty 1
// states the order of the people; from difficulty 2 the clues alone must fix it. 1..3 use three houses, 4 uses four.
func (logicGrid) GenerateV2(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	n := 3
	if d == 4 {
		n = 4
	}
	ti := []int{0, 1, 2, 3}
	shuffle(r, ti)
	themes := [3]*lgTheme{nil, &lgThemes[ti[0]], &lgThemes[ti[1]]}
	var vals [3][]string
	var sol assignment
	for c := 0; c < 3; c++ {
		src := lgNames
		if c > 0 {
			src = themes[c].values
		}
		vs := append([]string(nil), src...)
		shuffle(r, vs)
		vals[c] = vs[:n]
		perm := permutations(n)[r.Intn(len(permutations(n)))]
		copy(sol[c][:], perm)
	}
	var given []clue // stated outside the numbered clues
	if d == 1 {
		for v := 0; v < n; v++ {
			given = append(given, clue{kind: "pos", c1: 0, v1: v, k: int(sol[0][v])})
		}
	}
	var pool, posClues []clue
	for c1 := 0; c1 < 3; c1++ {
		for v1 := 0; v1 < n; v1++ {
			if d > 1 || c1 > 0 {
				posClues = append(posClues, clue{kind: "pos", c1: c1, v1: v1, k: int(sol[c1][v1])})
			}
			for c2 := 0; c2 < 3; c2++ {
				if c2 == c1 {
					continue
				}
				for v2 := 0; v2 < n; v2++ {
					for _, kind := range []string{"same", "left", "next", "notsame"} {
						if c1 > c2 && kind != "left" { // symmetric: keep one orientation
							continue
						}
						if c := (clue{kind: kind, c1: c1, v1: v1, c2: c2, v2: v2}); c.holds(&sol) {
							pool = append(pool, c)
						}
					}
				}
			}
		}
	}
	shuffle(r, pool)
	shuffle(r, posClues)
	queue := append(append([]clue(nil), pool...), posClues...)
	if d <= 2 {
		shuffle(r, queue) // direct placements appear among the relations; harder items use them only as a last resort
	}
	unique := func(cs []clue) bool { return solveV2(n, append(append([]clue(nil), given...), cs...), 2) == 1 }
	var clues []clue
	for _, c := range queue {
		clues = append(clues, c)
		if unique(clues) {
			break
		}
	}
	for i := 0; i < len(clues); { // drop redundant clues
		trial := append(append([]clue(nil), clues[:i]...), clues[i+1:]...)
		if unique(trial) {
			clues = trial
		} else {
			i++
		}
	}
	// Ask about something that no single statement gives away.
	type question struct{ c, house, v int }
	var qs, all []question
	for c := 0; c < 3; c++ {
		for v := 0; v < n; v++ {
			q := question{c, int(sol[c][v]), v}
			told := false
			for _, x := range append(append([]clue(nil), given...), clues...) {
				told = told || (x.kind == "pos" && x.c1 == c && x.v1 == v)
			}
			all = append(all, q)
			if !told {
				qs = append(qs, q)
			}
		}
	}
	if len(qs) == 0 {
		qs = all
	}
	q := pick(r, qs)
	desc := func(c, v int) string {
		if c == 0 {
			return vals[0][v]
		}
		return fmt.Sprintf(themes[c].phrase, vals[c][v])
	}
	capFirst := func(s string) string { return strings.ToUpper(s[:1]) + s[1:] }
	var sb strings.Builder
	fmt.Fprintf(&sb, "There are %d houses in a row, numbered 1 to %d from left to right. Exactly one person lives in each house. The people are %s (in no particular order). Each person has a different %s (%s) and a different %s (%s).\n",
		n, n, strings.Join(vals[0], ", "), themeNoun(ti[0]), strings.Join(vals[1], ", "), themeNoun(ti[1]), strings.Join(vals[2], ", "))
	if d == 1 {
		order := make([]string, n)
		for v := 0; v < n; v++ {
			order[sol[0][v]] = vals[0][v]
		}
		fmt.Fprintf(&sb, "From house 1 to house %d, the people are: %s.\n", n, strings.Join(order, ", "))
	}
	sb.WriteString("\nClues:\n")
	for i, c := range clues {
		var s string
		switch c.kind {
		case "pos":
			s = fmt.Sprintf("%s lives in house %d.", desc(c.c1, c.v1), c.k+1)
		case "same":
			s = fmt.Sprintf("%s is %s.", desc(c.c1, c.v1), desc(c.c2, c.v2))
		case "left":
			s = fmt.Sprintf("%s lives directly to the left of %s (in the next lower-numbered house).", desc(c.c1, c.v1), desc(c.c2, c.v2))
		case "next":
			s = fmt.Sprintf("%s lives right next to %s (on either side).", desc(c.c1, c.v1), desc(c.c2, c.v2))
		case "notsame":
			s = fmt.Sprintf("%s is not %s.", desc(c.c1, c.v1), desc(c.c2, c.v2))
		}
		fmt.Fprintf(&sb, "%d. %s\n", i+1, capFirst(s))
	}
	ask := "Who lives in house %d?"
	if q.c > 0 {
		ask = themes[q.c].question
	}
	sb.WriteString("\n" + fmt.Sprintf(ask, q.house+1) + " The clues determine a unique solution.\n\nThink step by step, then finish with `Final answer: <one word>`.")
	return Item{Family: "logic_grid", Difficulty: d, Prompt: sb.String(), Answer: strings.ToLower(vals[q.c][q.v]), MaxTokens: 1024}
}
