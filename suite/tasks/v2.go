package tasks

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Suite major 2 generators (BENCHMARK_SPEC §8.1). The major 1 generators are frozen: the server still needs them to
// regrade stored runs. doc_qa and minutes have their own files; the grader is in grade_v2.go.

// generatorsV2 has one pure function of (seed, index) per family. The index gives the difficulty (DifficultyFor) and,
// for calendar and strings, the kind of question, so that every difficulty has the same mix.
var generatorsV2 = map[string]func(seed uint64, index int) Item{
	"trace":       traceV2,
	"arith_word":  arithV2,
	"doc_qa":      docQA,
	"constraints": constraintsV2,
	"json_fill":   jsonFillV2,
	"strings":     stringsV2,
	"calendar":    calendarV2,
	"logic_grid":  logicGridV2,
	"minutes":     minutesV2,
}

// maxTokensV2 is the reply limit of each family. There is no second attempt, so an item must be solvable within about
// 80% of it.
var maxTokensV2 = map[string]int{
	"trace": 2048, "logic_grid": 2048, "arith_word": 2048, "calendar": 2048, "strings": 1024, "doc_qa": 768,
	"json_fill": 1024, "constraints": 512, "minutes": 256,
}

// kindFor spreads the kinds of question evenly: with 5 kinds, every difficulty of the 40 fixed items has two of each.
func kindFor(index, kinds int) int { return index / 4 % kinds }

const stepByStep = "\n\nThink step by step, then finish with `Final answer: <answer>`."

// ---------- strings ----------

// copyScripts are the letters of the "copy this line" item. Letters that look like one of another script are left out
// (Cyrillic "о", Greek "ν"), and so are characters that look alike within one script.
var copyScripts = [][]rune{
	[]rune("abdefghkmnrstuwzáéíóúñüöçåžšřčğ"),
	[]rune("бвгджзиклмнптфцчшщыэюя"),
	[]rune("βγδεζηθλξπσφψω"),
	[]rune("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふほまみむめもやゆよらるれろわをん"),
	[]rune("가나다라마바사아자차카타파하강산물불길집문별꽃밤말손눈돈"),
	[]rune("23456789"),
}

// copyComposed turns letters written as base plus accent, and Hangul written as single jamo, into the letters above
// (Unicode NFC, for these letters only).
var copyComposed = sync.OnceValue(func() *strings.Replacer {
	var pairs []string
	const acute, tilde, diaeresis, cedilla, ring, caron, breve = "\u0301", "\u0303", "\u0308", "\u0327", "\u030a", "\u030c", "\u0306"
	for _, p := range []string{"áa" + acute, "ée" + acute, "íi" + acute, "óo" + acute, "úu" + acute, "ñn" + tilde, "üu" + diaeresis, "öo" + diaeresis,
		"çc" + cedilla, "åa" + ring, "žz" + caron, "šs" + caron, "řr" + caron, "čc" + caron, "ğg" + breve} {
		r := []rune(p)
		pairs = append(pairs, string(r[1:]), string(r[0]))
	}
	open := []string{} // syllables without a final consonant come last: they are a prefix of the others
	for _, c := range copyScripts[4] {
		n := c - 0xac00
		s := string([]rune{0x1100 + n/588, 0x1161 + n%588/28})
		if n%28 != 0 {
			pairs = append(pairs, s+string(0x11a7+n%28), string(c))
		} else {
			open = append(open, s, string(c))
		}
	}
	return strings.NewReplacer(append(pairs, open...)...)
})

// copied brings a copied line into the form of the generator: composed letters and single spaces.
func copied(s string) string { return copyComposed().Replace(strings.Join(strings.Fields(s), " ")) }

// copyLine is n characters long: groups of 3 to 6 characters of one script each, separated by spaces.
func copyLine(r *RNG, n int) string {
	order := []int{0, 1, 2, 3, 4, 5}
	shuffle(r, order)
	var line []rune
	for g := 0; len(line) < n; g++ {
		if g > 0 {
			line = append(line, ' ')
		}
		for k := r.Range(3, 6); k > 0; k-- {
			line = append(line, pick(r, copyScripts[order[g%len(order)]]))
		}
	}
	line = line[:n]
	if line[n-1] == ' ' {
		line[n-1] = pick(r, copyScripts[5])
	}
	return string(line)
}

// stringsV2 has five kinds: reverse, Caesar cipher, count a letter, sort words, copy a line.
func stringsV2(seed uint64, index int) Item {
	d := DifficultyFor(index)
	r := NewRNG(seed)
	const oneWord = " Write the result as one word, without spaces or hyphens."
	var prompt, ans string
	switch kindFor(index, 5) {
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
		ans = copyLine(r, 20*d)
		prompt = "Copy this line exactly, character by character:\n\n" + ans
	}
	return Item{Prompt: prompt + "\n\nFinish with `Final answer: <answer>`.", Answer: ans}
}

// ---------- calendar ----------

var (
	calendarSpans   = [4][2]int{{2, 30}, {31, 120}, {121, 400}, {401, 2000}}
	calendarWorking = [4][2]int{{2, 15}, {16, 30}, {31, 45}, {50, 60}} // working days
)

func weekend(t time.Time) bool { return t.Weekday() == time.Saturday || t.Weekday() == time.Sunday }

// calendarV2 has five kinds of date arithmetic: a date after or before another, the days between two dates, a date some
// working days ahead, and the weekday of a date. Where weekdays matter the prompt states that of the first date, so the
// question needs arithmetic and no memory. The span of a weekday question is never a whole number of weeks.
func calendarV2(seed uint64, index int) Item {
	r := NewRNG(seed)
	span := calendarSpans[DifficultyFor(index)-1]
	kind := kindFor(index, 5)
	years := 51
	if kind == 4 {
		years = 30 // both dates are in the past
	}
	base := time.Date(1990+r.Intn(years), time.Month(1+r.Intn(12)), 1+r.Intn(28), 0, 0, 0, 0, time.UTC)
	n := r.Range(span[0], span[1])
	for kind == 4 && n%7 == 0 {
		n = r.Range(span[0], span[1])
	}
	const gregorian = "Use the proleptic Gregorian calendar and give it as YYYY-MM-DD."
	const weekday = "Give the full English weekday name."
	var prompt, ans string
	switch kind {
	case 0:
		prompt = fmt.Sprintf("What date is %d days after %s? %s", n, isoDate(base), gregorian)
		ans = isoDate(base.AddDate(0, 0, n))
	case 1:
		prompt = fmt.Sprintf("What date is %d days before %s? %s", n, isoDate(base), gregorian)
		ans = isoDate(base.AddDate(0, 0, -n))
	case 2:
		prompt = fmt.Sprintf("How many days are there from %s to %s (the later date minus the earlier date)?", isoDate(base), isoDate(base.AddDate(0, 0, n)))
		ans = strconv.Itoa(n)
	case 3:
		// More days only make a model list more months, so the count ends at 60 and the difficulty is what lies between: from
		// 3 the end of a year or February 29, at 4 both.
		d := DifficultyFor(index)
		n = r.Range(calendarWorking[d-1][0], calendarWorking[d-1][1])
		var day time.Time
		for {
			for weekend(base) {
				base = base.AddDate(0, 0, 1)
			}
			day = base
			leapDay := false
			for left := n; left > 0; {
				if day = day.AddDate(0, 0, 1); !weekend(day) {
					left--
				}
				leapDay = leapDay || day.Month() == time.February && day.Day() == 29
			}
			newYear := day.Year() != base.Year()
			if d <= 2 || d == 3 && (newYear || leapDay) || newYear && leapDay {
				break
			}
			base = time.Date(1990+r.Intn(years), time.Month(1+r.Intn(12)), 1+r.Intn(28), 0, 0, 0, 0, time.UTC)
		}
		prompt = fmt.Sprintf("Today is %s, %s. Which date is %d working days later? Working days are Monday to Friday; there are no holidays. The first working day after today counts as 1. %s", base.Weekday(), isoDate(base), n, gregorian)
		ans = isoDate(day)
	default:
		if r.Chance(50) {
			n = -n
		}
		other := base.AddDate(0, 0, n)
		prompt = fmt.Sprintf("%s was a %s. Which day of the week was %s? %s", isoDate(base), base.Weekday(), isoDate(other), weekday)
		ans = other.Weekday().String()
	}
	return Item{Prompt: prompt + stepByStep, Answer: ans}
}

// ---------- constraints ----------

// constraintsV2 uses 2 to 4 rules by difficulty. Counting is what models fail at, so it rises in small steps:
//
//	1  one plain rule, and at most N words or a number of bullets or paragraphs
//	2  two plain rules, and one of: a word window 20 wide, a word used exactly twice, bullets, paragraphs
//	3  two plain rules, bullets or paragraphs, and one of: a window 20 wide, a word used 2-3 times
//	4  one plain rule, bullets or paragraphs, a word used 2-3 times, and a window 20 wide in a longer text
//
// Difficulty 4 had five rules with a window 10 wide at first. Each rule alone was met about every second time, so a 35B model met all of
// them once in ten texts and a 4B model never.
//
// Capital letters throughout are a hard rule for small models too, so they appear from difficulty 3. A title is never
// combined with paragraphs, because the prompt does not say whether the title is one.
func constraintsV2(seed uint64, index int) Item {
	d := DifficultyFor(index)
	r := NewRNG(seed)
	bullets, inParagraphs := rule{"bullets", strconv.Itoa(r.Range(2, 5))}, rule{"paragraphs", strconv.Itoa(r.Range(2, 4))}
	structure := pick(r, []rule{bullets, inParagraphs})
	lo := pick(r, []int{30, 40, 50})
	window := func(width int) rule { return rule{"words_range", fmt.Sprintf("%d-%d", lo, lo+width)} }
	uses := func(most int) rule { return rule{"word_exact", pick(r, cFreq) + ":" + strconv.Itoa(r.Range(2, most))} }
	groups := []string{"case", "start", "forbid", "keyword", "end", "punct"}
	var rules []rule
	switch d {
	case 1: // so few rules would often meet again by chance, so they go by index
		k := index / 4
		rules = []rule{[]rule{{"max_words", strconv.Itoa(lo)}, bullets, inParagraphs}[(k+k/6)%3]}
		groups = groups[k%6 : k%6+1]
	case 2:
		rules = []rule{pick(r, []rule{window(20), uses(2), structure})}
	case 3:
		rules = []rule{structure, pick(r, []rule{window(20), uses(3)})}
	default:
		lo += 20 // room for the paragraphs
		rules = []rule{structure, uses(3), window(20)}
	}
	paragraphs := false
	for _, x := range rules {
		paragraphs = paragraphs || x.kind == "paragraphs"
	}
	shuffle(r, groups)
	title := false
	for _, g := range groups[:[]int{1, 2, 2, 1}[d-1]] {
		switch g {
		case "case":
			if d >= 3 && r.Chance(50) {
				rules = append(rules, rule{"uppercase", ""})
			} else {
				rules = append(rules, rule{"lowercase", ""})
			}
		case "start":
			if title = r.Chance(50) && !paragraphs; title {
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
		}
	}
	shuffle(r, rules)
	var sb strings.Builder
	fmt.Fprintf(&sb, "Write a short text about %s. Follow ALL of these rules:\n", pick(r, cTopics))
	for i, ru := range rules {
		fmt.Fprintf(&sb, "%d. %s\n", i+1, describeV2(ru, title))
	}
	sb.WriteString("\nOutput only the text itself, with no preamble and no explanation.")
	return Item{Prompt: sb.String(), Answer: encodeRules(rules)}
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
		plural := w + "s"
		if w == "echo" {
			plural = "echoes"
		}
		return fmt.Sprintf("Use the exact word \"%s\" exactly %s times (other forms, such as \"%s\", do not count).", w, k, plural)
	case "end_with":
		return fmt.Sprintf("End the text with the phrase \"%s\" (a final period is allowed; the case rule, if any, also applies to it).", r.param)
	}
	return r.describe()
}

// ---------- json_fill ----------

func withArticle(noun string) string {
	if strings.IndexByte("aeiou", noun[0]) >= 0 {
		return "an " + noun
	}
	return "a " + noun
}

// jsonFillV2 mixes facts about two people and asks for one of them. Each difficulty adds something:
//
//	1  the age from a year of birth, the city from the latest of two moves
//	2  3 languages to sort, and a key without a fact that must be null
//	3  4 languages, a sum of siblings, an address object
//	4  5 languages, a manager object, a car that may have been sold, and a year of birth that follows from the other person's
func jsonFillV2(seed uint64, index int) Item {
	d := DifficultyFor(index)
	r := NewRNG(seed)
	people := append([]string(nil), jfFirst...)
	shuffle(r, people)
	name, rival := people[0], people[1]
	year := r.Range(2015, 2026)
	born := year - r.Range(19, 74)
	rivalBorn := year - r.Range(19, 74)
	for rivalBorn-born < 2 && born-rivalBorn < 2 {
		rivalBorn = year - r.Range(19, 74)
	}
	var fs []jfField
	add := func(key, typ, value, fact string) { fs = append(fs, jfField{key, typ, value, fact}) }
	add("name", "string", jsonStr(name), "")
	fact := fmt.Sprintf("%s was born in %d.", name, born)
	if d == 4 { // two steps: only the other person's year of birth is stated
		gap, side := rivalBorn-born, "before"
		if gap < 0 {
			gap, side = -gap, "after"
		}
		fact = fmt.Sprintf("%s was born %d years %s %s.", name, gap, side, rival)
	}
	add("age", fmt.Sprintf("integer, the age reached in %d", year), strconv.Itoa(year-born), fact)
	cities := append([]string(nil), jfCities...)
	shuffle(r, cities)
	moved := year - r.Range(1, 4)
	add("city", fmt.Sprintf("string, the home city in %d", year), jsonStr(cities[0]), fmt.Sprintf("%s moved to %s in %d.", name, cities[0], moved))
	job := pick(r, jfJobs)
	add("job", "string", jsonStr(job), fmt.Sprintf("By trade, %s works as %s.", name, withArticle(job)))
	facts := []string{
		fmt.Sprintf("%s moved to %s in %d.", name, cities[1], moved-r.Range(1, 9)),
		fmt.Sprintf("%s lives in %s.", rival, cities[2]),
		fmt.Sprintf("By trade, %s works as %s.", rival, withArticle(pick(r, jfJobs))),
		fmt.Sprintf("%s was born in %d.", rival, rivalBorn),
	}
	if d >= 2 {
		langs := append([]string(nil), jfLangs...)
		shuffle(r, langs)
		n := 1 + d // 3..5
		sorted := append([]string(nil), langs[:n]...)
		sort.Strings(sorted)
		q := make([]string, n)
		for i := range sorted {
			q[i] = jsonStr(sorted[i])
		}
		add("languages", "array of strings, sorted alphabetically", "["+strings.Join(q, ",")+"]",
			fmt.Sprintf("%s speaks %s and %s.", name, strings.Join(langs[:n-1], ", "), langs[n-1]))
		facts = append(facts, fmt.Sprintf("%s speaks %s and %s.", rival, langs[n], langs[n+1]))
		add(pick(r, []string{"email", "phone", "nickname"}), "string, or null when the facts do not state it", "null", "")
	}
	if d >= 3 {
		b, s := r.Range(2, 6), r.Range(2, 6)
		add("siblings", "integer, brothers and sisters together", strconv.Itoa(b+s), fmt.Sprintf("%s has %d brothers and %d sisters.", name, b, s))
		facts = append(facts, fmt.Sprintf("%s has %d brothers and %d sisters.", rival, r.Range(2, 6), r.Range(2, 6)))
		street := strconv.Itoa(r.Range(1, 200)) + " " + pick(r, []string{"Elm Street", "Mill Road", "Harbor Lane", "Pine Avenue"})
		zip := strconv.Itoa(r.Range(10000, 99999))
		add("address", "object with string fields \"street\" (number, then name) and \"zip\"", fmt.Sprintf(`{"street":%s,"zip":%s}`, jsonStr(street), jsonStr(zip)),
			fmt.Sprintf("The home address of %s is %s, postal code %s.", name, street, zip))
	}
	if d >= 4 {
		dept := pick(r, jfDepts)
		add("manager", "object with string fields \"name\" and \"department\"", fmt.Sprintf(`{"department":%s,"name":%s}`, jsonStr(dept), jsonStr(people[2])),
			fmt.Sprintf("%s has a manager called %s (department: %s).", name, people[2], dept))
		facts = append(facts, fmt.Sprintf("%s has a manager called %s (department: %s).", rival, people[3], pick(r, jfDepts)))
		sold, end := r.Chance(50), "and still has it"
		if sold {
			end = "but sold it again"
		}
		add("has_car", "boolean", strconv.FormatBool(!sold), fmt.Sprintf("%s bought a car %s.", name, end))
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
		strings.Join(lines, "\n") + "\n\nUse only the facts above and do not add other keys. You may work out derived values first. " +
		"Finish with `Final answer:` followed by the JSON object on a single line."
	return Item{Prompt: prompt, Answer: "{" + strings.Join(parts, ",") + "}"}
}

// ---------- logic_grid ----------

// logicShape is one difficulty: the number of houses, whether the prompt states the order of the people, and how many
// clues state a house directly ("X lives in house 2").
type logicShape struct {
	houses  int
	ordered bool
	direct  int
}

var logicShapes = [4]logicShape{{houses: 3, direct: 2}, {houses: 3}, {houses: 4, ordered: true}, {houses: 4, direct: 3}}

// solveV2 counts the solutions of a clue list over all placements of all three categories, up to limit. Unlike
// the major 1 solver it does not assume where any person lives.
func solveV2(n int, clues []clue, limit int) int {
	perms := permutations(n)
	var by [3][]clue // each clue is checked as soon as its categories are placed
	for _, c := range clues {
		last := c.c1
		if c.kind != "pos" {
			last = max(c.c1, c.c2)
		}
		by[last] = append(by[last], c)
	}
	var a assignment
	count := 0
	var place func(cat int)
	place = func(cat int) {
		if cat == 3 {
			count++
			return
		}
	next:
		for _, p := range perms {
			if copy(a[cat][:], p); count >= limit {
				return
			}
			for i := range by[cat] {
				if !by[cat][i].holds(&a) {
					continue next
				}
			}
			place(cat + 1)
		}
	}
	place(0)
	return count
}

// logicGridV2 makes puzzles whose prompt alone has exactly one solution (the major 1 solver knew a house order that its
// prompt never stated).
func logicGridV2(seed uint64, index int) Item {
	shape := logicShapes[DifficultyFor(index)-1]
	n := shape.houses
	r := NewRNG(seed)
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
		copy(sol[c][:], pick(r, permutations(n)))
	}
	var given []clue // stated outside the numbered clues
	if shape.ordered {
		for v := 0; v < n; v++ {
			given = append(given, clue{kind: "pos", c1: 0, v1: v, k: int(sol[0][v])})
		}
	}
	var pool, posClues []clue
	for c1 := 0; c1 < 3; c1++ {
		for v1 := 0; v1 < n; v1++ {
			if !shape.ordered || c1 > 0 {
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
	var direct, rest []clue // direct placements in different houses; the others are only a last resort
	used := map[int]bool{}
	for _, c := range posClues {
		if len(direct) < shape.direct && !used[c.k] {
			used[c.k] = true
			direct = append(direct, c)
		} else {
			rest = append(rest, c)
		}
	}
	stated := append(append([]clue(nil), given...), direct...)
	unique := func(cs []clue) bool { return solveV2(n, append(append([]clue(nil), stated...), cs...), 2) == 1 }
	var clues []clue
	for _, c := range append(pool, rest...) {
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
	clues = append(clues, direct...)
	shuffle(r, clues)
	// Ask about something that no single statement gives away.
	type question struct{ c, v int }
	var qs []question
	for c := 0; c < 3; c++ {
		for v := 0; v < n; v++ {
			told := false
			for _, x := range append(append([]clue(nil), given...), clues...) {
				told = told || (x.kind == "pos" && x.c1 == c && x.v1 == v)
			}
			if !told {
				qs = append(qs, question{c, v})
			}
		}
	}
	q := pick(r, qs)
	desc := func(c, v int) string {
		if c == 0 {
			return vals[0][v]
		}
		return fmt.Sprintf(themes[c].phrase, vals[c][v])
	}
	capFirst := func(s string) string { return strings.ToUpper(s[:1]) + s[1:] }
	anyOrder := " (in no particular order)"
	if shape.ordered {
		anyOrder = ""
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "There are %d houses in a row, numbered 1 to %d from left to right. Exactly one person lives in each house. The people are %s%s. Each person has a different %s (%s) and a different %s (%s).\n",
		n, n, strings.Join(vals[0], ", "), anyOrder, themeNoun(ti[0]), strings.Join(vals[1], ", "), themeNoun(ti[1]), strings.Join(vals[2], ", "))
	if shape.ordered {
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
			s = fmt.Sprintf("%s lives directly to the left of %s.", desc(c.c1, c.v1), desc(c.c2, c.v2))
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
	sb.WriteString("\n" + fmt.Sprintf(ask, int(sol[q.c][q.v])+1) + " The clues determine a unique solution.\n\nThink step by step, but write only the steps that you need, then finish with `Final answer: <one word>`.")
	return Item{Prompt: sb.String(), Answer: strings.ToLower(vals[q.c][q.v])}
}
