package tasks

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// minutes: a summary that code can grade (suite major 2). A generated meeting transcript holds decisions for one
// project. Some values are proposed and rejected, some are changed later, and from difficulty 3 a second project is
// discussed too. The request names what the summary must state. Code checks that every named decision is there with its
// final value, that no rejected, replaced or other-project value is there, and the word limit.
//
// Values are matched, not wording: 48,500 = 48.500 = 48.5k = forty-eight thousand five hundred; 14 March = March 14th =
// 14/03 = 2027-03-14. Four rules keep that fair: each kind of value belongs to one fact, days are 13 to 28 (so day and
// month cannot be confused), two dates never share a month or a day, and the owner of the testing never changes (a
// replaced person could rightly be named as present).
//
// A right value under a wrong label ("vendor: 59,500") passes: code cannot tell labels apart without judging wording.

var (
	mmFirst    = []string{"Dana", "Omar", "Lucia", "Henrik", "Mei", "Tobias", "Farida", "Kofi"}
	mmProjects = []string{"Halcyon", "Driftwood", "Juniper", "Kestrel", "Marigold", "Sextant"}
	mmVendors  = []string{"Norvex", "Brillant", "Castelmo", "Dravik", "Emberly", "Fennick", "Galdor", "Hestora"}
	mmSites    = []string{"Arnwick", "Belhaven", "Corrowby", "Dunmere", "Eskerton", "Fallowmoor", "Garsby", "Holmquay"}
	mmMonths   = []string{"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"}
	mmSmall    = []string{
		"Can everyone see the shared screen?", "Let us keep this short today.", "I will send the notes after the call.", "Sorry, I was on mute.",
		"That matches what the team told me.", "I hope the train is on time tonight.", "I had the same concern last week.", "Fine with me.",
		"Let us move to the next point.", "Does anyone object?", "I can live with that.", "The customer asked about this twice.",
		"We lost some time on the paperwork.", "Legal has no open questions.", "The draft is in the shared folder.", "I will check with finance afterwards.",
		"That risk is small in my view.", "We discussed this at length already.", "Good point, thank you.", "I would rather decide now than later.",
		"The slides need an update anyway.", "Nobody from sales could join today.", "Please speak up if I go too fast.", "I think we all agree on the goal.",
		"The coffee machine is broken again.", "Let me scroll back to the table.", "We can settle the details by mail.", "The room is booked until noon.",
		"My camera does not work today.", "Someone left an umbrella here last time.", "I have another call right after this one.", "Could you repeat the last part?",
		"The heating is much too warm in here.", "I read the report on the way to work.", "That was quicker than I expected.", "Let me write that down.",
	}
	mmLabel = map[string]string{"budget": "the budget", "units": "the number of units in the first order", "date": "the launch date",
		"vendor": "the vendor", "site": "the pilot site", "owner": "who owns the testing"}
)

// minutesShape is one difficulty: decisions to state, how many of them change later, how many proposals are rejected,
// how many values of another project are named, lines of small talk, and the word limit.
type minutesShape struct{ facts, changed, rejected, other, small, words int }

var minutesShapes = [4]minutesShape{{3, 0, 0, 0, 10, 50}, {4, 1, 0, 0, 16, 60}, {5, 2, 1, 2, 24, 70}, {6, 3, 2, 3, 34, 80}}

// mmText writes a value (stored as "59500", "420", "11-23", or a name) the way the transcript does.
func mmText(kind, v string) string {
	switch kind {
	case "budget":
		return v[:len(v)-3] + "," + v[len(v)-3:] + " euros"
	case "units":
		return v + " units"
	case "date":
		m, d, _ := strings.Cut(v, "-")
		n, _ := strconv.Atoi(m)
		return d + " " + mmMonths[n-1]
	}
	return v
}

// minutesV2 encodes what the grader needs in the answer: "max_words:60;budget:57500;owner:Omar;not_site:Holmquay".
func minutesV2(seed uint64, index int) Item {
	d := DifficultyFor(index)
	shape := minutesShapes[d-1]
	r := NewRNG(seed)
	draw := func(from []string, n int) []string {
		s := append([]string(nil), from...)
		shuffle(r, s)
		return s[:n]
	}
	people := draw(mmFirst, 4)
	projects := draw(mmProjects, 2)
	project, other := projects[0], projects[1]
	kinds := append([]string{"budget", "date", "owner"}, draw([]string{"units", "vendor", "site"}, shape.facts-3)...)

	used := map[string][]string{}
	value := func(kind string) string {
		for {
			var v string
			clash := func(string) bool { return false }
			switch kind {
			case "budget": // at least 2,000 apart
				n := 500 * r.Range(42, 191)
				v = strconv.Itoa(n)
				clash = func(u string) bool { m, _ := strconv.Atoi(u); return n-m < 2000 && m-n < 2000 }
			case "units":
				v = strconv.Itoa(20 * r.Range(6, 48))
			case "date":
				v = fmt.Sprintf("%02d-%d", r.Range(1, 12), r.Range(13, 28))
				clash = func(u string) bool { return u[:2] == v[:2] || u[3:] == v[3:] }
			case "vendor":
				v = pick(r, mmVendors)
			case "site":
				v = pick(r, mmSites)
			default:
				return pick(r, people)
			}
			if !slices.Contains(used[kind], v) && !slices.ContainsFunc(used[kind], clash) {
				used[kind] = append(used[kind], v)
				return v
			}
		}
	}
	changeable := slices.DeleteFunc(append([]string(nil), kinds...), func(k string) bool { return k == "owner" })
	shuffle(r, changeable)
	changed, rejected := changeable[:shape.changed], changeable[shape.changed:shape.changed+shape.rejected]

	rules, bad := []rule{{"max_words", strconv.Itoa(shape.words)}}, []rule(nil)
	say := func(who, text string) string { return who + ": " + text }
	var body []string
	type correction struct {
		after string // the line that states the first decision
		lines []string
	}
	var later []correction
	for _, k := range kinds {
		what := mmLabel[k]
		two := draw(people, 2)
		if slices.Contains(rejected, k) {
			v := value(k)
			bad = append(bad, rule{"not_" + k, v})
			body = append(body, say(two[0], fmt.Sprintf("For %s, I propose %s for %s.", project, mmText(k, v), what)),
				say(two[1], fmt.Sprintf("No. %s is rejected for %s.", mmText(k, v), project)))
		}
		v := value(k)
		if k == "owner" {
			body = append(body, say(two[0], fmt.Sprintf("For %s, %s owns the testing. Agreed by all.", project, v)))
		} else {
			body = append(body, say(two[0], fmt.Sprintf("Decision for %s: %s is %s.", project, what, mmText(k, v))))
		}
		if at := slices.Index(changed, k); at >= 0 {
			c := correction{after: body[len(body)-1]}
			for n := 0; n < 1 || d == 4 && at == 0 && n < 2; n++ { // at difficulty 4 one value changes twice
				bad = append(bad, rule{"not_" + k, v})
				v = value(k)
				c.lines = append(c.lines, say(pick(r, people), pick(r, []string{
					fmt.Sprintf("One change for %s: %s is now %s, not what we said before.", project, what, mmText(k, v)),
					fmt.Sprintf("I have to correct %s for %s: it is %s now.", what, project, mmText(k, v))})))
			}
			later = append(later, c)
		}
		rules = append(rules, rule{k, v})
	}
	for _, c := range later {
		from := slices.Index(body, c.after) + 1
		for _, ln := range c.lines { // two changes of one value keep their order
			at := r.Range(from, len(body))
			body = slices.Insert(body, at, ln)
			from = at + 1
		}
	}
	for _, k := range draw([]string{"budget", "date", "vendor", "site", "units"}, shape.other) {
		v := value(k)
		bad = append(bad, rule{"not_" + k, v})
		body = slices.Insert(body, r.Range(0, len(body)), say(pick(r, people), fmt.Sprintf("On the other project, %s: %s is %s.", other, mmLabel[k], mmText(k, v))))
	}
	for _, ln := range draw(mmSmall, shape.small) {
		body = slices.Insert(body, r.Range(0, len(body)), say(pick(r, people), ln))
	}
	apart := ""
	if shape.other > 0 {
		apart = " Do not mention the other project (" + other + ")."
		bad = append(bad, rule{"not_project", other})
	}
	var need []string
	for _, k := range kinds {
		need = append(need, mmLabel[k])
	}
	prompt := "Transcript of a meeting (" + strings.Join(people, ", ") + "):\n\n" + strings.Join(body, "\n") +
		fmt.Sprintf("\n\nWrite a summary of the decisions for project %s in at most %d words. It must state %s and %s. ", project, shape.words, strings.Join(need[:len(need)-1], ", "), need[len(need)-1]) +
		"Give only the final decisions: do not mention proposals that were rejected or values that were changed later." + apart + " Output only the summary."
	return Item{Prompt: prompt, Answer: encodeRules(append(rules, bad...))}
}

// MinutesReference is a summary that states the final decisions of a minutes item, for tests and examples.
func MinutesReference(it Item) string {
	var parts []string
	for _, r := range decodeRules(it.Answer) {
		v := mmText(r.kind, r.param)
		switch r.kind {
		case "budget":
			parts = append(parts, "the budget is "+v)
		case "units":
			parts = append(parts, "the first order is "+v)
		case "date":
			parts = append(parts, "the launch is on "+v)
		case "vendor":
			parts = append(parts, "the vendor is "+v)
		case "site":
			parts = append(parts, "the pilot site is "+v)
		case "owner":
			parts = append(parts, v+" owns the testing")
		}
	}
	return "Final decisions: " + strings.Join(parts, "; ") + "."
}

// ---------- grader ----------

func gradeMinutes(it Item, out string) bool {
	if strings.TrimSpace(out) == "" {
		return false
	}
	numbers, dates := numbersIn(out), datesIn(out)
	for _, r := range decodeRules(it.Answer) {
		if r.kind == "max_words" {
			if n, _ := strconv.Atoi(r.param); spacedWords(out) > n {
				return false
			}
			continue
		}
		kind, unwanted := strings.CutPrefix(r.kind, "not_")
		var there bool
		switch kind {
		case "budget", "units":
			n, _ := strconv.Atoi(r.param)
			there = numbers[n]
		case "date":
			there = dates[r.param]
		default:
			there = nameIn(out, r.param)
		}
		if there == unwanted {
			return false
		}
	}
	return true
}

var (
	mmGroupedRE = regexp.MustCompile(`^\d{1,3}(?:[,. ']\d{3})+`)
	mmPlainRE   = regexp.MustCompile(`^\d+`)
	mmTailRE    = regexp.MustCompile(`^(?:[.,](\d{1,3}))?(?:\s?(k|thousand)\b)?`)
	mmSmallNum  = map[string]int{"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
		"eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
		"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
	mmSpaces = strings.NewReplacer("\u202f", " ", "\u00a0", " ", "\u2009", " ", "’", "'", "−", "-", "–", "-", "‑", "-")
)

// numbersIn returns every whole number a text states: in digits, with , . ' or a space between thousands, with "k" or
// "thousand" behind it, or in English words.
func numbersIn(text string) map[int]bool {
	t := strings.ToLower(mmSpaces.Replace(text))
	out := map[int]bool{}
	for i := 0; i < len(t); {
		if t[i] < '0' || t[i] > '9' {
			i++
			continue
		}
		whole := mmGroupedRE.FindString(t[i:])
		if end := i + len(whole); whole == "" || end < len(t) && t[end] >= '0' && t[end] <= '9' {
			whole = mmPlainRE.FindString(t[i:])
		}
		m := mmTailRE.FindStringSubmatch(t[i+len(whole):])
		start := i
		i += len(whole) + len(m[0])
		if start > 0 && (t[start-1] == '.' || t[start-1] == '_' || t[start-1] >= 'a' && t[start-1] <= 'z') {
			continue // part of a name
		}
		n, err := strconv.Atoi(strings.NewReplacer(",", "", ".", "", " ", "", "'", "").Replace(whole))
		frac, _ := strconv.Atoi((m[1] + "000")[:3])
		switch {
		case err != nil:
		case m[2] != "": // 48.5k
			out[n*1000+frac] = true
		case frac == 0: // 48,500.00
			out[n] = true
		}
	}
	total, cur, open := 0, 0, false
	words := strings.FieldsFunc(t, func(c rune) bool { return c < 'a' || c > 'z' })
	for _, w := range append(words, "") {
		n, small := mmSmallNum[w]
		switch {
		case small:
			cur, open = cur+n, true
		case w == "hundred" && open:
			cur = max(cur, 1) * 100
		case w == "thousand" && open:
			total, cur = total+max(cur, 1)*1000, 0
		case w == "and" && open:
		default:
			if open {
				out[total+cur] = true
			}
			total, cur, open = 0, 0, false
		}
	}
	return out
}

const mmMonthRE = `(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)\b`

var (
	mmDayFirstRE   = regexp.MustCompile(`\b(\d{1,2})(?:st|nd|rd|th)?(?:\s+of)?[\s-]+` + mmMonthRE)
	mmMonthFirstRE = regexp.MustCompile(`\b` + mmMonthRE + `\.?\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\b`)
	mmNumericRE    = regexp.MustCompile(`\b(?:\d{4}[-/.])?(\d{1,2})[-/.](\d{1,2})(?:[-/.]\d{2,4})?\b`)
)

// datesIn returns every date a text states as "MM-DD". Days are 13 to 28 in this family, so 14/03 and 03/14 are one date.
func datesIn(text string) map[string]bool {
	t := strings.ToLower(mmSpaces.Replace(text))
	out := map[string]bool{}
	add := func(month, day int) { out[fmt.Sprintf("%02d-%d", month, day)] = true }
	month := func(s string) int {
		return 1 + slices.IndexFunc(mmMonths, func(m string) bool { return strings.EqualFold(m[:3], s[:3]) })
	}
	for _, m := range mmDayFirstRE.FindAllStringSubmatch(t, -1) {
		day, _ := strconv.Atoi(m[1])
		add(month(m[2]), day)
	}
	for _, m := range mmMonthFirstRE.FindAllStringSubmatch(t, -1) {
		day, _ := strconv.Atoi(m[2])
		add(month(m[1]), day)
	}
	for _, m := range mmNumericRE.FindAllStringSubmatch(t, -1) {
		a, _ := strconv.Atoi(m[1])
		b, _ := strconv.Atoi(m[2])
		if a > 12 {
			a, b = b, a
		}
		if a >= 1 && a <= 12 && b > 12 {
			add(a, b)
		}
	}
	return out
}

// nameIn reports whether a name occurs as a word of its own, in any letter case and also as "Omar's".
func nameIn(text, name string) bool {
	low, name := strings.ToLower(text), strings.ToLower(name)
	for from := 0; ; {
		i := strings.Index(low[from:], name)
		if i < 0 {
			return false
		}
		i += from
		end := i + len(name)
		before, _ := utf8.DecodeLastRuneInString(low[:i])
		after, _ := utf8.DecodeRuneInString(low[end:])
		if !unicode.IsLetter(before) && !unicode.IsLetter(after) {
			return true
		}
		from = end
	}
}
