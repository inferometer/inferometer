package tasks

import (
	_ "embed"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// The quick questions of suite major 2 (BENCHMARK_SPEC §8.1): 300 short questions of 12 kinds and 5 levels, each asked in two
// forms and answered at once, without working. quick.tsv was written by gen/quick.py.

const (
	quickPerLevel = 5
	quickPerKind  = 25 // 5 levels x 5
	// QuickTotal is the number of fixed answers of a run: 300 questions in 2 forms.
	QuickTotal = 600
	// MaxQuickErrors is how many of them may be missing because of harness errors while the run still has a score (2%).
	MaxQuickErrors = 12
	// QuickSeeded is the number of challenge-seeded extras. They are not in the score.
	QuickSeeded = 12
)

// The two forms. In FormRead the answer comes straight from reading the prompt. In FormWrite the model first writes fixed words, so
// the answer comes while it is writing.
const (
	FormRead  = "read"
	FormWrite = "write"

	quickLead   = "The answer is"
	askRead     = " Answer at once, with only the answer: no working and no other words."
	askWrite    = ` Reply with exactly one sentence and nothing else: "` + quickLead + ` X." with the answer in place of X. No working.`
	tokensRead  = 16
	tokensWrite = 24
)

// QuickForm is the form of an item: indexes 0 to 24 of a kind are its questions in FormRead, 25 to 49 the same questions in
// FormWrite. Seeded extras are always FormRead.
func QuickForm(index int) string {
	if index >= quickPerKind && index < SeededBase {
		return FormWrite
	}
	return FormRead
}

//go:embed quick.tsv
var quickTSV string

type question struct {
	kind, answer, text string
	index              int // 0 to 24 within its kind
}

// questions are the 300 questions in the order they are asked: by level, then kind.
var questions = sync.OnceValue(func() []question {
	var out []question
	next := map[string]int{}
	for _, ln := range strings.Split(strings.TrimSpace(quickTSV), "\n") {
		f := strings.Split(ln, "\t") // kind, level, answer, question
		out = append(out, question{f[0], f[2], f[3], next[f[0]]})
		next[f[0]]++
	}
	return out
})

func (q question) item(form string) Item {
	it := Item{Family: q.kind, Index: q.index, Difficulty: 1 + q.index/quickPerLevel, Prompt: q.text + askRead, Answer: q.answer, MaxTokens: tokensRead}
	if form == FormWrite {
		it.Index, it.Prompt, it.MaxTokens = q.index+quickPerKind, q.text+askWrite, tokensWrite
	}
	return it
}

// QuickItems are the 600 fixed items in the order they are asked.
func QuickItems() []Item {
	out := make([]Item, 0, QuickTotal)
	for _, form := range []string{FormRead, FormWrite} {
		for _, q := range questions() {
			out = append(out, q.item(form))
		}
	}
	return out
}

var quickByRef = sync.OnceValue(func() map[Ref]Item {
	m := map[Ref]Item{}
	for _, it := range QuickItems() {
		m[Ref{it.Family, it.Index}] = it
	}
	return m
})

func quickAt(kind string, index int) (Item, bool) {
	if index < SeededBase {
		it, ok := quickByRef()[Ref{kind, index}]
		return it, ok
	}
	return seededQuestion(kind, index)
}

// ---------- challenge-seeded extras ----------

// seededKinds are the kinds that the seeded extras come from.
var seededKinds = []string{"pick", "arith", "mod", "weekday"}

// seededQuestion makes a new question of one of the simple kinds. Its numbers are those of the second level.
func seededQuestion(kind string, index int) (Item, bool) {
	r := NewRNG(SeedFor(2, kind, index))
	q := question{kind: kind, index: index}
	switch kind {
	case "pick":
		xs := make([]int, 0, 5)
		for len(xs) < 5 {
			x, had := r.Range(10, 98), false
			for _, y := range xs {
				had = had || x == y
			}
			if !had {
				xs = append(xs, x)
			}
		}
		k, below := r.Range(2, 3), 0
		q.text = fmt.Sprintf("Numbers: %s. Which one is number %d when they are sorted from small to large?", strings.ReplaceAll(strings.Trim(fmt.Sprint(xs), "[]"), " ", ", "), k)
		for _, x := range xs {
			below = 0
			for _, y := range xs {
				if y < x {
					below++
				}
			}
			if below == k-1 {
				q.answer = strconv.Itoa(x)
			}
		}
	case "arith":
		a, b, c := r.Range(6, 9), r.Range(23, 79), r.Range(11, 60)
		q.text, q.answer = fmt.Sprintf("What is %d x %d + %d?", a, b, c), strconv.Itoa(a*b+c)
	case "mod":
		a, b := r.Range(60, 200), r.Range(6, 9)
		q.text, q.answer = fmt.Sprintf("What is the remainder of %d divided by %d?", a, b), strconv.Itoa(a%b)
	case "weekday":
		days := strings.Fields("Monday Tuesday Wednesday Thursday Friday Saturday Sunday")
		today, n := r.Intn(7), r.Range(8, 20)
		q.text, q.answer = fmt.Sprintf("Today is %s. Which day of the week will it be in %d days?", days[today], n), days[(today+n)%7]
	default:
		return Item{}, false
	}
	it := q.item(FormRead)
	it.Difficulty = 2
	return it, true
}

// ---------- grading (BENCHMARK_SPEC §8.1) ----------

var (
	quickLeadRE = regexp.MustCompile(`^[^\pL\pN]*the\s+answer\s+is\b`)
	// quickTagRE finds a tag at the start of a reply: thinking, or a form that nobody asked for.
	quickTagRE = regexp.MustCompile(`^\s*(?:</?[a-z]|\[/?think)`)
	fenceRE    = regexp.MustCompile("^```[a-z]*$")
	// tokenRE finds numbers and times, then words. Digits inside a word belong to it.
	tokenRE = regexp.MustCompile(`-?(?:[0-9]+(?:[.,:][0-9]+)*|\.[0-9]+)|[\pL\pN][\pL\pM\pN]*`)
	timeRE  = regexp.MustCompile(`^[0-9]{1,2}:[0-9]{2}$`)
)

// notUnits are words next to a number that change what it says.
var notUnits = map[string]bool{"not": true, "no": true, "or": true, "and": true, "minus": true, "plus": true, "am": true, "pm": true}

// quickRead is what a reply to a quick question says.
type quickRead struct {
	answer string
	inForm bool
	ended  bool // the line with the answer has ended
}

func readQuick(index int, output string) (r quickRead) {
	t := strings.ReplaceAll(strings.ToLower(output), "\u2212", "-") // the minus sign
	lead := quickLeadRE.FindStringIndex(t)
	r.inForm = (lead != nil) == (QuickForm(index) == FormWrite) && !quickTagRE.MatchString(t)
	if lead != nil {
		t = t[lead[1]:]
	}
	var found []string
	for more := true; more && len(found) == 0; {
		var line string
		if line, t, more = strings.Cut(t, "\n"); !fenceRE.MatchString(strings.TrimSpace(line)) {
			found = quickTokens(line)
		}
		r.ended = more
	}
	value, ok := quickValue(found)
	r.answer, r.inForm = value, r.inForm && ok
	return r
}

// quickTokens are the numbers, times and words of a line, each in its normal form.
func quickTokens(line string) (out []string) {
	for _, at := range tokenRE.FindAllStringIndex(line, -1) {
		s := line[at[0]:at[1]]
		if s[0] == '-' && at[0] > 0 {
			if before, _ := utf8.DecodeLastRuneInString(line[:at[0]]); unicode.IsLetter(before) || unicode.IsNumber(before) {
				s = s[1:] // "96-106" is not a negative number
			}
		}
		out = append(out, normalNumber(s))
	}
	return out
}

// quickValue is the one value of a line, or the whole line when it has another form.
func quickValue(found []string) (value string, ok bool) {
	switch {
	case len(found) == 0:
		return "", false
	case len(found) == 1:
		return found[0], true
	case len(found) == 2 && isNumber(found[0]) != isNumber(found[1]):
		number, unit := found[0], found[1]
		if isNumber(unit) {
			number, unit = unit, number
		}
		if !notUnits[unit] {
			return number, true
		}
	}
	return strings.Join(found, " "), false
}

func isNumber(s string) bool { return strings.ContainsAny(s[:1], "-0123456789") }

// normalNumber writes a number or a time in one way: "3,402" as 3402, "104,50" as 104.5, "06:40" as 6:40. Anything else stays as it is.
func normalNumber(s string) string {
	if timeRE.MatchString(s) {
		if s[0] == '0' && s[2] == ':' {
			return s[1:]
		}
		return s
	}
	if !strings.ContainsAny(s[:1], "-.0123456789") || strings.Contains(s, ":") {
		return s
	}
	digits, minus := strings.CutPrefix(s, "-")
	parts := strings.FieldsFunc(digits, func(r rune) bool { return r == ',' || r == '.' })
	whole, fraction, at := "", "", 0
	if digits[0] != '.' {
		whole, at, parts = parts[0], len(parts[0]), parts[1:]
	}
	for i, p := range parts {
		switch {
		case digits[at] == ',' && len(p) == 3 && fraction == "":
			whole += p
		case i == len(parts)-1:
			fraction = p
		default:
			return s // several decimal marks: a version, a date
		}
		at += 1 + len(p)
	}
	whole, fraction = strings.TrimLeft(whole, "0"), strings.TrimRight(fraction, "0")
	if whole == "" {
		whole = "0"
	}
	if fraction != "" {
		whole += "." + fraction
	}
	if minus && whole != "0" {
		whole = "-" + whole
	}
	return whole
}

// QuickAnswer is what a reply to a quick question says, in a normal form. Two runs gave the same answer when both values are equal. ok is false when
// the reply does not have the asked form; the value is then the whole text of its line, so that two different sentences are two answers.
func QuickAnswer(index int, output string) (answer string, ok bool) {
	r := readQuick(index, output)
	return r.answer, r.inForm
}

// GradeQuick grades the reply to a quick question. A reply that does not have the asked form, or that its token limit cut off before the line with
// the answer had ended, is wrong and off form, whatever it says. What follows that line does not matter.
func GradeQuick(it Item, output string, cut bool) (right, offForm bool) {
	r := readQuick(it.Index, output)
	if !r.inForm || cut && !r.ended {
		return false, true
	}
	want, _ := quickValue(quickTokens(strings.ToLower(it.Answer)))
	return r.answer == want, false
}

// QuickReply is a right reply to a quick question, for tests, examples and fake engines.
func QuickReply(it Item) string {
	if QuickForm(it.Index) == FormWrite {
		return quickLead + " " + it.Answer + "."
	}
	return it.Answer
}
