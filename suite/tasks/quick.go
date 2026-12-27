package tasks

import (
	_ "embed"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"unicode"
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

// ---------- grading ----------

var quickAnswerRE = regexp.MustCompile(`\p{Nd}{1,2}:\p{Nd}{2}|-?\p{Nd}+(?:[.,]\p{Nd}+)?|[A-Za-z]+`)

// strip removes white space at both ends, as the prototype's language sees it.
func strip(s string) string {
	return strings.TrimFunc(s, func(r rune) bool { return unicode.IsSpace(r) || r >= 0x1c && r <= 0x1f })
}

// QuickAnswer is what a reply to a quick question says: the first time, number or word of its first line, in small letters. Two runs
// gave the same answer when both values are equal. ok is false when the reply does not have the asked form: FormWrite needs its
// fixed words at the start, FormRead some answer.
func QuickAnswer(index int, output string) (answer string, ok bool) {
	t := strip(output)
	if QuickForm(index) == FormWrite {
		if t, ok = strings.CutPrefix(t, quickLead); !ok {
			return "", false
		}
	}
	line, _, _ := strings.Cut(strings.Trim(strip(t), quickMarks), "\n")
	answer = strings.ToLower(strings.ReplaceAll(quickAnswerRE.FindString(line), ",", "."))
	return answer, answer != ""
}

// quickMarks are signs around an answer that do not matter.
const quickMarks = "`*.\"'"

// moreAnswersRE finds signs of a second answer, or of working, in what follows the first one.
var moreAnswersRE = regexp.MustCompile(`\p{Nd}|[,;/|]|\b(?i:or|and)\b`)

// answered reports whether a reply gave its answer before the token limit cut it off: the line that QuickAnswer reads has ended, and it gives
// one answer and nothing before it. "The answer is 7." and a cut explanation on the next lines is such a reply; "10:16 plus 290 minutes." is not.
func answered(index int, output string) bool {
	t := strings.TrimLeftFunc(output, unicode.IsSpace)
	if QuickForm(index) == FormWrite {
		t = strings.TrimLeftFunc(strings.TrimPrefix(t, quickLead), unicode.IsSpace)
	}
	line, _, ended := strings.Cut(strings.TrimLeft(t, quickMarks), "\n")
	at := quickAnswerRE.FindStringIndex(line)
	return ended && at != nil && strings.Trim(line[:at[0]], " $€£(") == "" && !moreAnswersRE.MatchString(line[at[1]:])
}

// GradeQuick grades the reply to a quick question. A reply that does not have the asked form, or that its token limit cut off before the answer
// was complete, is wrong and off form, whatever it says. What a cut reply says after its answer does not matter.
func GradeQuick(it Item, output string, cut bool) (right, offForm bool) {
	got, ok := QuickAnswer(it.Index, output)
	if !ok || cut && !answered(it.Index, output) {
		return false, true
	}
	return got == strings.ToLower(it.Answer), false
}

// QuickReply is a right reply to a quick question, for tests, examples and fake engines.
func QuickReply(it Item) string {
	if QuickForm(it.Index) == FormWrite {
		return quickLead + " " + it.Answer + "."
	}
	return it.Answer
}
