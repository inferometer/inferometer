package checks

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"unicode"

	"github.com/inferometer/inferometer/suite/corpus"
	"github.com/inferometer/inferometer/suite/tasks"
)

const (
	// Dialogs is the number of conversations, DialogQuestions the graded questions at the end of each.
	Dialogs         = 4
	DialogQuestions = 3
	// DialogTurns is the number of user messages in one conversation: the notes, then the questions.
	DialogTurns = 8 + DialogQuestions
	// NoteMaxTokens and AnswerMaxTokens are the token limits of the two kinds of turns.
	NoteMaxTokens   = 16
	AnswerMaxTokens = 48
)

// Dialog is a conversation in which the user states facts, changes some of them, and then asks about them.
type Dialog struct {
	notes     []string
	seed      uint64
	Questions [DialogQuestions]Question
}

// Question asks for one of a few known values.
type Question struct {
	Ask, want string
	old       string   // what was true before a note changed it, "" when nothing did
	others    []string // the other values a wrong answer may give
}

var (
	days   = []string{"Monday", "Tuesday", "Wednesday", "Thursday", "Friday"}
	places = []string{"Arnwick Hall", "Belhaven Lodge", "Corrowby Grill", "Dunmere Club", "Eskerton Yard"}
	dishes = []string{"soup", "curry", "pasta", "salad", "stew"}
	colors = []string{"green", "yellow", "white", "orange", "purple"}
)

func shuffled(r *tasks.RNG, xs []string) []string {
	out := slices.Clone(xs)
	for i := len(out) - 1; i > 0; i-- {
		j := r.Intn(i + 1)
		out[i], out[j] = out[j], out[i]
	}
	return out
}

func without(xs []string, drop ...string) []string {
	return slices.DeleteFunc(slices.Clone(xs), func(x string) bool { return slices.Contains(drop, x) })
}

// DialogAt returns conversation i. The questions ask for a fact that changed, a number that has to be added up, and a fact that
// did not change.
func DialogAt(suiteMajor, i int) Dialog {
	d := Dialog{seed: tasks.SeedFor(suiteMajor, "dialog", i)}
	r := tasks.NewRNG(d.seed)
	day, dish := shuffled(r, days), shuffled(r, dishes)
	place, color := shuffled(r, places)[0], shuffled(r, colors)[0]
	n, add := r.Range(6, 14), r.Range(2, 5)
	facts := shuffled(r, []string{fmt.Sprintf("The table is booked for %d people.", n), "The place is " + place + ".",
		"The main dish will be " + dish[0] + ".", "The invitation cards are " + color + "."})
	d.notes = append([]string{"The team dinner is on " + day[0] + "."}, facts[:3]...)
	d.notes = append(d.notes, "Change of plan: the team dinner moves to "+day[1]+".", facts[3],
		fmt.Sprintf("%d more people will come to the dinner, so the table must be larger.", add),
		fmt.Sprintf("The kitchen cannot make %s any more, the main dish will be %s.", dish[0], dish[1]))
	d.Questions = [DialogQuestions]Question{
		{"On which day is the team dinner now? Answer with the day only.", day[1], day[0], without(days, day[0], day[1])},
		{"For how many people must the table be now? Answer with the number only.", strconv.Itoa(n + add), strconv.Itoa(n), []string{strconv.Itoa(add)}},
		{"What colour are the invitation cards? Answer with one word.", color, "", without(colors, color)},
	}
	if i%2 == 1 {
		d.Questions[0] = Question{"What will the main dish be? Answer with one word.", dish[1], dish[0], without(dishes, dish[0], dish[1])}
	}
	if i/2%2 == 1 {
		d.Questions[2] = Question{"Where is the dinner? Answer with the name of the place only.", place, "", without(places, place)}
	}
	return d
}

// paragraphs are the parts of the corpus that fill the notes up to the length of a real conversation. None of them holds a value
// that a question asks for.
var paragraphs = sync.OnceValue(func() []string {
	var out []string
	values := regexp.MustCompile(`(?i)\b(` + strings.Join(slices.Concat(days, dishes, colors), "|") + `|note|dinner)`)
	for _, p := range strings.Split(corpus.Text(corpus.KindProse), "\n\n") {
		if len(p) > 300 && len(p) < 500 && !values.MatchString(p) {
			out = append(out, p)
		}
	}
	return out
})

// kept returns the paragraph that goes with each note.
func (d Dialog) kept() []string {
	r, ps := tasks.NewRNG(d.seed^0x5bd1e995), paragraphs()
	var out []string
	used := map[int]bool{}
	for range d.notes {
		k := r.Intn(len(ps))
		for used[k] {
			k = r.Intn(len(ps))
		}
		used[k] = true
		out = append(out, ps[k])
	}
	return out
}

// Turns are the user messages of the conversation, notes first.
func (d Dialog) Turns() []string {
	var out []string
	for i, p := range d.kept() {
		out = append(out, fmt.Sprintf("Note %d: %s\nAlso keep this paragraph for later: %s\nReply with only: OK %d", i+1, d.notes[i], p, i+1))
	}
	for _, q := range d.Questions {
		out = append(out, q.Ask)
	}
	return out
}

// DialogPlain is the plain message of a question: the same notes with the same paragraphs in one text. Without the paragraphs it would be
// easier than the conversation, and a model that loses the thread in a longer text would count as a fault of the engine.
func DialogPlain(suiteMajor, index int) string {
	d := DialogAt(suiteMajor, index/DialogQuestions)
	var b strings.Builder
	b.WriteString("Here are my notes in order, each with a paragraph that I want to keep:\n\n")
	for i, p := range d.kept() {
		fmt.Fprintf(&b, "Note %d: %s\nParagraph: %s\n\n", i+1, d.notes[i], p)
	}
	return b.String() + d.Questions[index%DialogQuestions].Ask
}

var numberWords = strings.Fields("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen")

func words(s string) []string {
	return strings.FieldsFunc(strings.ToLower(s), func(c rune) bool { return !unicode.IsLetter(c) && !unicode.IsDigit(c) && c != '_' })
}

// says reports whether text has value v as whole words, a number also when it is spelled out.
func says(text, v string) bool {
	have, want := words(text), words(v)
	for i := range len(have) - len(want) + 1 {
		if slices.Equal(have[i:i+len(want)], want) {
			return true
		}
	}
	n, err := strconv.Atoi(v)
	return err == nil && n < len(numberWords) && slices.Contains(have, numberWords[n])
}

// grade accepts the right value in any sentence, as long as no other value that the question could mean is there too.
func (q Question) grade(text string) string {
	old := q.old != "" && says(text, q.old)
	other := old || slices.ContainsFunc(q.others, func(o string) bool { return says(text, o) })
	switch {
	case strings.TrimSpace(text) == "":
		return ReasonEmpty
	case says(text, q.want) && other:
		return ReasonSeveral
	case says(text, q.want):
		return ""
	case old:
		return ReasonOld
	}
	return ReasonWrong
}
