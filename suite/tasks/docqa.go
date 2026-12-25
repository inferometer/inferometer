package tasks

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/inferometer/inferometer/suite/corpus"
)

// doc_qa: questions about a long real text (suite major 2). A document is prose from suite/corpus with 48 numbered
// "archive notes" between its paragraphs. The notes state facts about invented items, places and people; six facts are
// replaced by a later note. Ten questions in a row (index/docQuestions) share one document, and their prompts are the
// same up to the question, so an engine that keeps its prompt cache reads the document once.
//
// The facts to combine by difficulty: one / two / two of which one was replaced, or three / three with a replaced one,
// or a sum over all items of a place.

// docQuestions is the number of questions per document.
const docQuestions = 10

// docLevels is the difficulty of each question of a document. Difficulty 1, one fact, was right for every model in the
// earlier key lookup, so each document asks it only once.
var docLevels = [docQuestions]int{1, 2, 3, 4, 2, 3, 4, 2, 3, 4}

// docTokens is the size of the documents in tokens (chars/4). The set of facts has the same size in all of them.
var docTokens = []int{2048, 4096, 8192, 12288}

// DocOf identifies the document of a doc_qa item, and the approximate size of that document in tokens.
func DocOf(index int) (doc, tokens int) {
	doc = index / docQuestions
	return doc, docTokens[doc%len(docTokens)]
}

// None of these names occurs in the corpus (TestDocNamesAreNotInTheCorpus).
var (
	docStems   = []string{"Varnholt", "Quillon", "Osterby", "Halvik", "Brenmoor", "Tessaly", "Dunmarrow", "Kestrow", "Ilvane", "Morrowby", "Sandrik", "Pellimar", "Wyndrake", "Corvane", "Ashlund", "Feldrin"}
	docObjects = []string{"ledger", "seal", "lens", "chart", "urn", "loom"}
	docKinds   = []string{"depot", "vault", "annex", "lodge"}
	docFirst   = []string{"Ilse", "Tobin", "Mirela", "Anselm", "Odile", "Radek", "Signe", "Corin"}
	docLast    = []string{"Marrant", "Vargason", "Tolliver", "Brandsma", "Okonjo", "Halloway", "Ferrand", "Lindqvist", "Zamora", "Petrakis"}
)

const (
	docHead = "Below is a long text. Numbered archive notes are placed inside it. Only the notes state facts you need. " +
		"When two notes disagree about the same thing, the note with the higher number is right.\n\n--- TEXT START ---\n"
	docTail = "\n--- TEXT END ---\n\nQuestion: "
	docAsk  = "\n\nAnswer in at most three short sentences, then finish with `Final answer: <answer>`."
)

// docFact is one relation: an item is stored in a place, a place is run by a person, a person carries a badge, an item
// weighs some kilograms.
type docFact struct{ rel, key string }

// docWorld holds the facts of one document as they are after the corrections; old has the replaced values.
type docWorld struct {
	items, places, people []string
	now, old              map[docFact]string
}

func newDocWorld(r *RNG) *docWorld {
	w := &docWorld{now: map[docFact]string{}, old: map[docFact]string{}}
	stems := append([]string(nil), docStems...)
	shuffle(r, stems)
	for i, s := range stems[:9] { // five names belong to two items each: "the Varnholt ledger" and "the Varnholt seal"
		objects := append([]string(nil), docObjects...)
		shuffle(r, objects)
		w.items = append(w.items, "the "+s+" "+objects[0])
		if i < 5 {
			w.items = append(w.items, "the "+s+" "+objects[1])
		}
	}
	for _, s := range append(stems[9:14:14], stems[0]) { // one place shares its name with an item
		w.places = append(w.places, "the "+s+" "+pick(r, docKinds))
	}
	first, last := append([]string(nil), docFirst...), append([]string(nil), docLast...)
	shuffle(r, first)
	shuffle(r, last)
	for i := 0; i < 8; i++ { // two first names occur twice; surnames are unique
		w.people = append(w.people, first[i%6]+" "+last[i])
	}
	seen := map[string]bool{}
	fresh := func(draw func() string) string {
		for {
			if v := draw(); !seen[v] {
				seen[v] = true
				return v
			}
		}
	}
	for _, it := range w.items {
		w.now[docFact{"stored", it}] = pick(r, w.places)
		w.now[docFact{"weight", it}] = fresh(func() string { return strconv.Itoa(r.Range(11, 97)) })
	}
	for _, p := range w.people {
		w.now[docFact{"badge", p}] = fresh(func() string {
			const letters = "BCDFGHJKLMNPRSTVWXZ"
			return fmt.Sprintf("%c%c-%04d", letters[r.Intn(len(letters))], letters[r.Intn(len(letters))], r.Intn(10000))
		})
	}
	keepers := append([]string(nil), w.people...)
	shuffle(r, keepers)
	for i, p := range w.places {
		w.now[docFact{"keeper", p}] = keepers[i]
	}
	replace := func(rel string, keys, values []string, n int) {
		keys = append([]string(nil), keys...)
		shuffle(r, keys)
		for _, k := range keys[:n] {
			f := docFact{rel, k}
			v := pick(r, values)
			for v == w.now[f] || rel == "keeper" && w.runs(v) {
				v = pick(r, values)
			}
			w.old[f], w.now[f] = w.now[f], v
		}
	}
	replace("stored", w.items, w.places, 4)
	replace("keeper", w.places, w.people, 2)
	return w
}

func (w *docWorld) runs(person string) bool {
	return slices.ContainsFunc(w.places, func(p string) bool { return w.now[docFact{"keeper", p}] == person })
}

func (w *docWorld) stored(it string) string  { return w.now[docFact{"stored", it}] }
func (w *docWorld) keeper(p string) string   { return w.now[docFact{"keeper", p}] }
func (w *docWorld) badge(p string) string    { return w.now[docFact{"badge", p}] }
func (w *docWorld) moved(rel, k string) bool { return w.old[docFact{rel, k}] != "" }
func (w *docWorld) weight(it string) (kg int) {
	kg, _ = strconv.Atoi(w.now[docFact{"weight", it}])
	return kg
}

func docSentence(f docFact, value string, fix bool) string {
	key, now, start := strings.ToUpper(f.key[:1])+f.key[1:], "", ""
	if fix {
		now, start = "now ", "Correction: "
	}
	switch f.rel {
	case "stored":
		return start + key + " is " + now + "stored in " + value + "."
	case "keeper":
		return start + key + " is " + now + "run by " + value + "."
	case "weight":
		return key + " weighs " + value + " kilograms."
	}
	return key + " carries badge " + value + "."
}

// notes states every fact once in random order, and each correction somewhere after the note it corrects.
func (w *docWorld) notes(r *RNG) []string {
	type note struct {
		f     docFact
		value string
		fix   bool
	}
	var out, fixes []note
	add := func(rel string, keys []string) {
		for _, k := range keys {
			f := docFact{rel, k}
			if old := w.old[f]; old != "" {
				out, fixes = append(out, note{f, old, false}), append(fixes, note{f, w.now[f], true})
			} else {
				out = append(out, note{f, w.now[f], false})
			}
		}
	}
	add("stored", w.items)
	add("weight", w.items)
	add("keeper", w.places)
	add("badge", w.people)
	shuffle(r, out)
	shuffle(r, fixes)
	for _, x := range fixes {
		first := slices.IndexFunc(out, func(n note) bool { return n.f == x.f })
		out = slices.Insert(out, r.Range(first+1, len(out)), x)
	}
	text := make([]string, len(out))
	for i, n := range out {
		text[i] = fmt.Sprintf("Archive note %d: %s", i+1, docSentence(n.f, n.value, n.fix))
	}
	return text
}

// question draws one question of a difficulty that is not in used. ok is false when this world has none (left).
func (w *docWorld) question(r *RNG, d int, used map[string]bool) (q, answer string, ok bool) {
	for try := 0; try < 500; try++ {
		it, pl, who := pick(r, w.items), pick(r, w.places), pick(r, w.people)
		at := w.stored(it)
		fixes := 0 // replaced facts on the way from the item to its keeper
		if w.moved("stored", it) {
			fixes++
		}
		if w.moved("keeper", at) {
			fixes++
		}
		long := r.Chance(50)
		switch {
		case d == 1:
			switch r.Intn(3) {
			case 0:
				q, answer = "Which badge does "+who+" carry?", w.badge(who)
			case 1:
				if w.moved("stored", it) {
					continue
				}
				q, answer = "Where is "+it+" stored?", at
			default:
				q, answer = "How many kilograms does "+it+" weigh?", strconv.Itoa(w.weight(it))
			}
		case d == 2 || d == 3 && !long: // two facts; at difficulty 3 one of them was replaced
			if r.Chance(50) {
				if fixes != d-2 {
					continue
				}
				q, answer = "Who runs the place where "+it+" is stored?", w.keeper(at)
			} else {
				if w.moved("keeper", pl) != (d == 3) {
					continue
				}
				q, answer = "Which badge does the person who runs "+pl+" carry?", w.badge(w.keeper(pl))
			}
		case d == 3 || long: // three facts; at difficulty 4 at least one of them was replaced
			if (fixes > 0) != (d == 4) {
				continue
			}
			q, answer = "Which badge does the person who runs the place where "+it+" is stored carry?", w.badge(w.keeper(at))
		default: // a sum over 2 or 3 items; an item came to the place or left it
			n, sum, changed := 0, 0, false
			for _, x := range w.items {
				here := w.stored(x) == pl
				if here {
					n, sum = n+1, sum+w.weight(x)
				}
				changed = changed || w.moved("stored", x) && (here || w.old[docFact{"stored", x}] == pl)
			}
			if n < 2 || n > 3 || !changed {
				continue
			}
			q, answer = "What is the total weight in kilograms of all items that are stored in "+pl+"?", strconv.Itoa(sum)
		}
		if !used[q] {
			used[q] = true
			return q, answer, true
		}
	}
	return "", "", false
}

// docProse is the corpus in blocks of whole sentences of about 300 characters, so that notes can stand between them.
var docProse = sync.OnceValue(func() []string {
	var out []string
	for _, p := range strings.Split(corpus.Text(corpus.KindProse), "\n\n") {
		p = strings.TrimSpace(p)
		start := 0
		for i := 1; i+1 < len(p); i++ {
			if p[i] == ' ' && strings.IndexByte(".!?", p[i-1]) >= 0 && (p[i+1] == '"' || p[i+1] >= 'A' && p[i+1] <= 'Z') && i-start >= 300 {
				out = append(out, p[start:i])
				start = i + 1
			}
		}
		if start < len(p) {
			out = append(out, p[start:])
		}
	}
	return out
})

type document struct {
	prefix  string // the same for all its questions
	q       [docQuestions]string
	answers [docQuestions]string
}

func newDocument(doc int) document {
	r := NewRNG(SeedFor(2, "doc_qa document", doc))
	_, tokens := DocOf(doc * docQuestions)
	for {
		w := newDocWorld(r)
		out, used, full := document{}, map[string]bool{}, true
		for i := 0; i < docQuestions && full; i++ {
			out.q[i], out.answers[i], full = w.question(r, docLevels[i], used)
		}
		if !full {
			continue // a rare world, for example without a place that fits a sum
		}
		notes := w.notes(r)
		chars := 4*tokens - len(docHead)
		for _, n := range notes {
			chars -= len(n) + 2
		}
		prose := docProse()
		var body []string
		for at := r.Intn(len(prose)); chars > 0; at++ {
			if block := prose[at%len(prose)]; len(block) <= chars+200 {
				body = append(body, block)
				chars -= len(block) + 2
			}
		}
		// A note stands behind a block; blocks get more than one note only when there are fewer blocks than notes.
		behind := make([]int, len(notes))
		order := make([]int, len(body))
		for i := range order {
			order[i] = i
		}
		for i := range behind {
			if i%len(order) == 0 {
				shuffle(r, order)
			}
			behind[i] = order[i%len(order)]
		}
		slices.Sort(behind)
		var sb strings.Builder
		sb.WriteString(docHead)
		for i, k := 0, 0; i < len(body); i++ {
			if i > 0 {
				sb.WriteString("\n\n")
			}
			sb.WriteString(body[i])
			for ; k < len(notes) && behind[k] == i; k++ {
				sb.WriteString("\n\n" + notes[k])
			}
		}
		sb.WriteString(docTail)
		out.prefix = sb.String()
		return out
	}
}

// docQA is question index%docQuestions of its document. The document has its own seed.
func docQA(_ uint64, index int) Item {
	doc, _ := DocOf(index)
	d := newDocument(doc)
	i := index % docQuestions
	return Item{Prompt: d.prefix + d.q[i] + docAsk, Answer: d.answers[i]}
}

// ---------- grader ----------

var (
	docCodeRE  = regexp.MustCompile(`\b[A-Z]{2}-\d{4}\b`)
	docNumRE   = regexp.MustCompile(`[\w.,-]*\d[\w.,-]*`)
	docPlaceRE = regexp.MustCompile(`(?i)\b(` + strings.Join(docStems, "|") + `) (` + strings.Join(docKinds, "|") + `)\b`)
	docNotRE   = regexp.MustCompile(`(?i)\b(?:not|or)\b`)
)

// docAnswerIs reports whether an answer line names the right value and no other of its kind: one badge, one number, one
// place, or one person (by surname, which is unique; a first name must fit too).
func docAnswerIs(got, want string) bool {
	if m := v2NoteRE.FindStringSubmatch(got); m != nil { // "118 (34 + 56 + 28)"
		got = m[1]
	}
	if docNotRE.MatchString(got) {
		return false
	}
	named := func(vals []string, is func(string) bool) bool {
		return len(vals) > 0 && !slices.ContainsFunc(vals, func(v string) bool { return !is(v) })
	}
	if docCodeRE.MatchString(want) {
		return named(docCodeRE.FindAllString(strings.ToUpper(got), -1), func(v string) bool { return v == want })
	}
	if isDigits(want) {
		return named(docNumRE.FindAllString(got, -1), func(v string) bool { return Normalize(strings.TrimSuffix(v, "kg")) == want })
	}
	if place, ok := strings.CutPrefix(want, "the "); ok {
		return named(docPlaceRE.FindAllString(got, -1), func(v string) bool { return strings.EqualFold(v, place) })
	}
	first, last, _ := strings.Cut(want, " ")
	surname := false
	for _, w := range v2WordRE.FindAllString(got, -1) {
		is := func(n string) bool { return strings.EqualFold(n, w) }
		switch {
		case is(last):
			surname = true
		case slices.ContainsFunc(docLast, is), slices.ContainsFunc(docFirst, is) && !is(first):
			return false
		}
	}
	return surname
}
