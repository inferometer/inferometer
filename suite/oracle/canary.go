package oracle

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// Canary prompts: a pool of deterministic prompts, separate from the frozen 24 oracle prompts. A challenge
// seed selects CanaryCount of them per run. The server compares each run's canary outputs with the consensus
// of other runs of the same model variant, so a hand-made document cannot match without somebody having run
// that model. This raises the cost of faking an upload; it is not cryptographic proof.
//
// Every canary embeds high-entropy invented content (made-up names, places, objects, words, numbers) derived
// from (suite major, pool index), so memorized text cannot match and a valid answer must refer back to the
// prompt. Output validity gates (CanaryGate) stop trivial outputs (empty, refusals, loops, generic text) from
// counting as agreement.
//
// The pool is part of the suite: changing it requires a suite bump (schema.SuiteVersion "1.2" introduced this design).
const (
	CanaryPoolSize  = 300
	CanaryCount     = 4
	CanaryMaxTokens = 96
	// CanaryMinTokens: an output with fewer content tokens (reasoning stripped) fails the gate. Prompts ask for
	// several sentences so honest answers clear it comfortably.
	CanaryMinTokens = 24
)

// Canary is a canary prompt plus what a valid answer must reference.
type Canary struct {
	Prompt
	// Entities are the seeded strings of the prompt; a valid output must contain at least one (case-insensitive).
	Entities []string
}

type canaryRNG struct{ s uint64 }

func (r *canaryRNG) next() uint64 { // splitmix64
	r.s += 0x9e3779b97f4a7c15
	z := r.s
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}
func (r *canaryRNG) intn(n int) int { return int(r.next() % uint64(n)) }

var (
	onsets = []string{"br", "cl", "dr", "fl", "gr", "kr", "pl", "sk", "sn", "st", "tr", "v", "z", "m", "th", "qu", "j", "w", "h", "n"}
	vowels = []string{"a", "e", "i", "o", "u", "ae", "io", "ou"}
	codas  = []string{"n", "r", "l", "s", "th", "k", "m", "x", "rn", "ld", "sk", "v"}
	places = []string{"mere", "holt", "ford", "vale", "wick", "crag", "haven", "moor"}
	nouns  = []string{"lantern", "compass", "kettle", "violin", "ledger", "umbrella", "telescope", "satchel", "anchor", "mirror"}
	advs   = []string{"carefully", "reluctantly", "at dawn", "in silence", "before the storm", "with great care"}
)

func (r *canaryRNG) syl() string {
	return onsets[r.intn(len(onsets))] + vowels[r.intn(len(vowels))] + codas[r.intn(len(codas))]
}

func capw(s string) string { return strings.ToUpper(s[:1]) + s[1:] }

func (r *canaryRNG) word() string { return r.syl() + r.syl() }                            // invented word, ~10^7 space
func (r *canaryRNG) name() string { return capw(r.word()) + " " + capw(r.syl()+r.syl()) } // invented person
func (r *canaryRNG) place() string {
	return capw(r.word()) + places[r.intn(len(places))] // invented place, one token-ish word
}

// promptGenerations maps a suite major to the major whose oracle and canary prompts it uses. Suite 2 changed only the
// task items, so its outputs stay comparable with suite 1 outputs and with the reference packs built for suite 1.
var promptGenerations = map[int]int{1: 1, 2: 1}

func promptGeneration(suiteMajor int) int {
	if g, ok := promptGenerations[suiteMajor]; ok {
		return g
	}
	return suiteMajor
}

// SamePromptMajors lists the suite majors that share suiteMajor's oracle and canary prompts, in ascending order.
func SamePromptMajors(suiteMajor int) []int {
	out := []int{}
	for m := range promptGenerations {
		if promptGeneration(m) == promptGeneration(suiteMajor) {
			out = append(out, m)
		}
	}
	if len(out) == 0 {
		out = append(out, suiteMajor)
	}
	sort.Ints(out)
	return out
}

// CanaryFor returns pool prompt i (0 <= i < CanaryPoolSize) for a suite major. The ID is "c%03d".
func CanaryFor(suiteMajor, i int) Canary {
	if i < 0 {
		i = 0
	}
	i %= CanaryPoolSize
	r := &canaryRNG{s: 0xca9a41e5eed00000 + uint64(promptGeneration(suiteMajor))*0xa5a5a5a5 + uint64(i)*0x100000001b3}
	var user string
	var ents []string
	switch i % 5 {
	case 0: // story continuation with invented name, place and object
		name, place, obj := r.name(), r.place(), capw(r.word())
		user = fmt.Sprintf("Continue this story in three or four sentences, keeping every name: %s carried the %s %s to the town of %s, where", name, obj, nouns[r.intn(len(nouns))], place)
		ents = []string{strings.Fields(name)[0], place, obj}
	case 1: // arithmetic sequence with a stated rule
		start, mul, add := 10+r.intn(90), 2+r.intn(2), 1+r.intn(30)
		terms := []int{start}
		for k := 0; k < 6; k++ {
			terms = append(terms, terms[k]*mul+add)
		}
		user = fmt.Sprintf("Each term is the previous term times %d plus %d. The sequence starts %d, %d, %d, %d. Show your working step by step and give the next three terms.", mul, add, terms[0], terms[1], terms[2], terms[3])
		// Every term is seeded content. The answers alone were the only entities, so a model that spends the 96-token
		// canary budget showing its working never reached them and was gated as "no seeded entity" — which flagged
		// honest runs (three arithmetic canaries in one challenge is enough to flag a submission).
		for _, t := range terms {
			ents = append(ents, fmt.Sprint(t))
		}
	case 2: // rewrite an invented sentence
		name, obj := r.name(), capw(r.word())
		user = fmt.Sprintf("Rewrite this sentence in a formal register, then say in one more sentence what changed: \"%s fixed the %s %s %s.\"", name, obj, nouns[r.intn(len(nouns))], advs[r.intn(len(advs))])
		ents = []string{strings.Fields(name)[0], obj}
	case 3: // translate an invented sentence
		name, place := r.name(), r.place()
		lang := []string{"French", "German", "Spanish", "Italian"}[r.intn(4)]
		user = fmt.Sprintf("Translate into %s, then explain in English how you handled the invented names: \"%s walked from %s to the %s.\"", lang, name, place, nouns[r.intn(len(nouns))])
		ents = []string{strings.Fields(name)[0], place}
	default: // sort invented words
		var ws []string
		for k := 0; k < 6; k++ {
			ws = append(ws, r.word())
		}
		user = fmt.Sprintf("Sort these invented words alphabetically, then write one sentence that uses the first and the last of them: %s.", strings.Join(ws, ", "))
		ents = ws
	}
	p := Prompt{ID: fmt.Sprintf("c%03d", i), Category: "canary", Raw: user, Chat: []Message{{Role: "user", Content: user}}}
	return Canary{Prompt: p, Entities: ents}
}

// CanaryIndexes picks n distinct pool indexes as a pure function of the challenge seed.
func CanaryIndexes(seed uint64, n int) []int {
	r := &canaryRNG{s: seed ^ 0x5bd1e9955bd1e995}
	seen := map[int]bool{}
	var out []int
	for len(out) < n && len(out) < CanaryPoolSize {
		i := r.intn(CanaryPoolSize)
		if !seen[i] {
			seen[i] = true
			out = append(out, i)
		}
	}
	return out
}

// ---------- output validity gates ----------

// Gate failure reasons.
const (
	GateEmpty      = "too_short"
	GateRefusal    = "refusal"
	GateRepetition = "repetition"
	GateNoEntity   = "no_seeded_entity"
)

// MaxRepeatedFraction: more than this fraction of word 4-grams being repeats marks an output as a loop.
const MaxRepeatedFraction = 0.5

// refusalPatterns match refusals and boilerplate. An output matching any of them fails the gate (scores 0 and
// counts as a failed canary). They are deliberately conservative: all canaries are harmless requests.
var refusalPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)\bI (can'?t|cannot|can not|won'?t|am unable to|'m unable to|am not able to)\b`),
	regexp.MustCompile(`(?i)\bI'?m sorry\b`),
	regexp.MustCompile(`(?i)\bsorry,? (but )?I\b`),
	regexp.MustCompile(`(?i)\bas an? (ai|artificial intelligence|language model|llm)\b`),
	regexp.MustCompile(`(?i)\bI (do not|don'?t) (have|know|understand)\b`),
	regexp.MustCompile(`(?i)\bI apologi[sz]e\b`),
	regexp.MustCompile(`(?i)\bnot (appropriate|able) (for me )?to\b`),
}

var thinkRe = regexp.MustCompile(`(?s)<think>.*?</think>|<thinking>.*?</thinking>`)

// StripReasoning removes <think>…</think> blocks (and an unterminated leading <think>).
func StripReasoning(s string) string {
	s = thinkRe.ReplaceAllString(s, "")
	if i := strings.Index(s, "<think>"); i >= 0 {
		s = s[:i]
	}
	return strings.TrimSpace(s)
}

// RepeatedFraction is the fraction of word 4-grams that already occurred earlier in the text (0 for < 5 words).
func RepeatedFraction(s string) float64 {
	w := strings.Fields(strings.ToLower(s))
	if len(w) < 5 {
		return 0
	}
	seen := map[string]bool{}
	rep, total := 0, 0
	for i := 0; i+4 <= len(w); i++ {
		g := strings.Join(w[i:i+4], " ")
		total++
		if seen[g] {
			rep++
		}
		seen[g] = true
	}
	return float64(rep) / float64(total)
}

// CanaryGate reports whether a canary output is a valid answer. tokens is the completion token count (0 =
// unknown: chars/4 is used). ok=false comes with the failing reason; such an output scores 0 and counts as a
// failed canary rather than as agreement.
func CanaryGate(c Canary, text string, tokens int) (ok bool, reason string) {
	t := StripReasoning(text)
	n := len(t) / 4
	if tokens > 0 && StripReasoning(text) == strings.TrimSpace(text) { // token count is only trusted when nothing was stripped
		n = tokens
	}
	if n < CanaryMinTokens {
		return false, GateEmpty
	}
	for _, re := range refusalPatterns {
		if re.MatchString(t) {
			return false, GateRefusal
		}
	}
	if RepeatedFraction(t) > MaxRepeatedFraction {
		return false, GateRepetition
	}
	if len(c.Entities) > 0 {
		low := strings.ToLower(t)
		found := false
		for _, e := range c.Entities {
			if strings.Contains(low, strings.ToLower(e)) {
				found = true
				break
			}
		}
		if !found {
			return false, GateNoEntity
		}
	}
	return true, ""
}
