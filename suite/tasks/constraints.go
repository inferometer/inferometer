package tasks

import (
	"fmt"
	"strconv"
	"strings"
	"unicode"
)

// constraints: IFEval-style verifiable instructions. Item.Answer is the encoded rule
// list ("kind[:param];kind[:param]"), and Grade runs the checkers on the whole output
// (this family does NOT use "Final answer:").

type constraintsFamily struct{}

func init() { Register(constraintsFamily{}) }

func (constraintsFamily) Name() string { return "constraints" }

var (
	cTopics    = []string{"a rainy morning in a small town", "learning to ride a bicycle", "a lighthouse keeper", "the first day at a new school", "a busy night market", "an old library", "a long train journey", "baking bread at home"}
	cForbidden = []string{"very", "really", "just", "thing", "good", "nice", "also", "many"}
	cKeywords  = []string{"harvest", "lantern", "compass", "orchard", "meadow", "signal"}
	cFreq      = []string{"echo", "spark", "stone", "cloud"}
	cEnds      = []string{"that is all", "thank you for reading", "see you soon", "the end"}
	cStarts    = []string{"today", "imagine", "often", "perhaps"}
	cFiller    = []string{"the", "river", "moves", "slowly", "under", "old", "bridges", "while", "people", "walk", "along", "quiet", "paths", "and", "watch", "light", "change", "over", "calm", "water", "a", "soft", "wind", "follows", "them", "home"}
	cGroups    = []string{"length", "case", "structure", "start", "forbid", "keyword", "end", "punct", "freq"}
)

type rule struct{ kind, param string }

func encodeRules(rs []rule) string {
	parts := make([]string, len(rs))
	for i, r := range rs {
		if r.param == "" {
			parts[i] = r.kind
		} else {
			parts[i] = r.kind + ":" + r.param
		}
	}
	return strings.Join(parts, ";")
}

func decodeRules(s string) []rule {
	var rs []rule
	for _, p := range strings.Split(s, ";") {
		if p == "" {
			continue
		}
		k, v, _ := strings.Cut(p, ":")
		rs = append(rs, rule{k, v})
	}
	return rs
}

func (r rule) describe() string {
	switch r.kind {
	case "min_words":
		return fmt.Sprintf("Use at least %s words.", r.param)
	case "max_words":
		return fmt.Sprintf("Use at most %s words.", r.param)
	case "lowercase":
		return "Write entirely in lowercase letters (no capital letters at all)."
	case "uppercase":
		return "WRITE ENTIRELY IN UPPERCASE LETTERS."
	case "bullets":
		return fmt.Sprintf("Include exactly %s bullet points, each on its own line starting with \"- \".", r.param)
	case "paragraphs":
		return fmt.Sprintf("Write exactly %s paragraphs, separated by a blank line.", r.param)
	case "forbidden":
		return fmt.Sprintf("Do not use the word \"%s\".", r.param)
	case "keyword":
		return fmt.Sprintf("Include the word \"%s\".", r.param)
	case "end_with":
		return fmt.Sprintf("End the text with the exact phrase \"%s\" (a final period is allowed).", r.param)
	case "no_commas":
		return "Do not use any commas."
	case "title":
		return "Start with a title wrapped in double angle brackets, like <<title>>."
	case "start_with":
		return fmt.Sprintf("Begin the text with the word \"%s\".", r.param)
	case "word_freq":
		w, k, _ := strings.Cut(r.param, ":")
		return fmt.Sprintf("Use the word \"%s\" at least %s times.", w, k)
	}
	return ""
}

func isWordRune(c rune) bool { return unicode.IsLetter(c) || unicode.IsDigit(c) || c == '\'' }

func wordsOf(s string) []string {
	return strings.FieldsFunc(s, func(c rune) bool { return !isWordRune(c) })
}

func countWord(text, w string) int {
	n := 0
	for _, x := range wordsOf(strings.ToLower(text)) {
		if x == w {
			n++
		}
	}
	return n
}

func (r rule) check(text string) bool {
	switch r.kind {
	case "min_words":
		n, _ := strconv.Atoi(r.param)
		return len(wordsOf(text)) >= n
	case "max_words":
		n, _ := strconv.Atoi(r.param)
		return len(wordsOf(text)) <= n
	case "lowercase":
		return text == strings.ToLower(text)
	case "uppercase":
		return text == strings.ToUpper(text)
	case "bullets":
		n, _ := strconv.Atoi(r.param)
		c := 0
		for _, ln := range strings.Split(text, "\n") {
			t := strings.TrimSpace(ln)
			if strings.HasPrefix(t, "- ") || strings.HasPrefix(t, "* ") {
				c++
			}
		}
		return c == n
	case "paragraphs":
		n, _ := strconv.Atoi(r.param)
		c := 0
		for _, p := range splitParagraphs(text) {
			if strings.TrimSpace(p) != "" {
				c++
			}
		}
		return c == n
	case "forbidden":
		return countWord(text, r.param) == 0
	case "keyword":
		return countWord(text, r.param) >= 1
	case "end_with":
		t := strings.ToLower(strings.TrimRight(strings.TrimSpace(text), " \n\t.!?\"'*"))
		return strings.HasSuffix(t, r.param)
	case "no_commas":
		return !strings.Contains(text, ",") && !strings.Contains(text, "，")
	case "title":
		i := strings.Index(text, "<<")
		if i < 0 {
			return false
		}
		j := strings.Index(text[i+2:], ">>")
		return j > 0 && strings.TrimSpace(text[i+2:i+2+j]) != ""
	case "start_with":
		w := wordsOf(text)
		return len(w) > 0 && strings.ToLower(w[0]) == r.param
	case "word_freq":
		w, k, _ := strings.Cut(r.param, ":")
		n, _ := strconv.Atoi(k)
		return countWord(text, w) >= n
	}
	return false
}

func splitParagraphs(text string) []string {
	var out []string
	var cur []string
	for _, ln := range strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n") {
		if strings.TrimSpace(ln) == "" {
			if len(cur) > 0 {
				out = append(out, strings.Join(cur, "\n"))
				cur = nil
			}
			continue
		}
		cur = append(cur, ln)
	}
	if len(cur) > 0 {
		out = append(out, strings.Join(cur, "\n"))
	}
	return out
}

func (constraintsFamily) Generate(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	nrules := 2
	if d >= 3 {
		nrules = 3
	}
	groups := append([]string(nil), cGroups...)
	shuffle(r, groups)
	groups = groups[:nrules]
	var rules []rule
	for _, g := range groups {
		switch g {
		case "length":
			if r.Chance(50) {
				rules = append(rules, rule{"min_words", strconv.Itoa(pick(r, []int{30, 40, 50, 60}))})
			} else {
				rules = append(rules, rule{"max_words", strconv.Itoa(pick(r, []int{30, 40, 50}))})
			}
		case "case":
			rules = append(rules, rule{pick(r, []string{"lowercase", "uppercase"}), ""})
		case "structure":
			if r.Chance(50) {
				rules = append(rules, rule{"bullets", strconv.Itoa(r.Range(2, 5))})
			} else {
				rules = append(rules, rule{"paragraphs", strconv.Itoa(r.Range(2, 4))})
			}
		case "start":
			if r.Chance(50) {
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
			rules = append(rules, rule{"word_freq", pick(r, cFreq) + ":" + strconv.Itoa(r.Range(2, 3))})
		}
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "Write a short text about %s. Follow ALL of these rules:\n", pick(r, cTopics))
	for i, ru := range rules {
		fmt.Fprintf(&sb, "%d. %s\n", i+1, ru.describe())
	}
	sb.WriteString("\nOutput only the text itself, with no preamble and no explanation.")
	return Item{Family: "constraints", Difficulty: d, Prompt: sb.String(), Answer: encodeRules(rules), MaxTokens: 256}
}

func (constraintsFamily) Grade(it Item, out string) bool {
	rules := decodeRules(it.Answer)
	if len(rules) == 0 || strings.TrimSpace(out) == "" {
		return false
	}
	for _, r := range rules {
		if !r.check(out) {
			return false
		}
	}
	return true
}

// ConstraintsReference builds a deterministic text that satisfies every rule of a
// constraints item. It exists so tests (and server sanity checks) can prove the
// checkers accept a compliant answer.
func ConstraintsReference(it Item) string {
	rules := decodeRules(it.Answer)
	get := func(kind string) (string, bool) {
		for _, r := range rules {
			if r.kind == kind {
				return r.param, true
			}
		}
		return "", false
	}
	var head, tail []string // head words (start), tail = end phrase words
	var mid []string
	title := ""
	if _, ok := get("title"); ok {
		title = "<<a quiet morning>>"
	}
	titleWords := 0
	if title != "" {
		titleWords = 3
	}
	if w, ok := get("start_with"); ok {
		head = []string{w}
	}
	if w, ok := get("keyword"); ok {
		mid = append(mid, "the", w, "stays")
	}
	freq, ok := get("word_freq")
	if !ok {
		freq, ok = get("word_exact")
	}
	if ok {
		w, k, _ := strings.Cut(freq, ":")
		n, _ := strconv.Atoi(k)
		for i := 0; i < n; i++ {
			mid = append(mid, w)
		}
	}
	if p, ok := get("end_with"); ok {
		tail = strings.Fields(p)
	}
	target := 24
	if p, ok := get("min_words"); ok {
		n, _ := strconv.Atoi(p)
		if n+2 > target {
			target = n + 2
		}
	}
	if p, ok := get("max_words"); ok {
		n, _ := strconv.Atoi(p)
		if n-2 < target {
			target = n - 2
		}
	}
	if p, ok := get("words_range"); ok {
		lo, _, _ := strings.Cut(p, "-")
		n, _ := strconv.Atoi(lo)
		target = n + 5
	}
	words := append(append([]string(nil), head...), mid...)
	fill := target - titleWords - len(words) - len(tail)
	for i := 0; i < fill; i++ {
		words = append(words, cFiller[i%len(cFiller)])
	}
	for len(words) < 8 { // structure rules need a few words to split
		words = append(words, "calm")
	}
	words = append(words, tail...)

	var text string
	if p, ok := get("bullets"); ok {
		n, _ := strconv.Atoi(p)
		intro := 3
		var lines []string
		lines = append(lines, strings.Join(words[:intro], " ")+".")
		rest := words[intro:]
		per := len(rest) / n
		for i := 0; i < n; i++ {
			lo, hi := i*per, (i+1)*per
			if i == n-1 {
				hi = len(rest)
			}
			lines = append(lines, "- "+strings.Join(rest[lo:hi], " ")+".")
		}
		text = strings.Join(lines, "\n")
	} else if p, ok := get("paragraphs"); ok {
		n, _ := strconv.Atoi(p)
		per := len(words) / n
		var paras []string
		for i := 0; i < n; i++ {
			lo, hi := i*per, (i+1)*per
			if i == n-1 {
				hi = len(words)
			}
			paras = append(paras, strings.Join(words[lo:hi], " ")+".")
		}
		text = strings.Join(paras, "\n\n")
	} else {
		text = strings.Join(words, " ") + "."
	}
	if title != "" {
		text = title + "\n" + text
	}
	if _, ok := get("uppercase"); ok {
		text = strings.ToUpper(text)
	}
	return text
}
