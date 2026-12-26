package tasks

import (
	"encoding/json"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// The grader of suite major 2 (BENCHMARK_SPEC §8.3). Major 1 keeps its own, frozen matching (tasks.go and the Grade
// methods of the families): nothing in this file may be called from there.

// ---------- finding the answer ----------

// v2DeniedRE keeps "No final answer: 43" and "not my final answer: 43" from being read as an answer. Any other text may
// stand before the marker: models write "Here is the final answer: 43".
var v2DeniedRE = regexp.MustCompile(`(?i)(?:\b(?:no|not|without)|n't)(?:\s+(?:a|the|my|our|yet))*\s*$`)

// Uploads come from anybody, so no reply may cost more than a scan or a few: the work that a reply can repeat is bounded.
// Real replies stay far below these limits.
const (
	maxUnwraps    = 8   // nested decorations around an answer
	maxDenial     = 100 // bytes read before a marker to find "not my"
	maxJSONStarts = 64  // opening braces tried as the start of an object
)

// answerAfter returns the text after the last "Final answer:" marker.
func answerAfter(output string) (string, bool) {
	const marker = "final answer"
	low := asciiLower(output)
	for end := len(low); ; {
		i := strings.LastIndex(low[:end], marker)
		if i < 0 {
			return "", false
		}
		j := i + len(marker)
		for j < len(output) && strings.IndexByte(" *_`\t", output[j]) >= 0 {
			j++
		}
		line := output[strings.LastIndexByte(output[:i], '\n')+1 : i]
		line = strings.TrimRight(line, " \t\r*_`#")
		line = line[max(0, len(line)-maxDenial):]
		if j < len(output) && output[j] == ':' && !v2DeniedRE.MatchString(line) {
			return output[j+1:], true
		}
		end = i
	}
}

var v2FenceRE = regexp.MustCompile("^\\s*```\\w*\\s*$")

// answerLines returns the answer: its first line and those that follow directly, without decoration and code fences.
// after is the text behind the first line.
func answerLines(rest string) (lines []string, after string) {
	for rest != "" {
		ln, tail, _ := strings.Cut(rest, "\n")
		c := cleanAnswer(ln)
		switch {
		case len(lines) == 0 && (c == "" || v2FenceRE.MatchString(ln)):
		case c == "" || v2FenceRE.MatchString(ln):
			return lines, after
		default:
			if lines = append(lines, c); len(lines) == 1 {
				after = tail
			}
		}
		rest = tail
	}
	return lines, after
}

// v2Dashes turns the minus sign and the other dashes that models write into "-".
var v2Dashes = strings.NewReplacer("−", "-", "–", "-", "‑", "-", "‐", "-")

var (
	v2TagRE     = regexp.MustCompile(`^<([A-Za-z0-9_ ,.-]+)>$`)
	v2TagPairRE = regexp.MustCompile(`^<[A-Za-z]+>(.*?)(?:</[A-Za-z]+>)?$`)
	v2BoxedRE   = regexp.MustCompile(`^\\(?:boxed|text|mathrm)\{(.*)\}$`)
	v2UnitRE    = regexp.MustCompile(`^([-+]?[0-9][0-9,]*)\s+[a-z ]+$`)
	// v2NoteRE is a remark in brackets after an answer: "3 days (2026-02-08 - 2026-02-05)".
	v2NoteRE = regexp.MustCompile(`^([^()]*[^()\s])\s*\([^()]*\)$`)
)

// unwrapAnswer removes decoration that a reply may put around a correct value: the angle brackets of the
// `<answer>` placeholder, a tag pair, TeX math delimiters and \boxed{}. It never changes the value itself.
func unwrapAnswer(s string) string {
	for range maxUnwraps {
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
			break
		}
		s = t
	}
	return s
}

// ---------- grading ----------

// gradeV2 is the major 2 grader. It tolerates decoration (a unit after a number, a remark in brackets, commas between
// sorted words, letter case in JSON values, another dash); a different value is always wrong.
func gradeV2(item Item, output string) bool {
	switch item.Family {
	case "constraints":
		return gradeConstraintsV2(item, output)
	case "json_fill":
		return gradeJSONV2(item, output)
	case "minutes":
		return gradeMinutes(item, output)
	}
	rest, ok := answerAfter(output)
	if !ok {
		return false
	}
	lines, after := answerLines(rest)
	if len(lines) == 0 {
		return false
	}
	if item.Family == "strings" && !isASCII(item.Answer) { // the line to copy
		return copied(unwrapAnswer(lines[0])) == item.Answer
	}
	got := v2Dashes.Replace(unwrapAnswer(lines[0]))
	switch {
	case got == "":
		return false
	case item.Family == "trace":
		want := traceAnswer(item.Answer)
		return traceAnswer(got) == want || traceAnswer(strings.Join(lines, " | ")) == want
	case item.Family == "doc_qa":
		return docAnswerIs(got, item.Answer) && !withdrawn(item, after)
	}
	return valueIs(item, got) && !withdrawn(item, after)
}

func valueIs(item Item, got string) bool {
	want := Normalize(item.Answer)
	if m := v2NoteRE.FindStringSubmatch(got); m != nil {
		got = cleanAnswer(m[1])
	}
	if item.Family == "strings" && strings.Contains(want, " ") { // a word list
		got = strings.Join(slices.DeleteFunc(strings.FieldsFunc(strings.ToLower(got), func(c rune) bool { return c == ',' || c == ';' || unicode.IsSpace(c) }),
			func(w string) bool { return w == "and" }), " ")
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

// traceAnswer brings the printed lines into one form: "4, [1, 2]", "4 \| [1,2]" and "4|[1, 2]" are the same output,
// and quotes around a printed string do not count.
func traceAnswer(s string) string {
	s = strings.NewReplacer(`\|`, "|", `\mid`, "|", "'", "", `"`, "").Replace(v2Dashes.Replace(s))
	i := strings.IndexByte(s, '[')
	if i < 0 {
		i = len(s)
	}
	s = strings.NewReplacer(",", "|", ";", "|").Replace(s[:i]) + s[i:]
	return strings.NewReplacer("||", "|", "],[", "]|[").Replace(normalizeTrace(s))
}

var (
	v2RetractRE = regexp.MustCompile(`(?im)^[ \t*_>]*(?:no[,.] |(?:wait|actually|correction|sorry|oops|hmm|hold on|let me (?:re-?check|double-check|recount|reconsider))\b)`)
	v2NumberRE  = regexp.MustCompile(`-?\d[\d,]*(?:\.\d+)?`)
	v2DateRE    = regexp.MustCompile(`\d{4}-\d{2}-\d{2}`)
	v2DayRE     = regexp.MustCompile(`(?i)\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b`)
	v2WordRE    = regexp.MustCompile(`[A-Za-z]+`)
)

// withdrawn reports that the reply takes its answer back: a later line starts with "Wait" or the like, and the last
// value named from there on is another one. A check that ends with the same value does no harm.
func withdrawn(item Item, after string) bool {
	loc := v2RetractRE.FindStringIndex(after)
	if loc == nil {
		return false
	}
	text := v2Dashes.Replace(after[loc[0]:])
	var re *regexp.Regexp
	known := func(string) bool { return true }
	_, isNum := normNumber(item.Answer)
	switch {
	case isNum:
		re = v2NumberRE
	case v2DateRE.MatchString(item.Answer):
		re = v2DateRE
	case v2DayRE.MatchString(item.Answer):
		re = v2DayRE
	case docCodeRE.MatchString(item.Answer):
		re = docCodeRE
	case item.Family == "logic_grid":
		re, known = v2WordRE, logicWord
	default:
		return false
	}
	vals := slices.DeleteFunc(re.FindAllString(text, -1), func(v string) bool { return !known(v) })
	return len(vals) > 0 && Normalize(vals[len(vals)-1]) != Normalize(item.Answer)
}

func logicWord(w string) bool {
	for _, n := range lgNames {
		if strings.EqualFold(n, w) {
			return true
		}
	}
	for _, t := range lgThemes {
		if slices.Contains(t.values, strings.ToLower(w)) {
			return true
		}
	}
	return false
}

func isASCII(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= utf8.RuneSelf {
			return false
		}
	}
	return true
}

// ---------- json_fill ----------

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

// jsonObject finds the first JSON object in s. unique is false when a key occurs twice in one object. rest is the text
// behind the object.
func jsonObject(s string) (obj map[string]any, unique bool, rest string, ok bool) {
	for i, starts := 0, 0; i < len(s) && starts < maxJSONStarts; i++ {
		if s[i] != '{' {
			continue
		}
		starts++
		dec := json.NewDecoder(strings.NewReader(s[i:]))
		dec.UseNumber()
		var m map[string]any
		if dec.Decode(&m) == nil {
			end := i + int(dec.InputOffset())
			return m, uniqueKeys(json.NewDecoder(strings.NewReader(s[i:end]))), s[end:], true
		}
	}
	return nil, false, "", false
}

// uniqueKeys reads one JSON value and reports whether no object in it repeats a key.
func uniqueKeys(dec *json.Decoder) bool {
	tok, err := dec.Token()
	if err != nil {
		return false
	}
	open, nested := tok.(json.Delim)
	if !nested {
		return true
	}
	seen := map[string]bool{}
	for dec.More() {
		if open == '{' {
			k, _ := dec.Token()
			key, _ := k.(string)
			if seen[key] {
				return false
			}
			seen[key] = true
		}
		if !uniqueKeys(dec) {
			return false
		}
	}
	_, err = dec.Token() // the closing bracket
	return err == nil
}

// gradeJSONV2 grades the object after the marker, else the first object of the reply (which covers a reply that is only
// a code block). A second, different object on the answer line leaves the choice to the reader, so it is wrong.
func gradeJSONV2(item Item, output string) bool {
	want, ok := firstJSONObject(item.Answer)
	if !ok {
		return false
	}
	right := func(got map[string]any, unique bool) bool { return unique && jsonEqual(foldJSON(want), foldJSON(got)) }
	marked, _ := answerAfter(output)
	got, unique, rest, ok := jsonObject(marked)
	if !ok {
		got, unique, rest, ok = jsonObject(output)
	}
	for line, _, _ := strings.Cut(rest, "\n"); ok; {
		if !right(got, unique) {
			return false
		}
		if got, unique, line, ok = jsonObject(line); !ok {
			return true
		}
	}
	return false
}

// ---------- constraints ----------

// countWordV2 counts a word in two ways: with and without its possessive ("echo's").
func countWordV2(text, w string) (all, plain int) {
	for _, x := range wordsOf(strings.ToLower(strings.ReplaceAll(text, "’", "'"))) {
		x = strings.Trim(x, "'")
		if x == w {
			all, plain = all+1, plain+1
		} else if strings.TrimSuffix(x, "'s") == w {
			all++
		}
	}
	return all, plain
}

// gradeConstraintsV2 checks every rule. Where two usual ways of counting differ, either is right: "store-bought" is one
// word between spaces and two words of letters, and "echo's" is or is not a use of "echo". A reply inside a code fence
// is not "only the text", so it is wrong.
func gradeConstraintsV2(it Item, out string) bool {
	rules := decodeRules(it.Answer)
	if len(rules) == 0 || strings.TrimSpace(out) == "" || strings.HasPrefix(strings.TrimSpace(out), "```") {
		return false
	}
	for _, r := range rules {
		if !r.checkV2(out) {
			return false
		}
	}
	return true
}

func (r rule) checkV2(out string) bool {
	spaced, letters := spacedWords(out), len(wordsOf(out))
	switch r.kind {
	case "max_words":
		n, _ := strconv.Atoi(r.param)
		return min(spaced, letters) <= n
	case "words_range":
		a, b, _ := strings.Cut(r.param, "-")
		lo, _ := strconv.Atoi(a)
		hi, _ := strconv.Atoi(b)
		return lo <= spaced && spaced <= hi || lo <= letters && letters <= hi
	case "word_exact":
		w, k, _ := strings.Cut(r.param, ":")
		n, _ := strconv.Atoi(k)
		all, plain := countWordV2(out, w)
		return all == n || plain == n
	case "keyword":
		all, _ := countWordV2(out, r.param)
		return all > 0
	case "forbidden":
		all, _ := countWordV2(out, r.param)
		return all == 0
	case "title": // at the start, as the rule says; major 1 accepts it anywhere
		return strings.HasPrefix(strings.TrimLeft(out, "#*_ \t\r\n"), "<<") && r.check(out)
	case "paragraphs": // a line such as "---" or an emoji is not a paragraph
		n, _ := strconv.Atoi(r.param)
		return len(slices.DeleteFunc(splitParagraphs(out), func(p string) bool { return len(wordsOf(p)) == 0 })) == n
	case "end_with": // whatever is no letter or digit may follow: a period, "…", an emoji
		t := strings.TrimRightFunc(strings.ToLower(out), func(c rune) bool { return !unicode.IsLetter(c) && !unicode.IsDigit(c) })
		before, ok := strings.CutSuffix(strings.Join(strings.Fields(t), " "), r.param)
		last, _ := utf8.DecodeLastRuneInString(before)
		return ok && (before == "" || !isWordRune(last) || last == '\'')
	}
	return r.check(out)
}

// spacedWords counts the words between spaces; a lone dash is none.
func spacedWords(s string) int {
	n := 0
	for _, w := range strings.Fields(s) {
		if len(wordsOf(w)) > 0 {
			n++
		}
	}
	return n
}
