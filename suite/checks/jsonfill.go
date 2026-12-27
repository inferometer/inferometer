package checks

import (
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/inferometer/inferometer/suite/tasks"
)

// The JSON cases: facts about two people, and an object about one of them. The easy ones ask for the age from a year of birth and for the
// city from the latest of two moves. The others add 3 languages to sort and a key that must be null because no fact states it.

var (
	jsonNames  = []string{"Ana", "Bruno", "Chen", "Dalia", "Emre", "Farah", "Goran", "Hiro", "Ines", "Jonas"}
	jsonCities = []string{"Lisbon", "Osaka", "Nairobi", "Quito", "Tallinn", "Austin", "Pune", "Turin", "Hanoi", "Perth"}
	jsonJobs   = []string{"welder", "pilot", "nurse", "chef", "teacher", "plumber", "painter", "analyst"}
	jsonLangs  = []string{"Spanish", "Hindi", "Korean", "French", "Swahili", "Polish", "Greek", "Thai"}
)

// jsonCase is one case: the facts and the list of keys, and the right object.
type jsonCase struct {
	Prompt, Answer string
}

func one(r *tasks.RNG, xs []string) string { return xs[r.Intn(len(xs))] }

func withArticle(noun string) string {
	if strings.IndexByte("aeiou", noun[0]) >= 0 {
		return "an " + noun
	}
	return "a " + noun
}

// jsonItem is case i. Easy and harder ones take turns.
func jsonItem(suiteMajor, i int) jsonCase {
	r := tasks.NewRNG(tasks.SeedFor(suiteMajor, "json_fill", i/2*4+i%2))
	people := shuffled(r, jsonNames)
	name, rival := people[0], people[1]
	year := r.Range(2015, 2026)
	born, rivalBorn := year-r.Range(19, 74), year-r.Range(19, 74)
	for rivalBorn-born < 2 && born-rivalBorn < 2 {
		rivalBorn = year - r.Range(19, 74)
	}
	var values, keys, facts, own []string
	add := func(key, typ, value, fact string) {
		values = append(values, quote(key)+":"+value)
		keys = append(keys, fmt.Sprintf("- %q: %s", key, typ))
		if fact != "" {
			own = append(own, fact)
		}
	}
	add("name", "string", quote(name), "")
	add("age", fmt.Sprintf("integer, the age reached in %d", year), strconv.Itoa(year-born), fmt.Sprintf("%s was born in %d.", name, born))
	cities := shuffled(r, jsonCities)
	moved := year - r.Range(1, 4)
	add("city", fmt.Sprintf("string, the home city in %d", year), quote(cities[0]), fmt.Sprintf("%s moved to %s in %d.", name, cities[0], moved))
	job := one(r, jsonJobs)
	add("job", "string", quote(job), fmt.Sprintf("By trade, %s works as %s.", name, withArticle(job)))
	facts = append(facts,
		fmt.Sprintf("%s moved to %s in %d.", name, cities[1], moved-r.Range(1, 9)),
		fmt.Sprintf("%s lives in %s.", rival, cities[2]),
		fmt.Sprintf("By trade, %s works as %s.", rival, withArticle(one(r, jsonJobs))),
		fmt.Sprintf("%s was born in %d.", rival, rivalBorn))
	if i%2 == 1 {
		langs := shuffled(r, jsonLangs)
		sorted := slices.Sorted(slices.Values(langs[:3]))
		add("languages", "array of strings, sorted alphabetically", `["`+strings.Join(sorted, `","`)+`"]`,
			fmt.Sprintf("%s speaks %s, %s and %s.", name, langs[0], langs[1], langs[2]))
		facts = append(facts, fmt.Sprintf("%s speaks %s and %s.", rival, langs[3], langs[4]))
		add(one(r, []string{"email", "phone", "nickname"}), "string, or null when the facts do not state it", "null", "")
	}
	return jsonCase{
		Prompt: "Facts:\n- " + strings.Join(shuffled(r, append(facts, own...)), "\n- ") + "\n\nFill in a JSON object about " + name +
			" with exactly these keys and types:\n" + strings.Join(keys, "\n") + "\n\nUse only the facts above and do not add other keys.",
		Answer: "{" + strings.Join(values, ",") + "}",
	}
}

// ---------- values ----------

// maxStarts is how many opening braces of a reply are tried as the start of an object. Replies are untrusted: the work is bounded.
const maxStarts = 64

// findObject finds the first JSON object in s. unique is false when a key occurs twice in one object. rest is the text behind it.
func findObject(s string) (obj map[string]any, unique bool, rest string, ok bool) {
	for i, starts := 0, 0; i < len(s) && starts < maxStarts; i++ {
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

// sameJSON compares two decoded values. Letter case in strings does not count, and 45.0 is 45.
func sameJSON(a, b any) bool {
	switch x := a.(type) {
	case map[string]any:
		y, ok := b.(map[string]any)
		if !ok || len(x) != len(y) {
			return false
		}
		for k, v := range x {
			if w, ok := y[k]; !ok || !sameJSON(v, w) {
				return false
			}
		}
		return true
	case []any:
		y, ok := b.([]any)
		return ok && slices.EqualFunc(x, y, sameJSON)
	case json.Number:
		y, ok := b.(json.Number)
		return ok && tasks.Normalize(x.String()) == tasks.Normalize(y.String())
	case string:
		y, ok := b.(string)
		return ok && strings.ToLower(x) == strings.ToLower(y)
	}
	return a == b // true, false, null
}

// rightValues reports whether the first object of a reply is the wanted one. A second, different object on the same line leaves the choice
// to the reader, so it is wrong.
func rightValues(answer, reply string) bool {
	want, _ := object(answer)
	got, unique, rest, ok := findObject(reply)
	for line, _, _ := strings.Cut(rest, "\n"); ok; {
		if !unique || !sameJSON(want, got) {
			return false
		}
		if got, unique, line, ok = findObject(line); !ok {
			return true
		}
	}
	return false
}
