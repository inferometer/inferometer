package tasks

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"
)

type jsonFill struct{}

func init() { Register(jsonFill{}) }

func (jsonFill) Name() string { return "json_fill" }

var (
	jfFirst  = []string{"Ana", "Bruno", "Chen", "Dalia", "Emre", "Farah", "Goran", "Hiro", "Ines", "Jonas"}
	jfCities = []string{"Lisbon", "Osaka", "Nairobi", "Quito", "Tallinn", "Austin", "Pune", "Turin", "Hanoi", "Perth"}
	jfJobs   = []string{"welder", "pilot", "nurse", "chef", "teacher", "plumber", "painter", "analyst"}
	jfLangs  = []string{"Spanish", "Hindi", "Korean", "French", "Swahili", "Polish", "Greek", "Thai"}
	jfDepts  = []string{"sales", "support", "design", "finance", "legal"}
)

type jfField struct {
	key  string
	typ  string // string, integer, boolean, array of strings
	json string // canonical JSON value
	fact string // sentence stating the fact
}

func jsonStr(s string) string { b, _ := json.Marshal(s); return string(b) }

func (jsonFill) Generate(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	name := pick(r, jfFirst)
	var fs []jfField
	fs = append(fs, jfField{"name", "string", jsonStr(name), fmt.Sprintf("The person is called %s.", name)})
	age := r.Range(19, 74)
	fs = append(fs, jfField{"age", "integer", strconv.Itoa(age), pick(r, []string{fmt.Sprintf("%s is %d years old.", name, age), fmt.Sprintf("Born %d years ago, %s is an adult.", age, name)})})
	city := pick(r, jfCities)
	fs = append(fs, jfField{"city", "string", jsonStr(city), fmt.Sprintf("%s lives in %s.", name, city)})
	extra := []func() jfField{
		func() jfField {
			j := pick(r, jfJobs)
			return jfField{"job", "string", jsonStr(j), fmt.Sprintf("By trade, %s works as a %s.", name, j)}
		},
		func() jfField {
			b := r.Chance(50)
			s := "does not own a car"
			if b {
				s = "owns a car"
			}
			return jfField{"has_car", "boolean", strconv.FormatBool(b), fmt.Sprintf("%s %s.", name, s)}
		},
		func() jfField {
			n := r.Range(0, 6)
			return jfField{"siblings", "integer", strconv.Itoa(n), fmt.Sprintf("%s has %d siblings.", name, n)}
		},
		func() jfField {
			a := pick(r, jfLangs)
			b := pick(r, jfLangs)
			for b == a {
				b = pick(r, jfLangs)
			}
			return jfField{"languages", "array of strings", "[" + jsonStr(a) + "," + jsonStr(b) + "]", fmt.Sprintf("%s speaks %s and %s, in that order of fluency.", name, a, b)}
		},
		func() jfField {
			b := r.Chance(50)
			s := "is not currently employed full time"
			if b {
				s = "is currently employed full time"
			}
			return jfField{"full_time", "boolean", strconv.FormatBool(b), fmt.Sprintf("%s %s.", name, s)}
		},
		func() jfField {
			dp := pick(r, jfDepts)
			return jfField{"department", "string", jsonStr(dp), fmt.Sprintf("The %s department is where %s sits.", dp, name)}
		},
	}
	idx := []int{0, 1, 2, 3, 4, 5}
	shuffle(r, idx)
	for _, i := range idx[:d] {
		fs = append(fs, extra[i]())
	}
	nested := ""
	if d >= 3 {
		zip := r.Range(10000, 99999)
		st := pick(r, []string{"Elm Street", "Mill Road", "Harbor Lane", "Pine Avenue"})
		no := r.Range(1, 200)
		nested = fmt.Sprintf(`"address":{"street":%s,"zip":%s}`, jsonStr(strconv.Itoa(no)+" "+st), jsonStr(strconv.Itoa(zip)))
		fs = append(fs, jfField{"address", "object with string fields \"street\" and \"zip\"", "", fmt.Sprintf("The home address is %d %s, postal code %d.", no, st, zip)})
	}
	// canonical answer: keys sorted
	sorted := append([]jfField(nil), fs...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].key < sorted[j].key })
	var parts []string
	for _, f := range sorted {
		if f.key == "address" {
			parts = append(parts, nested)
		} else {
			parts = append(parts, jsonStr(f.key)+":"+f.json)
		}
	}
	answer := "{" + strings.Join(parts, ",") + "}"
	// prompt: facts shuffled, schema in field order
	facts := make([]string, len(fs))
	for i, f := range fs {
		facts[i] = f.fact
	}
	shuffle(r, facts)
	var sb strings.Builder
	sb.WriteString("Facts:\n")
	for _, f := range facts {
		sb.WriteString("- " + f + "\n")
	}
	sb.WriteString("\nFill in a JSON object with exactly these keys and types:\n")
	for _, f := range fs {
		fmt.Fprintf(&sb, "- \"%s\": %s\n", f.key, f.typ)
	}
	sb.WriteString("\nUse only the facts above and do not add other keys. Reply with the JSON object, then end with `Final answer:` followed by the same JSON object on a single line.")
	return Item{Family: "json_fill", Difficulty: d, Prompt: sb.String(), Answer: answer, MaxTokens: 256}
}

// firstJSONObject finds the first decodable JSON object in s.
func firstJSONObject(s string) (map[string]any, bool) {
	for i := 0; i < len(s); i++ {
		if s[i] != '{' {
			continue
		}
		dec := json.NewDecoder(bytes.NewReader([]byte(s[i:])))
		dec.UseNumber()
		var m map[string]any
		if err := dec.Decode(&m); err == nil {
			return m, true
		}
	}
	return nil, false
}

func jsonEqual(a, b any) bool {
	switch x := a.(type) {
	case map[string]any:
		y, ok := b.(map[string]any)
		if !ok || len(x) != len(y) {
			return false
		}
		for k, v := range x {
			w, ok := y[k]
			if !ok || !jsonEqual(v, w) {
				return false
			}
		}
		return true
	case []any:
		y, ok := b.([]any)
		if !ok || len(x) != len(y) {
			return false
		}
		for i := range x {
			if !jsonEqual(x[i], y[i]) {
				return false
			}
		}
		return true
	case json.Number:
		y, ok := b.(json.Number)
		if !ok {
			return false
		}
		nx, ok1 := normNumber(x.String())
		ny, ok2 := normNumber(y.String())
		return ok1 && ok2 && nx == ny
	case string:
		y, ok := b.(string)
		return ok && x == y
	case bool:
		y, ok := b.(bool)
		return ok && x == y
	case nil:
		return b == nil
	}
	return false
}

func (jsonFill) Grade(it Item, out string) bool {
	want, ok := firstJSONObject(it.Answer)
	if !ok {
		return false
	}
	got, ok := jsonReply(out)
	return ok && jsonEqual(want, got)
}

// jsonReply is the object a reply gives: the first one after the last "Final answer:" marker, else the first one in
// the whole reply (which covers fenced code blocks).
func jsonReply(out string) (map[string]any, bool) {
	if i := strings.LastIndex(asciiLower(out), "final answer"); i >= 0 {
		if got, ok := firstJSONObject(out[i:]); ok {
			return got, true
		}
	}
	return firstJSONObject(out)
}
