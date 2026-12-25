package checks

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"

	"github.com/inferometer/inferometer/suite/tasks"
)

// The JSON cases are the first items of the json_fill tasks of the two easy levels: the check is about the form, not about mental arithmetic.
const (
	jsonItems  = 8
	jsonFamily = "json_fill"
	// JSONMaxTokens is the token limit of one reply.
	JSONMaxTokens = 512
)

// field is one key of the object an item asks for. sub are the keys of a nested object, whose values are strings.
type field struct {
	key, typ string // typ: string, integer, boolean, array, object or null (a string or null)
	sub      []string
}

var (
	keyLineRE = regexp.MustCompile(`(?m)^- "(\w+)": (.*)$`)
	quotedRE  = regexp.MustCompile(`"(\w+)"`)
)

// form reads the keys and types from the list in the item's prompt. end is where the list ends.
func form(prompt string) (fs []field, end int) {
	for _, m := range keyLineRE.FindAllStringSubmatchIndex(prompt, -1) {
		f, text := field{key: prompt[m[2]:m[3]], typ: "string"}, prompt[m[4]:m[5]]
		for _, t := range []string{"integer", "boolean", "array", "object"} {
			if strings.HasPrefix(text, t) {
				f.typ = t
			}
		}
		if strings.Contains(text, "or null") {
			f.typ = "null"
		}
		if f.typ == "object" {
			for _, q := range quotedRE.FindAllStringSubmatch(text, -1) {
				f.sub = append(f.sub, q[1])
			}
		}
		fs, end = append(fs, f), m[1]
	}
	return fs, end
}

func jsonItem(suiteMajor, i int) tasks.Item {
	it, _ := tasks.ItemAt(suiteMajor, jsonFamily, i/2*4+i%2) // the levels take turns: 1 2 3 4 1 2 ...
	return it
}

// JSONRequest is the user message of case i: the task item, asking for the object alone. The plain message has the same text, without
// ResponseFormat.
func JSONRequest(suiteMajor, i int) string {
	p := jsonItem(suiteMajor, i).Prompt
	_, end := form(p)
	return p[:end] + "\n\nUse only the facts above and do not add other keys. Reply with the JSON object only."
}

// ResponseFormat is the response_format of case i. It is written by hand, not from a map: engines make the model write the keys
// in this order, which has to be the order of the prompt.
func ResponseFormat(suiteMajor, i int) json.RawMessage {
	fs, _ := form(jsonItem(suiteMajor, i).Prompt)
	object := func(keys, types []string) string {
		var props, need []string
		for i, k := range keys {
			props = append(props, quote(k)+":"+types[i])
			need = append(need, quote(k))
		}
		return fmt.Sprintf(`{"type":"object","properties":{%s},"required":[%s],"additionalProperties":false}`, strings.Join(props, ","), strings.Join(need, ","))
	}
	const str = `{"type":"string"}`
	var keys, types []string
	for _, f := range fs {
		t := fmt.Sprintf(`{"type":%q}`, f.typ)
		switch f.typ {
		case "null":
			t = `{"type":["string","null"]}`
		case "array":
			t = `{"type":"array","items":` + str + `}`
		case "object":
			t = object(f.sub, strings.Split(strings.Repeat(str+"\n", len(f.sub)), "\n"))
		}
		keys, types = append(keys, f.key), append(types, t)
	}
	return json.RawMessage(`{"type":"json_schema","json_schema":{"name":"person","strict":true,"schema":` + object(keys, types) + `}}`)
}

// fits reports whether v has the type of the field.
func (f field) fits(v any) bool {
	switch f.typ {
	case "null":
		return v == nil || hasType(v, "string")
	case "object":
		o, ok := v.(map[string]any)
		if !ok || len(o) != len(f.sub) {
			return false
		}
		for _, k := range f.sub {
			if !hasType(o[k], "string") {
				return false
			}
		}
		return true
	}
	return hasType(v, f.typ)
}

// gradeJSON first checks the form, unless the engine was not asked to keep it, and then the values like the task grader.
func gradeJSON(suiteMajor, i int, text string, plain bool) string {
	it := jsonItem(suiteMajor, i)
	if plain {
		if tasks.GradeAt(suiteMajor, 0, it, text) {
			return ""
		}
		return ReasonWrong
	}
	if strings.TrimSpace(text) == "" {
		return ReasonEmpty
	}
	got, ok := object(text)
	if !ok {
		return ReasonNotJSON
	}
	fs, _ := form(it.Prompt)
	if len(got) != len(fs) {
		return ReasonSchemaIgnored
	}
	for _, f := range fs {
		if v, ok := got[f.key]; !ok || !f.fits(v) {
			return ReasonSchemaIgnored + ":" + f.key
		}
	}
	if tasks.GradeAt(suiteMajor, 0, it, text) {
		return ""
	}
	want, _ := object(it.Answer)
	for _, f := range fs {
		one := func(m map[string]any) string { b, _ := json.Marshal(map[string]any{f.key: m[f.key]}); return string(b) }
		if !tasks.GradeAt(suiteMajor, 0, tasks.Item{Family: jsonFamily, Answer: one(want)}, one(got)) {
			return ReasonWrong + ":" + f.key
		}
	}
	return ReasonWrong
}
