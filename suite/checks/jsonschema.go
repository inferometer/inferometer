package checks

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
)

// The cases (jsonfill.go) are easy: the check is about the form, not about mental arithmetic.
const (
	jsonItems = 8
	// JSONMaxTokens is the token limit of one reply.
	JSONMaxTokens = 512
)

// field is one key of the object an item asks for.
type field struct {
	key, typ string // typ: string, integer, array or null (a string or null)
}

var keyLineRE = regexp.MustCompile(`(?m)^- "(\w+)": (.*)$`)

// form reads the keys and types from the list in the prompt.
func form(prompt string) (fs []field) {
	for _, m := range keyLineRE.FindAllStringSubmatchIndex(prompt, -1) {
		f, text := field{key: prompt[m[2]:m[3]], typ: "string"}, prompt[m[4]:m[5]]
		for _, t := range []string{"integer", "array"} {
			if strings.HasPrefix(text, t) {
				f.typ = t
			}
		}
		if strings.Contains(text, "or null") {
			f.typ = "null"
		}
		fs = append(fs, f)
	}
	return fs
}

// JSONRequest is the user message of case i. The plain message has the same text, without ResponseFormat.
func JSONRequest(suiteMajor, i int) string {
	return jsonItem(suiteMajor, i).Prompt + " Reply with the JSON object only."
}

// ResponseFormat is the response_format of case i. It is written by hand, not from a map: engines make the model write the keys
// in this order, which has to be the order of the prompt.
func ResponseFormat(suiteMajor, i int) json.RawMessage {
	fs := form(jsonItem(suiteMajor, i).Prompt)
	var props, need []string
	for _, f := range fs {
		t := fmt.Sprintf(`{"type":%q}`, f.typ)
		switch f.typ {
		case "null":
			t = `{"type":["string","null"]}`
		case "array":
			t = `{"type":"array","items":{"type":"string"}}`
		}
		props, need = append(props, quote(f.key)+":"+t), append(need, quote(f.key))
	}
	return json.RawMessage(fmt.Sprintf(`{"type":"json_schema","json_schema":{"name":"person","strict":true,"schema":{"type":"object","properties":{%s},"required":[%s],"additionalProperties":false}}}`,
		strings.Join(props, ","), strings.Join(need, ",")))
}

// fits reports whether v has the type of the field.
func (f field) fits(v any) bool {
	if f.typ == "null" {
		return v == nil || hasType(v, "string")
	}
	return hasType(v, f.typ)
}

// gradeJSON first checks the form, unless the engine was not asked to keep it, and then the values.
func gradeJSON(suiteMajor, i int, text string, plain bool) string {
	it := jsonItem(suiteMajor, i)
	if plain {
		if rightValues(it.Answer, text) {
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
	fs := form(it.Prompt)
	if len(got) != len(fs) {
		return ReasonSchemaIgnored
	}
	for _, f := range fs {
		if v, ok := got[f.key]; !ok || !f.fits(v) {
			return ReasonSchemaIgnored + ":" + f.key
		}
	}
	if rightValues(it.Answer, text) {
		return ""
	}
	want, _ := object(it.Answer)
	for _, f := range fs {
		if !sameJSON(want[f.key], got[f.key]) {
			return ReasonWrong + ":" + f.key
		}
	}
	return ReasonWrong
}
