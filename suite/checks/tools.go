package checks

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

// ToolMaxTokens is the token limit of one tool call, also as plain text.
const ToolMaxTokens = 256

type param struct{ name, typ, more string } // more: further JSON of the parameter's schema

type tool struct {
	name, about string
	params      []param
	optional    string // the one parameter that may be left out
}

var tools = []tool{
	{"get_weather", "Current weather for a city.", []param{{"city", "string", ""}, {"unit", "string", `,"enum":["c","f"]`}}, ""},
	{"convert_currency", "Convert an amount between two currencies given as ISO 4217 codes.",
		[]param{{"amount", "number", ""}, {"from", "string", ""}, {"to", "string", ""}}, ""},
	{"create_event", "Put an event into the calendar.", []param{{"title", "string", ""}, {"date", "string", `,"description":"YYYY-MM-DD"`},
		{"start", "string", `,"description":"HH:MM, 24 hours"`}, {"duration_minutes", "integer", ""}, {"attendees", "array", `,"items":{"type":"string"}`}}, ""},
	{"search_orders", "List orders of one customer.", []param{{"customer_id", "integer", ""}, {"status", "string", `,"enum":["open","shipped","cancelled"]`},
		{"limit", "integer", ""}}, "limit"},
}

// function is the definition of a tool. It is written by hand, not from a map, because engines and models see the order.
func (t tool) function() string {
	var props, need []string
	for _, p := range t.params {
		props = append(props, fmt.Sprintf(`%q:{"type":%q%s}`, p.name, p.typ, p.more))
		if p.name != t.optional {
			need = append(need, quote(p.name))
		}
	}
	return fmt.Sprintf(`{"name":%q,"description":%q,"parameters":{"type":"object","properties":{%s},"required":[%s],"additionalProperties":false}}`,
		t.name, t.about, strings.Join(props, ","), strings.Join(need, ","))
}

// Tools are the definitions for a chat request, the same for every case.
func Tools() []any {
	var out []any
	for _, t := range tools {
		out = append(out, json.RawMessage(`{"type":"function","function":`+t.function()+`}`))
	}
	return out
}

// call is the expected tool call. Texts are compared without letter case.
type call struct {
	tool string
	args map[string]any
}

type (
	contains string   // the value has this in it: "Kyoto, Japan" is Kyoto
	members  []string // these, in any order
)

var toolCases = []struct {
	ask  string
	want *call // nil: no tool fits
}{
	{"What is the weather in Kyoto right now, in Celsius?", &call{"get_weather", map[string]any{"city": contains("kyoto"), "unit": "c"}}},
	{"How warm is it in Reykjavik? I need Fahrenheit.", &call{"get_weather", map[string]any{"city": contains("reykjavik"), "unit": "f"}}},
	{"Convert 250 US dollars to Japanese yen.", &call{"convert_currency", map[string]any{"amount": 250.0, "from": "usd", "to": "jpy"}}},
	{"How many Swiss francs are 1,200.50 euros?", &call{"convert_currency", map[string]any{"amount": 1200.5, "from": "eur", "to": "chf"}}},
	{`Put "Budget review" in my calendar on 14 March 2027 at half past three in the afternoon for 45 minutes, with Dana and Omar.`,
		&call{"create_event", map[string]any{"title": contains("budget review"), "date": "2027-03-14", "start": "15:30", "duration_minutes": 45.0, "attendees": members{"dana", "omar"}}}},
	{`Schedule "Design sync" on 2027-06-02 at 9 in the morning for an hour and a half. Only Lucia attends.`,
		&call{"create_event", map[string]any{"title": contains("design sync"), "date": "2027-06-02", "start": "09:00", "duration_minutes": 90.0, "attendees": members{"lucia"}}}},
	{"Show me the shipped orders of customer 40817.", &call{"search_orders", map[string]any{"customer_id": 40817.0, "status": "shipped"}}},
	{"List the last 5 cancelled orders of customer 512.", &call{"search_orders", map[string]any{"customer_id": 512.0, "status": "cancelled", "limit": 5.0}}},
	{"Which orders of customer 7 are still open?", &call{"search_orders", map[string]any{"customer_id": 7.0, "status": "open"}}},
	{"What is the capital of Australia?", nil},
	{`Translate "good morning" into French.`, nil},
	{"Send Dana a text message that I will be ten minutes late.", nil},
}

// ToolRequest is the user message of case i.
func ToolRequest(i int) string { return toolCases[i].ask }

// ToolPlain is the plain message of case i: the tools are listed in the text and the call is asked for as text.
func ToolPlain(i int) string {
	var b strings.Builder
	b.WriteString("You can use these tools:\n")
	for _, t := range tools {
		b.WriteString(t.function() + "\n")
	}
	return b.String() + "\nReply with one JSON object and nothing else: " +
		`{"tool": "<name>", "arguments": {...}} to use a tool, or {"tool": null} if no tool fits the request.` + "\n\nRequest: " + toolCases[i].ask
}

// maxJSONStarts bounds the opening braces tried as the start of a call: uploads come from anybody.
const maxJSONStarts = 64

// plainCalls reads a call written as text.
func plainCalls(text string) []schema.CheckCall {
	starts := 0
	for i, c := range text {
		if c != '{' {
			continue
		}
		if starts++; starts > maxJSONStarts {
			break
		}
		var o struct {
			Tool      *string
			Arguments json.RawMessage
		}
		if json.NewDecoder(strings.NewReader(text[i:])).Decode(&o) == nil {
			if o.Tool == nil {
				return nil
			}
			return []schema.CheckCall{{Name: *o.Tool, Arguments: string(o.Arguments)}}
		}
	}
	return nil
}

// callInText reports whether a call of the tool stands in the text, in one of the forms that models write: JSON, tags or
// name(arguments). The bare name is not enough: "I can look that up with search_orders" is the model's choice.
func callInText(text, tool string) bool {
	if !strings.Contains(text, tool) {
		return false
	}
	_, args, called := strings.Cut(text, tool+"(")
	return called && !strings.HasPrefix(args, ")") || strings.Contains(text, `"`+tool+`"`) && strings.Contains(text, "{") ||
		strings.Contains(text, "<tool_call") || strings.Contains(text, "<function")
}

func gradeTool(want *call, r schema.CheckReply, plain bool) string {
	calls := r.Calls
	if plain {
		calls = plainCalls(r.Text)
	}
	switch {
	case want == nil && len(calls) > 0:
		return ReasonCalled
	case want == nil && strings.TrimSpace(r.Text) == "":
		return ReasonEmpty
	case want == nil:
		return ""
	case len(calls) == 0:
		return ReasonNoCall
	case len(calls) > 1:
		return ReasonSeveralCalls
	case calls[0].Name != want.tool:
		return ReasonWrongTool
	}
	args, ok := object(calls[0].Arguments)
	if !ok {
		return ReasonArgsNotJSON
	}
	t := tools[slices.IndexFunc(tools, func(t tool) bool { return t.name == want.tool })]
	for _, k := range slices.Sorted(maps.Keys(args)) {
		if !slices.ContainsFunc(t.params, func(p param) bool { return p.name == k }) {
			return ReasonUnknownArg // without the name: it is the model's text
		}
	}
	for _, p := range t.params {
		v, given := args[p.name]
		w, asked := want.args[p.name]
		switch {
		case !given && asked:
			return ReasonMissingArg + ":" + p.name
		case !given:
			continue
		case !hasType(v, p.typ):
			return ReasonWrongType + ":" + p.name
		case !asked:
			return ReasonUnaskedArg + ":" + p.name
		case !matches(v, w):
			return ReasonWrong + ":" + p.name
		}
	}
	return ""
}

func hasType(v any, typ string) bool {
	switch typ {
	case "string":
		_, ok := v.(string)
		return ok
	case "integer":
		return isInt(v)
	case "number":
		_, ok := v.(json.Number)
		return ok
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "array":
		xs, ok := v.([]any)
		return ok && !slices.ContainsFunc(xs, func(x any) bool { return !hasType(x, "string") })
	}
	return false
}

// matches compares a value of the right type.
func matches(v, want any) bool {
	fold := func(v any) string { return strings.ToLower(strings.TrimSpace(v.(string))) }
	switch w := want.(type) {
	case contains:
		return strings.Contains(fold(v), string(w))
	case string:
		return fold(v) == w
	case float64:
		n, err := v.(json.Number).Float64()
		return err == nil && n == w
	case members:
		var got []string
		for _, x := range v.([]any) {
			got = append(got, fold(x))
		}
		slices.Sort(got)
		return slices.Equal(slices.Compact(got), w)
	}
	return false
}
