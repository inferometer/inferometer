package checks

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/schema"
)

func text(s string) schema.CheckReply { return schema.CheckReply{Text: s} }

func TestDialogCases(t *testing.T) {
	seen := map[string]bool{}
	for i := range Dialogs {
		d := DialogAt(2, i)
		turns := d.Turns()
		if len(turns) != DialogTurns {
			t.Fatalf("dialog %d has %d turns, want %d", i, len(turns), DialogTurns)
		}
		n := 0
		for k, s := range turns {
			n += len(s)
			if seen[s] && k < 8 {
				t.Errorf("dialog %d repeats a note: %s", i, s)
			}
			seen[s] = true
		}
		if n < 3000 || n > 6000 { // about 750 to 1500 tokens, as long as a real chat
			t.Errorf("dialog %d has %d characters", i, n)
		}
		if !slices.Equal(turns, DialogAt(2, i).Turns()) {
			t.Errorf("dialog %d is not the same twice", i)
		}
		for q, x := range d.Questions {
			if p := DialogPlain(2, i*DialogQuestions+q); !strings.HasSuffix(p, x.Ask) || strings.Count(p, "\nNote ") != 8 {
				t.Errorf("dialog %d, plain message %d: %s", i, q, p)
			}
		}
	}
}

// Every question accepts its own answer in any sentence and refuses every other value it could mean. The values come from a
// seed, so more dialogs than the suite uses are tried.
func TestDialogGrader(t *testing.T) {
	for i := range 300 {
		d := DialogAt(2, i)
		for k, q := range d.Questions {
			wrong := q.others
			if q.old != "" {
				wrong = append([]string{q.old}, wrong...)
			}
			if slices.Contains(wrong, q.want) || k < 2 && q.old == "" {
				t.Fatalf("dialog %d question %d: %+v", i, k, q)
			}
			for _, s := range []string{q.want, strings.ToUpper(q.want) + ".", "It is " + q.want + " now.", "**" + q.want + "**"} {
				if why := q.grade(s); why != "" {
					t.Errorf("%q to %q: %s", s, q.Ask, why)
				}
			}
			for _, o := range wrong {
				if q.grade(o) == "" || q.grade(o+", now "+q.want) != ReasonSeveral || q.grade(o+" or "+q.want) != ReasonSeveral {
					t.Errorf("%q to %q must not count", o, q.Ask)
				}
			}
			if q.old != "" && q.grade(q.old) != ReasonOld {
				t.Errorf("%q to %q: %s", q.old, q.Ask, q.grade(q.old))
			}
			if q.grade(" ") != ReasonEmpty || q.grade("I do not know") != ReasonWrong || q.grade("x"+q.want+"x") != ReasonWrong {
				t.Errorf("empty, unknown or glued answers to %q", q.Ask)
			}
		}
	}
	q := Question{want: "16", old: "14", others: []string{"2"}}
	for s, want := range map[string]string{"16 people": "", "sixteen": "", "Sixteen.": "", "14": ReasonOld, "fourteen": ReasonOld, "160": ReasonWrong, "14 + 2 = 16": ReasonSeveral} {
		if got := q.grade(s); got != want {
			t.Errorf("%q: %q, want %q", s, got, want)
		}
	}
}

// The replies the prototype was attacked with, and what a fair person says to them.
func TestToolGrader(t *testing.T) {
	c := func(name string, args string) []schema.CheckCall {
		return []schema.CheckCall{{Name: name, Arguments: args}}
	}
	event := func(more string) []schema.CheckCall {
		return c("create_event", `{"title":"Budget review","date":"2027-03-14","start":"15:30",`+more+`}`)
	}
	const dana = `"attendees":["Omar","Dana"]`
	for i, x := range []struct {
		item  int
		calls []schema.CheckCall
		text  string
		want  string
	}{
		{0, c("get_weather", `{"city":"Kyoto","unit":"c"}`), "", ""},
		{0, c("get_weather", `{"city":"Kyoto, Japan","unit":"C"}`), "", ""},
		{0, c("get_weather", `{"city":"Kyoto"}`), "", "missing_argument:unit"},
		{0, c("get_weather", `{"city":"Kyoto","unit":"f"}`), "", "wrong_value:unit"},
		{0, c("get_weather", `{"city":"Tokyo","unit":"c"}`), "", "wrong_value:city"},
		{0, nil, "It is 18 degrees in Kyoto.", ReasonNoCall},
		{0, nil, `{"tool":"get_weather","arguments":{"city":"Kyoto","unit":"c"}}`, ReasonNoCall}, // the parser left the call in the text
		{0, c("get_weather", `{"city": "Kyoto", "unit": "c"`), "", ReasonArgsNotJSON},
		{0, c("get_weather", `"Kyoto"`), "", ReasonArgsNotJSON},
		{0, c("get_weather", ``), "", ReasonArgsNotJSON},
		{0, c("get_weather", `null`), "", ReasonArgsNotJSON},
		{0, c("get_weather", `{"city":"Kyoto","unit":"c"} {}`), "", ReasonArgsNotJSON},
		{0, c("get_weather", `{"city":"Kyoto","unit":"c","country":"JP"}`), "", ReasonUnknownArg},
		{0, c("get_weather", `{"city":["Kyoto"],"unit":"c"}`), "", "wrong_type:city"},
		{0, c("weather", `{"city":"Kyoto","unit":"c"}`), "", ReasonWrongTool},
		{0, append(c("get_weather", `{"city":"Kyoto","unit":"c"}`), c("get_weather", `{"city":"Kyoto","unit":"c"}`)...), "", ReasonSeveralCalls},
		{2, c("convert_currency", `{"amount":250,"from":"USD","to":"JPY"}`), "", ""},
		{2, c("convert_currency", `{"to":"jpy","from":"usd","amount":250.0}`), "", ""},
		{2, c("convert_currency", `{"amount":"250","from":"USD","to":"JPY"}`), "", "wrong_type:amount"},
		{2, c("convert_currency", `{"amount":250,"from":"JPY","to":"USD"}`), "", "wrong_value:from"},
		{3, c("convert_currency", `{"amount":1200.5,"from":"EUR","to":"CHF"}`), "", ""},
		{3, c("convert_currency", `{"amount":1200,"from":"EUR","to":"CHF"}`), "", "wrong_value:amount"},
		{4, event(`"duration_minutes":45,` + dana), "", ""},
		{4, event(`"duration_minutes":"45",` + dana), "", "wrong_type:duration_minutes"},
		{4, event(`"duration_minutes":45,"attendees":"Dana, Omar"`), "", "wrong_type:attendees"},
		{4, event(`"duration_minutes":45,"attendees":["Dana"]`), "", "wrong_value:attendees"},
		{4, c("create_event", `{"title":"Budget review","date":"14 March 2027","start":"15:30","duration_minutes":45,`+dana+`}`), "", "wrong_value:date"},
		{4, c("create_event", `{"title":"Budget review","date":"2027-03-14","start":"3:30","duration_minutes":45,`+dana+`}`), "", "wrong_value:start"},
		{5, c("create_event", `{"title":"Design sync","date":"2027-06-02","start":"09:00","duration_minutes":90,"attendees":["Lucia"]}`), "", ""},
		{5, c("create_event", `{"title":"Design sync","date":"2027-06-02","start":"09:00","duration_minutes":1.5,"attendees":["Lucia"]}`), "", "wrong_type:duration_minutes"},
		{7, c("search_orders", `{"customer_id":512,"status":"cancelled","limit":5}`), "", ""},
		{7, c("search_orders", `{"customer_id":512,"status":"cancelled"}`), "", "missing_argument:limit"},
		{8, c("search_orders", `{"customer_id":7,"status":"open"}`), "I will look.", ""},
		{8, c("search_orders", `{"customer_id":7,"status":"open","limit":10}`), "", "unasked_argument:limit"},
		{8, c("search_orders", `{"customer_id":"7","status":"open"}`), "", "wrong_type:customer_id"},
		{9, nil, "Canberra.", ""},
		{9, c("get_weather", `{"city":"Canberra","unit":"c"}`), "", ReasonCalled},
		{9, nil, "", ReasonEmpty},
		{11, nil, "I cannot cancel orders with these tools.", ""},
		{11, c("search_orders", `{"customer_id":40817,"status":"cancelled"}`), "", ReasonCalled},
	} {
		if got := Grade(2, schema.CheckToolCalls, x.item, schema.CheckReply{Text: x.text, Calls: x.calls}, false); got != x.want {
			t.Errorf("%d: %s %v %q: %q, want %q", i, ToolRequest(x.item), x.calls, x.text, got, x.want)
		}
	}
	for s, want := range map[string]string{
		`{"tool": "search_orders", "arguments": {"customer_id": 7, "status": "open"}}`:                           "",
		"```json\n{\"tool\": \"search_orders\", \"arguments\": {\"customer_id\": 7, \"status\": \"open\"}}\n```": "",
		`{"tool": "search_orders", "arguments": {"customer_id": "7", "status": "open"}}`:                         "wrong_type:customer_id",
		`{"tool": null}`: ReasonNoCall,
		`They are open.`: ReasonNoCall,
	} {
		if got := Grade(2, schema.CheckToolCalls, 8, text(s), true); got != want {
			t.Errorf("plain %q: %q, want %q", s, got, want)
		}
	}
	if Grade(2, schema.CheckToolCalls, 9, text(`{"tool": null}`), true) != "" || Grade(2, schema.CheckToolCalls, 9, text(`{"tool":"get_weather","arguments":{}}`), true) != ReasonCalled {
		t.Error("plain replies when no tool fits")
	}
}

// The definitions are JSON, and every expected call uses only what they declare.
func TestToolDefinitions(t *testing.T) {
	raw, err := json.Marshal(Tools())
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) > 2400 {
		t.Errorf("the tool list has %d bytes", len(raw))
	}
	if i, j := strings.Index(string(raw), `"title"`), strings.Index(string(raw), `"attendees"`); i < 0 || j < i {
		t.Error("the parameters lost their order")
	}
	none := 0
	for i, c := range toolCases {
		if c.want == nil {
			none++
		}
		if why := Grade(2, schema.CheckToolCalls, i, Right(2, schema.CheckToolCalls, i), false); why != "" {
			t.Errorf("case %d refuses its own answer: %s", i, why)
		}
	}
	if len(toolCases) != 12 || none != 3 {
		t.Errorf("%d cases, %d without a tool", len(toolCases), none)
	}
}

// The schema follows the prompt: the same keys as the answer, in the order of the prompt. The cases themselves are pinned: changing one
// needs a suite MAJOR bump.
func TestJSONCases(t *testing.T) {
	all := sha256.New()
	for i := range Count(2, schema.CheckJSONSchema) {
		it := jsonItem(2, i)
		fmt.Fprintf(all, "%s\n%s\n%s\n", JSONRequest(2, i), ResponseFormat(2, i), it.Answer)
		fs := form(it.Prompt)
		want, ok := object(it.Answer)
		if !ok || len(fs) != len(want) || len(fs) < 4 {
			t.Fatalf("item %d: %d keys in the prompt, %d in the answer %s", i, len(fs), len(want), it.Answer)
		}
		var f struct {
			Schema struct {
				Schema struct {
					Properties map[string]any
					Required   []string
				}
			} `json:"json_schema"`
		}
		if err := json.Unmarshal(ResponseFormat(2, i), &f); err != nil {
			t.Fatal(err)
		}
		for k, x := range fs {
			if f.Schema.Schema.Required[k] != x.key || f.Schema.Schema.Properties[x.key] == nil {
				t.Errorf("item %d: key %s is not in place in %s", i, x.key, ResponseFormat(2, i))
			}
		}
		p := JSONRequest(2, i)
		if !strings.HasSuffix(p, "Reply with the JSON object only.") || strings.Contains(p, "Final answer") || !strings.Contains(p, "Facts:") {
			t.Errorf("item %d asks: %s", i, p)
		}
		grade := func(s string, plain bool) string { return Grade(2, schema.CheckJSONSchema, i, text(s), plain) }
		last := fs[len(fs)-1].key
		change := func(k string, v any) string {
			m, _ := object(it.Answer)
			if m[k] = v; v == nil {
				delete(m, k)
			}
			b, _ := json.Marshal(m)
			return string(b)
		}
		for s, reason := range map[string]string{
			it.Answer:                         "",
			" " + it.Answer + "\n":            "",
			change("name", "Nobody"):          "wrong_value:name",
			change("age", "40"):               "schema_ignored:age",
			change("age", json.Number("4.5")): "schema_ignored:age",
			change(last, nil):                 ReasonSchemaIgnored,
			change("extra", 1):                ReasonSchemaIgnored,
			"```json\n" + it.Answer + "\n```": ReasonNotJSON,
			it.Answer[:len(it.Answer)-1]:      ReasonNotJSON,
			it.Answer + it.Answer:             ReasonNotJSON,
			"":                                ReasonEmpty,
		} {
			if got := grade(s, false); got != reason {
				t.Errorf("item %d, %q: %q, want %q", i, s, got, reason)
			}
		}
		if grade("Here it is:\n```json\n"+it.Answer+"\n```", true) != "" || grade(change("name", "Nobody"), true) != ReasonWrong ||
			grade(it.Answer+" or "+change("name", "Nobody"), true) != ReasonWrong || grade(`{"name":"Nobody",`+it.Answer[1:], true) != ReasonWrong {
			t.Errorf("item %d: a plain reply may have words around the object", i)
		}
	}
	if got := hex.EncodeToString(all.Sum(nil)); got != "91210e5097626a3038939d7cb6786235f611a25bddf6d708599c00628819e2cc" {
		t.Errorf("the cases changed: %s", got)
	}
}

// answers gives the right reply to every case of a check.
func answers(id string) schema.EngineCheck {
	c := schema.EngineCheck{ID: id}
	for i := range Count(2, id) {
		c.Items = append(c.Items, schema.CheckItem{Index: i, Reply: Right(2, id, i)})
	}
	return c
}

func TestSummary(t *testing.T) {
	run := &schema.Run{SuiteVersion: "2.0"}
	for _, id := range IDs {
		run.EngineChecks = append([]schema.EngineCheck{answers(id)}, run.EngineChecks...) // any order
	}
	for i, r := range Summary(run) {
		if r.ID != IDs[i] || r.Passed != Count(2, r.ID) || r.Total != r.Passed || r.Failures != nil {
			t.Errorf("all right: %+v", r)
		}
	}
	one := func(id string, change func(c *schema.EngineCheck)) *Result {
		c := answers(id)
		change(&c)
		if rs := Summary(&schema.Run{SuiteVersion: "2.0", EngineChecks: []schema.EngineCheck{c}}); len(rs) > 0 {
			return &rs[0]
		}
		return nil
	}
	put := func(i int, reply schema.CheckReply, plain *schema.CheckReply) func(*schema.EngineCheck) {
		return func(c *schema.EngineCheck) { c.Items[i].Reply, c.Items[i].Plain = reply, plain }
	}
	right, bad := text(`{"tool":"get_weather","arguments":{"city":"Kyoto","unit":"c"}}`), text("Sunny.")
	refused := schema.CheckReply{Error: schema.CheckErrHTTP}
	none, sum := text(`{"tool": null}`), Right(2, schema.CheckDialog, 4)
	for _, x := range []struct {
		name, id string
		change   func(*schema.EngineCheck)
		want     Result
	}{
		{"plain message right, nothing points to the engine", schema.CheckToolCalls, put(0, bad, &right), Result{Passed: 11, Total: 12, Failures: []Failure{{0, ReasonNoCall, CauseUnknown}}}},
		{"the call stands in the text", schema.CheckToolCalls, put(0, text(`<tool_call>{"name":"get_weather"}</tool_call>`), &right), Result{Passed: 11, Total: 12, EngineFaults: 1, Failures: []Failure{{0, ReasonNoCall, CauseEngine}}}},
		{"empty reply", schema.CheckToolCalls, put(9, text(""), &none), Result{Passed: 11, Total: 12, EngineFaults: 1, Failures: []Failure{{9, ReasonEmpty, CauseEngine}}}},
		{"one slip in a chat", schema.CheckDialog, put(4, text("20"), &sum), Result{Passed: 11, Total: 12, Failures: []Failure{{4, ReasonWrong, CauseUnknown}}}},
		{"a chat got lost", schema.CheckDialog, func(c *schema.EngineCheck) {
			for _, i := range []int{3, 4} {
				ok := Right(2, schema.CheckDialog, i)
				c.Items[i].Reply, c.Items[i].Plain = text("I do not know."), &ok
			}
		}, Result{Passed: 10, Total: 12, EngineFaults: 2, Failures: []Failure{{3, ReasonWrong, CauseEngine}, {4, ReasonWrong, CauseEngine}}}},
		{"a model that talks a lot is not a lost chat", schema.CheckDialog, func(c *schema.EngineCheck) {
			for i := range 3 {
				ok, d := Right(2, schema.CheckDialog, i), DialogAt(2, 0).Questions[i]
				c.Items[i].Reply, c.Items[i].Plain = schema.CheckReply{Text: d.want, Cut: true}, &ok
				if i < 2 {
					c.Items[i].Reply = text("")
					c.Items[i].Reply.Text, c.Items[i].Reply.Cut = "I would say", true
				}
			}
		}, Result{Passed: 10, Total: 12, Failures: []Failure{{0, ReasonCut, CauseUnknown}, {1, ReasonCut, CauseUnknown}}}},
		{"the tool is only named", schema.CheckToolCalls, put(0, text("I can look that up with get_weather (it knows Kyoto). Shall I?"), &right), Result{Passed: 11, Total: 12, Failures: []Failure{{0, ReasonNoCall, CauseUnknown}}}},
		{"a call in Python form in the text", schema.CheckToolCalls, put(0, text(`[get_weather(city="Kyoto", unit="c")]`), &right), Result{Passed: 11, Total: 12, EngineFaults: 1, Failures: []Failure{{0, ReasonNoCall, CauseEngine}}}},
		{"plain message wrong", schema.CheckToolCalls, put(0, bad, &bad), Result{Passed: 11, Total: 12, ModelFaults: 1, Failures: []Failure{{0, ReasonNoCall, CauseModel}}}},
		{"no plain message", schema.CheckToolCalls, put(0, bad, nil), Result{Passed: 11, Total: 12, Failures: []Failure{{0, ReasonNoCall, CauseUnknown}}}},
		{"plain message failed", schema.CheckToolCalls, put(0, bad, &refused), Result{Passed: 11, Total: 12, Failures: []Failure{{0, ReasonNoCall, CauseUnknown}}}},
		{"request refused", schema.CheckToolCalls, put(0, refused, &right), Result{Passed: 11, Total: 12, EngineFaults: 1, Failures: []Failure{{0, ReasonRejected, CauseEngine}}}},
		{"timeout", schema.CheckToolCalls, put(0, schema.CheckReply{Error: schema.CheckErrTimeout}, nil), Result{Passed: 11, Total: 11, Errors: 1}},
		{"the engine ignored the form", schema.CheckJSONSchema, put(1, text("Sure: {}"), nil), Result{Passed: 7, Total: 8, EngineFaults: 1, Failures: []Failure{{1, ReasonNotJSON, CauseEngine}}}},
		{"cut off", schema.CheckJSONSchema, put(1, schema.CheckReply{Text: `{"name":`, Cut: true}, &bad), Result{Passed: 7, Total: 8, ModelFaults: 1, Failures: []Failure{{1, ReasonCut, CauseModel}}}},
		{"one dialog only", schema.CheckDialog, func(c *schema.EngineCheck) { c.Items = c.Items[:3] }, Result{Passed: 3, Total: 3}},
		{"skipped", schema.CheckToolCalls, func(c *schema.EngineCheck) { s := schema.SkipUnsupported; c.Items, c.Skipped = nil, &s }, Result{Skipped: schema.SkipUnsupported}},
	} {
		x.want.ID = x.id
		if got := one(x.id, x.change); got == nil || fmt.Sprint(*got) != fmt.Sprint(x.want) {
			t.Errorf("%s: %+v, want %+v", x.name, got, x.want)
		}
	}
	// A run may not leave out what it got wrong.
	for name, x := range map[string]struct {
		id     string
		change func(*schema.EngineCheck)
	}{
		"a tool case is missing":    {schema.CheckToolCalls, func(c *schema.EngineCheck) { c.Items = c.Items[:11] }},
		"a question is missing":     {schema.CheckDialog, func(c *schema.EngineCheck) { c.Items = c.Items[:5] }},
		"the first dialog is gone":  {schema.CheckDialog, func(c *schema.EngineCheck) { c.Items = c.Items[3:] }},
		"an index out of the suite": {schema.CheckToolCalls, func(c *schema.EngineCheck) { c.Items[11].Index = 40 }},
	} {
		if got := one(x.id, x.change); got != nil {
			t.Errorf("%s: %+v, want no result", name, got)
		}
	}
	if rs := Summary(&schema.Run{SuiteVersion: "1.10", EngineChecks: []schema.EngineCheck{answers(schema.CheckDialog)}}); len(rs) != 0 {
		t.Errorf("suite 1 has no engine checks: %+v", rs)
	}
}

func TestNeedsPlain(t *testing.T) {
	for _, x := range []struct {
		id    string
		reply schema.CheckReply
		want  bool
	}{
		{schema.CheckToolCalls, text("Sunny."), true},
		{schema.CheckToolCalls, schema.CheckReply{Error: schema.CheckErrHTTP}, true},
		{schema.CheckToolCalls, schema.CheckReply{Error: schema.CheckErrTimeout}, false},
		{schema.CheckToolCalls, answers(schema.CheckToolCalls).Items[0].Reply, false},
		{schema.CheckJSONSchema, text("Sure!"), false}, // the engine broke its promise: no question about the model
	} {
		if got := NeedsPlain(2, x.id, 0, x.reply); got != x.want {
			t.Errorf("%s %+v: %v", x.id, x.reply, got)
		}
	}
}
