package schema

import (
	"strings"
	"testing"
)

func TestEngineChecksValidate(t *testing.T) {
	skip, odd := SkipUnsupported, "tired"
	item := func(f func(*CheckItem)) *Run {
		it := CheckItem{Index: 3, Reply: CheckReply{Text: "Friday"}}
		f(&it)
		return &Run{EngineChecks: []EngineCheck{{ID: CheckDialog, Items: []CheckItem{it}}}}
	}
	long := strings.Repeat("x", MaxCheckTextBytes+1)
	for _, c := range []struct {
		name string
		run  *Run
		want string // part of the error; "" = no error about the checks
	}{
		{"answered and skipped", &Run{EngineChecks: []EngineCheck{{ID: CheckDialog, Items: []CheckItem{{Reply: CheckReply{Text: "x"}, Plain: &CheckReply{Error: CheckErrHTTP}}}}, {ID: CheckToolCalls, Skipped: &skip}}}, ""},
		{"tool call", item(func(i *CheckItem) { i.Reply = CheckReply{Calls: []CheckCall{{Name: "f", Arguments: "{"}}} }), ""},
		{"unknown check", &Run{EngineChecks: []EngineCheck{{ID: "poem", Skipped: &skip}}}, "engine_checks[0].id"},
		{"twice", &Run{EngineChecks: []EngineCheck{{ID: CheckDialog, Skipped: &skip}, {ID: CheckDialog, Skipped: &skip}}}, "listed twice"},
		{"nothing in it", &Run{EngineChecks: []EngineCheck{{ID: CheckDialog}}}, "engine_checks[0].items"},
		{"unknown skip", &Run{EngineChecks: []EngineCheck{{ID: CheckDialog, Skipped: &odd}}}, "engine_checks[0].skipped"},
		{"too many", &Run{EngineChecks: []EngineCheck{{ID: CheckDialog, Items: make([]CheckItem, 65)}}}, "at most 64"},
		{"same case twice", &Run{EngineChecks: []EngineCheck{{ID: CheckDialog, Items: make([]CheckItem, 2)}}}, "items[1].index"},
		{"negative index", item(func(i *CheckItem) { i.Index = -1 }), "items[0].index"},
		{"long reply", item(func(i *CheckItem) { i.Reply.Text = long }), "items[0].reply.text"},
		{"long plain reply", item(func(i *CheckItem) { i.Plain = &CheckReply{Text: long} }), "items[0].plain.text"},
		{"long arguments", item(func(i *CheckItem) { i.Reply.Calls = []CheckCall{{Arguments: long}} }), "calls[0].arguments"},
		{"many calls", item(func(i *CheckItem) { i.Reply.Calls = make([]CheckCall, 9) }), "reply.calls"},
		{"unknown error", item(func(i *CheckItem) { i.Reply = CheckReply{Error: "bored"} }), "reply.error"},
		{"error with a reply", item(func(i *CheckItem) { i.Reply.Error = CheckErrTimeout }), "reply.error"},
	} {
		got := ""
		if err := c.run.Validate(); err != nil {
			got = err.Error()
		}
		if c.want != "" && !strings.Contains(got, c.want) {
			t.Errorf("%s: %s, want an error about %s", c.name, got, c.want)
		}
		if c.want == "" && strings.Contains(got, "engine_checks") {
			t.Errorf("%s: %s", c.name, got)
		}
	}
	r := CheckReply{Text: long, Calls: make([]CheckCall, 20)}
	if r.Cap(); len(r.Text) != MaxCheckTextBytes || len(r.Calls) != MaxCheckCalls || !r.Cut {
		t.Errorf("capped to %d bytes, %d calls, cut %v", len(r.Text), len(r.Calls), r.Cut)
	}
}
