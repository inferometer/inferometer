package schema

import (
	"strings"
	"testing"
)

func TestTextSpeedValidates(t *testing.T) {
	tg, skip := &Stat{Median: 80, Min: 80, Max: 80, N: 1}, SkipThinking
	good := TextSpeed{Kind: TextJSON, GenTokens: 256, TG: tg, TimingSource: "native", Draft: &DraftCounts{Offered: 200, Accepted: 180}}
	bad := func(f func(*TextSpeed)) *Run { x := good; f(&x); return &Run{TextSpeed: []TextSpeed{x}} }
	reply := func(tm ReplyTiming) *Run {
		return &Run{Tasks: &Tasks{Items: []TaskItem{{Family: "trace", Timing: &tm}}}}
	}
	for _, c := range []struct {
		name string
		run  *Run
		want string // part of the error; "" = no error about these fields
	}{
		{"measured and skipped", &Run{TextSpeed: []TextSpeed{good, {Kind: TextProse, Skipped: &skip}}}, ""},
		{"timed reply", reply(ReplyTiming{GenTokens: 90, DecodeMs: 900, InFlight: 4, Draft: &DraftCounts{Offered: 5, Accepted: 5}}), ""},
		{"unknown kind", bad(func(x *TextSpeed) { x.Kind = "poem" }), "text_speed[0].kind"},
		{"twice", &Run{TextSpeed: []TextSpeed{good, good}}, "listed twice"},
		{"no speed", bad(func(x *TextSpeed) { x.TG = nil }), "text_speed[0].tg"},
		{"more accepted than offered", bad(func(x *TextSpeed) { x.Draft = &DraftCounts{Offered: 1, Accepted: 2} }), "text_speed[0].draft.accepted"},
		{"contaminated without the check", bad(func(x *TextSpeed) { x.Contaminated = true }), "text_speed[0].contaminated"},
		{"no time", reply(ReplyTiming{GenTokens: 90, InFlight: 1}), "tasks.items[0].timing"},
		{"nobody in flight", reply(ReplyTiming{GenTokens: 90, DecodeMs: 1}), "timing.in_flight"},
	} {
		got := ""
		if err := c.run.Validate(); err != nil {
			got = err.Error()
		}
		if c.want != "" && !strings.Contains(got, c.want) {
			t.Errorf("%s: %s, want an error about %s", c.name, got, c.want)
		}
		if c.want == "" && (strings.Contains(got, "text_speed") || strings.Contains(got, "timing")) {
			t.Errorf("%s: %s", c.name, got)
		}
	}
}
