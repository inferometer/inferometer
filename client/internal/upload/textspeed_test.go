package upload

import (
	"strings"
	"testing"

	"github.com/inferometer/inferometer/schema"
)

func TestTextSpeedLines(t *testing.T) {
	run := &schema.Run{TextSpeed: []schema.TextSpeed{{Kind: schema.TextJSON, TG: &schema.Stat{Median: 91.26, N: 1}}}, LongTasks: &schema.LongTasks{Tasks: []schema.LongTask{{ID: schema.LongFaults}}}}
	for range 5 {
		faults := &run.LongTasks.Tasks[0]
		faults.Rounds = append(faults.Rounds, schema.LongRound{Timing: &schema.ReplyTiming{GenTokens: 101, DecodeMs: 2000, InFlight: 4}})
	}
	got := strings.Join(TextSpeedLines(run), "|")
	if got != "test: json 91.3 t/s|tasks: faults 50.0 t/s (4 at once)" {
		t.Errorf("got %q", got)
	}
	if !strings.Contains(Preview(run, -1), "Text kinds: test: json") {
		t.Error("the preview does not show the speeds by kind of text")
	}
}
