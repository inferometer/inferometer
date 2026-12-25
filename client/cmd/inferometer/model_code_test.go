package main

import (
	"bufio"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/schema"
)

func TestAllowModelCode(t *testing.T) {
	for _, c := range []struct {
		name, input string
		o           runOpts
		want, asked bool
	}{
		{"flag", "", runOpts{profile: "full", runModelCode: true}, true, false},
		{"--yes is not a yes to this", "", runOpts{profile: "full", yes: true}, false, false},
		{"--yes with the flag", "", runOpts{profile: "full", yes: true, runModelCode: true}, true, false},
		{"answered yes", "y\n", runOpts{profile: "full"}, true, true},
		{"Enter", "\n", runOpts{profile: "full"}, false, true},
		{"no terminal", "", runOpts{profile: "full"}, false, true},
		{"unclear answer", "yup\n", runOpts{profile: "full"}, false, true},
		{"no coding tasks in this profile", "y\n", runOpts{profile: "standard", runModelCode: true}, false, false},
	} {
		var w strings.Builder
		got := allowModelCode(bufio.NewReader(strings.NewReader(c.input)), &w, c.o)
		asked := strings.Contains(w.String(), "written by the model will then run on this PC")
		if got != c.want || asked != c.asked {
			t.Errorf("%s: allowed=%v asked=%v; want %v %v\n%s", c.name, got, asked, c.want, c.asked, w.String())
		}
	}
}

// A document that the server would refuse must be reported when the run ends, not at the upload.
func TestInvalidRunIsReportedAtOnce(t *testing.T) {
	run := &schema.Run{Complete: true, Engine: schema.EngineInfo{Slots: 1 << 30}}
	var w strings.Builder
	preUploadCheck(run, &w)
	if run.Complete || !strings.Contains(w.String(), "engine.slots") || !strings.Contains(strings.Join(run.Hardware.DetectionWarnings, "\n"), "engine.slots") {
		t.Errorf("complete=%v, output %q", run.Complete, w.String())
	}
}
