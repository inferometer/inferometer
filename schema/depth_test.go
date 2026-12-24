package schema

import (
	"strings"
	"testing"
)

func TestDepthFieldsValidate(t *testing.T) {
	check := func(name string, r *Run, want string) {
		t.Helper()
		err := r.Validate()
		got := err != nil && strings.Contains(err.Error(), want)
		if want != "" && !got {
			t.Errorf("%s: %v, want an error about %s", name, err, want)
		}
		if want == "" && err != nil && strings.Contains(err.Error(), "depth") {
			t.Errorf("%s: %v", name, err)
		}
	}
	slow, short := SkipSlowPrefill, SkipDepthNotReached
	ok := &Run{Perf: []PerfResult{
		{Test: "pp@d16384", Depth: 16384, DepthActual: 16100, TimingSource: "client", PrefillInterval: &PrefillInterval{FromTokens: 4096, ToTokens: 16100, Seconds: 10, PP: 1200}},
		{Test: "pp@d32768", Depth: 32768, Skipped: &slow}, {Test: "pp@d65536", Depth: 65536, Skipped: &short}},
		DepthStop: &DepthStop{Reason: StopServerContext, Depth: 65536, SetContext: 262144}}
	check("valid", ok, "")
	for _, r := range []string{StopUser, StopUploadDeadline, StopSlowPrefill} { // slow_prefill: runs of early 2.0 clients
		check(r, &Run{DepthStop: &DepthStop{Reason: r, Depth: 65536}}, "")
	}
	check("far from the level", &Run{Perf: []PerfResult{{Test: "pp@d16384", Depth: 16384, DepthActual: 8192}}}, "depth_actual")
	check("empty interval", &Run{Perf: []PerfResult{{Test: "pp@d4096", Depth: 4096, PrefillInterval: &PrefillInterval{FromTokens: 5, ToTokens: 5}}}}, "prefill_interval")
	check("unknown stop", &Run{DepthStop: &DepthStop{Reason: "tired"}}, "depth_stop.reason")
}
