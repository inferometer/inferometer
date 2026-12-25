package schema

import "testing"

// The replies of the public runs that this rule is about, and of runs it must leave alone.
func TestDecodeTooShort(t *testing.T) {
	rate := func(v float64) *float64 { return &v }
	tg := &Stat{Median: 1}
	for name, c := range map[string]struct {
		p    PerfResult
		want bool
	}{
		"WqOFtaEjjnBg":    {PerfResult{Test: "tg128@d32768", TG: tg, Reps: []Rep{{GenTokens: 1, TGNative: rate(1.8)}}}, true},
		"Qk4TBftrKHW1":    {PerfResult{Test: "tg128", TG: tg, Reps: []Rep{{GenTokens: 1}, {GenTokens: 25, TGClient: 11.08, TGNative: rate(11.07)}, {GenTokens: 1}}}, true},
		"CX8Mhh6BbsLz 4k": {PerfResult{Test: "tg128@d4096", TG: tg, Reps: []Rep{{}, {GenTokens: 31, TGClient: 105.27}}}, true},
		"TFbScS4cV9E6":    {PerfResult{Test: "tg128", TG: tg, Reps: []Rep{{GenTokens: 2}, {GenTokens: 25, TGClient: 70.65}, {GenTokens: 10, TGClient: 108.12}, {GenTokens: 25, TGClient: 73.85}}}, true},
		// Its last request failed, so the result says 0 tokens, but the speed comes from a full reply.
		"CX8Mhh6BbsLz 0":               {PerfResult{Test: "tg128", TG: tg, GenTokens: 0, Reps: []Rep{{GenTokens: 1}, {GenTokens: 128, TGClient: 159.67}, {}}}, false},
		"anfyUfReMX0f":                 {PerfResult{Test: "tg128", TG: tg, Reps: []Rep{{GenTokens: 33, TGClient: 1}, {GenTokens: 20, TGClient: 1}, {GenTokens: 9, TGClient: 1}}}, false},
		"32 tokens":                    {PerfResult{Test: "tg128", TG: tg, Reps: []Rep{{GenTokens: 32, TGClient: 1}}}, false},
		"skipped, short":               {PerfResult{Test: "tg128@d4096", Reps: []Rep{{GenTokens: 1}}}, true},
		"failed":                       {PerfResult{Test: "tg128", Reps: []Rep{{}, {}}}, false},
		"empty replies":                {PerfResult{Test: "tg128", TG: tg, Reps: []Rep{{}}}, true},
		"a full reply without a speed": {PerfResult{Test: "tg128", TG: tg, Reps: []Rep{{GenTokens: 128}, {GenTokens: 5, TGClient: 1}}}, true},
		"no replies":                   {PerfResult{Test: "tg128", TG: tg}, false},
		"prefill":                      {PerfResult{Test: "pp512", PP: tg, Reps: []Rep{{GenTokens: 1, PPClient: 9}}}, false},
	} {
		if got := c.p.DecodeTooShort(); got != c.want {
			t.Errorf("%s: %v", name, got)
		}
	}
}
