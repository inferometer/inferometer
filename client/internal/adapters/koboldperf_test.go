package adapters

import (
	"encoding/json"
	"math"
	"testing"
)

// Bodies follow koboldcpp.py v1.125.1 /api/extra/perf: last_process / last_eval are ms per token,
// last_process_time / last_eval_time are totals in seconds.
func TestKoboldPerfUnits(t *testing.T) {
	tests := []struct {
		name           string
		body           string
		prompt         int
		completion     int
		wantPP, wantTG float64 // tokens/s; 0 = nil expected
	}{
		{"current version: totals in seconds win", `{"last_process":0.2,"last_eval":3.6,"last_token_count":128,"last_input_count":512,"last_process_time":0.1024,"last_eval_time":0.4608}`, 512, 128, 5000, 277.78},
		{"older version: ms per token only", `{"last_process":0.2,"last_eval":3.6,"last_token_count":128,"last_input_count":512}`, 512, 128, 5000, 277.78},
		{"token count mismatch: not attributed", `{"last_process":0.2,"last_eval":3.6,"last_token_count":64,"last_input_count":512,"last_process_time":0.1,"last_eval_time":0.2}`, 512, 128, 0, 0},
		{"prompt count mismatch: not attributed", `{"last_process":0.2,"last_eval":3.6,"last_token_count":128,"last_input_count":256,"last_process_time":0.1,"last_eval_time":0.2}`, 512, 128, 0, 0},
		{"unknown request counts: not attributed", `{"last_process":0.2,"last_eval":3.6,"last_token_count":128,"last_input_count":512,"last_process_time":0.1,"last_eval_time":0.2}`, 0, 0, 0, 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var p koboldPerf
			if err := json.Unmarshal([]byte(tc.body), &p); err != nil {
				t.Fatal(err)
			}
			nt := p.timings(GenResult{PromptTokens: tc.prompt, CompletionTokens: tc.completion})
			if tc.wantPP == 0 {
				if nt != nil {
					t.Fatalf("want nil, got %+v", nt)
				}
				return
			}
			if nt == nil || math.Abs(nt.PPTokPerSec-tc.wantPP) > 1 || math.Abs(nt.TGTokPerSec-tc.wantTG) > 0.5 {
				t.Fatalf("got %+v, want pp %.0f tg %.2f", nt, tc.wantPP, tc.wantTG)
			}
		})
	}
}
