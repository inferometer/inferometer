package runner

import (
	"testing"

	"github.com/inferometer/inferometer/schema"
)

// TestAgentToolsScenario drives the P5 tool-call scenario against an engine that answers with a valid
// tool call every round: the rate must be 1, all five rounds must be recorded, and the conversation
// must carry the tool schema and the tool-result turn back to the engine.
func TestAgentToolsScenario(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.native = true
	f.jsonOK = true
	f.tools = true
	run := doRun(t, f, clk, schema.ProfileStandard)

	var got *schema.ScenarioResult
	for i := range run.Scenarios {
		if run.Scenarios[i].ID == "agent_tools" {
			got = &run.Scenarios[i]
		}
	}
	if got == nil {
		t.Fatal("agent_tools not recorded")
	}
	if got.Skipped != nil {
		t.Fatalf("agent_tools skipped: %s", *got.Skipped)
	}
	if rate := got.Metrics["tool_call_rate"]; rate != 1 {
		t.Fatalf("tool_call_rate = %v, want 1", rate)
	}
	if n := len(got.Series["e2e_ms_by_round"]); n != 5 {
		t.Fatalf("rounds recorded = %d, want 5", n)
	}
	if got.Metrics["rounds"] != 5 || got.Metrics["e2e_ms"] <= 0 {
		t.Fatalf("metrics %+v", got.Metrics)
	}
	if f.toolRequests != 5 {
		t.Fatalf("requests carrying tools = %d, want 5", f.toolRequests)
	}
	if f.toolResults != 4 { // rounds 2-5 carry the previous round's tool result
		t.Fatalf("requests carrying a tool result = %d, want 4", f.toolResults)
	}

	// Without Caps.Tools the scenario stays unsupported instead of running.
	f2, clk2 := newFake(3000, 80, 65536, 8)
	run2 := doRun(t, f2, clk2, schema.ProfileStandard)
	for _, s := range run2.Scenarios {
		if s.ID != "agent_tools" {
			continue
		}
		if s.Skipped == nil || *s.Skipped != schema.SkipUnsupported {
			t.Fatalf("agent_tools without tools cap: skipped = %v", s.Skipped)
		}
	}
}
