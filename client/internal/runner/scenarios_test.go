package runner

import (
	"context"
	"errors"
	"fmt"
	"net"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/checks"
)

// caseOf finds the engine check that a request belongs to. plain says that it is the plain message.
func caseOf(r adapters.GenRequest) (id string, index int, plain, ok bool) {
	if len(r.Messages) == 0 {
		return
	}
	last := r.Messages[len(r.Messages)-1].Content
	for i := range checks.Count(2, schema.CheckToolCalls) {
		if last == checks.ToolRequest(i) || last == checks.ToolPlain(i) {
			return schema.CheckToolCalls, i, len(r.Tools) == 0, true
		}
	}
	for i := range checks.Count(2, schema.CheckJSONSchema) {
		if last == checks.JSONRequest(2, i) {
			return schema.CheckJSONSchema, i, r.ResponseFormat == nil, true
		}
	}
	for d := range checks.Dialogs {
		turns := checks.DialogAt(2, d).Turns()
		for q := range checks.DialogQuestions {
			i := d*checks.DialogQuestions + q
			if last == checks.DialogPlain(2, i) {
				return schema.CheckDialog, i, true, true
			}
			if last == turns[checks.DialogTurns-checks.DialogQuestions+q] && strings.HasSuffix(r.Messages[0].Content, turns[0]) {
				return schema.CheckDialog, i, false, true
			}
		}
	}
	return
}

// right answers every case. Tool calls are written as text when the plain message asks for that.
func right(r adapters.GenRequest) (*schema.CheckReply, error) {
	id, i, plain, ok := caseOf(r)
	if !ok {
		return nil, nil
	}
	a := checks.Right(2, id, i)
	if plain && len(a.Calls) > 0 {
		a = schema.CheckReply{Text: fmt.Sprintf(`{"tool": %q, "arguments": %s}`, a.Calls[0].Name, a.Calls[0].Arguments)}
	}
	return &a, nil
}

// runChecks runs the checks alone and returns the run with its results by id.
func runChecks(t *testing.T, p schema.Profile, change func(f *fakeAdapter)) (*fakeAdapter, *schema.Run, map[string]checks.Result) {
	t.Helper()
	f, clk := newFake(3000, 80, 65536, 1)
	f.native, f.jsonOK, f.tools, f.answer = true, true, true, right
	change(f)
	run := &schema.Run{SuiteVersion: "2.0", Profile: p, Scenarios: []schema.ScenarioResult{}}
	def := Profiles(p)
	e := &Env{Adapter: thinkingAdapter{Adapter: f, reasoning: p == schema.ProfileReasoning, maxTokens: def.MaxGenTokens}, Clock: clk, Run: run, RunID: "test",
		Profile: def, Planner: NewPlanner(clk, def), NCtx: f.nctx}
	e.phase = P5
	e.Planner.BeginPhase(P5)
	e.Planner.SetBaseline(3000, 80)
	if err := (ScenarioPhase{}).Run(context.Background(), e); err != nil {
		t.Fatal(err)
	}
	got := map[string]checks.Result{}
	for _, r := range checks.Summary(run) {
		got[r.ID] = r
	}
	if err := run.Validate(); err != nil && strings.Contains(err.Error(), "engine_checks") {
		t.Errorf("the client wrote an invalid section: %v", err)
	}
	return f, run, got
}

const requests = checks.Dialogs*checks.DialogTurns + 12 + 8 // without any plain message

func TestChecksAllRight(t *testing.T) {
	for _, p := range []schema.Profile{schema.ProfileStandard, schema.ProfileReasoning} {
		f, run, got := runChecks(t, p, func(f *fakeAdapter) {
			f.answer = func(r adapters.GenRequest) (*schema.CheckReply, error) {
				if !r.DisableThinking || r.NoCache {
					t.Error("the checks run without thinking, and may reuse the conversation")
				}
				return right(r)
			}
		})
		if f.requests != requests {
			t.Errorf("%s: %d requests, want %d: nothing was wrong, so no plain message is needed", p, f.requests, requests)
		}
		for id, n := range map[string]int{schema.CheckDialog: 12, schema.CheckToolCalls: 12, schema.CheckJSONSchema: 8} {
			if r := got[id]; r.Passed != n || r.Total != n {
				t.Errorf("%s: %+v", p, r)
			}
		}
		if len(run.Scenarios) != 1 || len(run.Scenarios[0].Series["ttft_ms_by_turn"]) != checks.DialogTurns || run.Scenarios[0].Metrics["ttft_last_ms"] <= 0 {
			t.Errorf("%s: time per turn %+v", p, run.Scenarios)
		}
	}
}

// The same wrong replies get a different cause, depending on what the model does with the plain message.
func TestChecksTellEngineFromModel(t *testing.T) {
	for name, modelIsWeak := range map[string]bool{"broken engine": false, "weak model": true} {
		f, _, got := runChecks(t, schema.ProfileStandard, func(f *fakeAdapter) {
			f.answer = func(r adapters.GenRequest) (*schema.CheckReply, error) {
				id, _, plain, ok := caseOf(r)
				if !ok || plain && !modelIsWeak {
					return right(r)
				}
				if id == schema.CheckJSONSchema { // the right form with wrong facts
					a, _ := right(r)
					return &schema.CheckReply{Text: strings.Replace(a.Text, `"name":"`, `"name":"X`, 1)}, nil
				}
				return &schema.CheckReply{Text: "<tool_call>get_weather convert_currency create_event search_orders</tool_call> Sunday"}, nil // calls that no parser took out
			}
		})
		// Three tool cases want no call, and any text is right there.
		for id, n := range map[string]int{schema.CheckDialog: 12, schema.CheckToolCalls: 9, schema.CheckJSONSchema: 8} {
			r := got[id]
			engine, model := n, 0
			if modelIsWeak {
				engine, model = 0, n
			} else if id == schema.CheckJSONSchema {
				engine = 0 // the form is right, so nothing points to the engine
			}
			if r.Total-r.Passed != n || r.EngineFaults != engine || r.ModelFaults != model {
				t.Errorf("%s: %+v, want %d wrong", name, r, n)
			}
		}
		if f.requests != requests+12+9+8 {
			t.Errorf("%s: %d requests; each wrong reply needs one plain message", name, f.requests)
		}
	}
}

func TestChecksUnsupported(t *testing.T) {
	refuse := func(r adapters.GenRequest) (*schema.CheckReply, error) {
		if len(r.Tools) > 0 {
			return nil, &adapters.HTTPError{Status: 500, Body: "tools param requires --jinja flag"}
		}
		return right(r)
	}
	for name, change := range map[string]func(*fakeAdapter){
		"the engine profile has no tools": func(f *fakeAdapter) { f.tools = false },
		"the engine refuses all tools":    func(f *fakeAdapter) { f.answer = refuse },
	} {
		_, run, got := runChecks(t, schema.ProfileStandard, change)
		if r := got[schema.CheckToolCalls]; r.Skipped != schema.SkipUnsupported || r.Total != 0 {
			t.Errorf("%s: %+v", name, r)
		}
		if got[schema.CheckDialog].Passed != 12 || got[schema.CheckJSONSchema].Passed != 8 || len(run.EngineChecks) != 3 {
			t.Errorf("%s: the other checks still run: %+v", name, got)
		}
	}
	_, _, got := runChecks(t, schema.ProfileStandard, func(f *fakeAdapter) { f.jsonOK = false })
	if got[schema.CheckJSONSchema].Skipped != schema.SkipUnsupported {
		t.Errorf("no JSON schema: %+v", got[schema.CheckJSONSchema])
	}
	_, run, got := runChecks(t, schema.ProfileStandard, func(f *fakeAdapter) { f.nctx = 1024 })
	if got[schema.CheckDialog].Skipped != schema.SkipCtx || len(run.Scenarios) != 1 || run.Scenarios[0].Skipped == nil {
		t.Errorf("small context: %+v, %+v", got, run.Scenarios)
	}
}

// A refused request is a wrong reply, a timeout says nothing, and both end the conversation they happen in.
func TestChecksFailedRequests(t *testing.T) {
	fail := func(err error) map[string]checks.Result {
		_, _, got := runChecks(t, schema.ProfileStandard, func(f *fakeAdapter) {
			f.answer = func(r adapters.GenRequest) (*schema.CheckReply, error) {
				id, i, plain, ok := caseOf(r)
				if ok && !plain && (id == schema.CheckToolCalls && i == 2 || id == schema.CheckDialog && i == 4) {
					return nil, err
				}
				return right(r)
			}
		})
		return got
	}
	got := fail(&adapters.HTTPError{Status: 400})
	if d, c := got[schema.CheckDialog], got[schema.CheckToolCalls]; d.EngineFaults != 2 || d.Total != 12 || c.EngineFaults != 1 || c.Failures[0].Reason != checks.ReasonRejected {
		t.Errorf("refused: %+v", got)
	}
	got = fail(context.DeadlineExceeded)
	if d, c := got[schema.CheckDialog], got[schema.CheckToolCalls]; d.Errors != 2 || d.Passed != 10 || d.Total != 10 || c.Errors != 1 || c.Passed != 11 {
		t.Errorf("timeout: %+v", got)
	}
	got = fail(errors.New("connection reset by peer")) // during a reply: the others stay
	if d, c := got[schema.CheckDialog], got[schema.CheckToolCalls]; d.Errors != 2 || d.Passed != 10 || c.Errors != 1 || c.Passed != 11 {
		t.Errorf("broken connection: %+v", got)
	}
	got = fail(&net.OpError{Op: "dial", Err: errors.New("connection refused")})
	if d, c := got[schema.CheckDialog], got[schema.CheckToolCalls]; d.Total != 3 || d.Passed != 3 || c.Skipped != schema.SkipError {
		t.Errorf("engine gone: %+v", got)
	}
}

func TestQuickProfileRunsOneChat(t *testing.T) {
	f, run, got := runChecks(t, schema.ProfileQuick, func(*fakeAdapter) {})
	if f.requests != checks.DialogTurns || got[schema.CheckDialog].Total != 3 || len(run.EngineChecks) != 1 {
		t.Errorf("%d requests, %+v", f.requests, run.EngineChecks)
	}
}

// A slow machine holds fewer chats instead of none.
func TestSlowMachineHoldsFewerChats(t *testing.T) {
	_, _, got := runChecks(t, schema.ProfileStandard, func(f *fakeAdapter) {
		f.pp, f.tg, f.latency = 300, 6, 4*time.Second
	})
	if d := got[schema.CheckDialog]; d.Total == 0 || d.Total%3 != 0 || d.Passed != d.Total {
		t.Errorf("%+v", d)
	}
}
