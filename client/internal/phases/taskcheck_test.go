package phases

import (
	"context"
	"errors"
	"fmt"
	"net"
	"regexp"
	"strings"
	"sync"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/tasks"
)

type timeoutErr struct{}

func (timeoutErr) Error() string   { return "i/o timeout" }
func (timeoutErr) Timeout() bool   { return true }
func (timeoutErr) Temporary() bool { return true }

var _ net.Error = timeoutErr{}

func TestClassifyErr(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
		want string
	}{
		{"http status", &adapters.HTTPError{Status: 500}, errKindHTTP},
		{"wrapped status", fmt.Errorf("x: %w", &adapters.HTTPError{Status: 503}), errKindHTTP},
		{"deadline", fmt.Errorf("stream cancelled: %w", context.DeadlineExceeded), errKindTimeout},
		{"net timeout", fmt.Errorf("POST: %w", timeoutErr{}), errKindTimeout},
		{"cut stream", errors.New("stream: unexpected EOF"), errKindTruncated},
		{"mid-stream engine error", errors.New("engine error mid-stream: oom"), errKindTruncated},
		{"refused", errors.New("dial tcp: connection refused"), errKindHTTP},
	} {
		if got := classifyErr(tc.err); got != tc.want {
			t.Errorf("%s: got %s want %s", tc.name, got, tc.want)
		}
	}
}

var codeRE = regexp.MustCompile(`[A-Z2-9]{3}-[A-Z2-9]{3}-[A-Z2-9]{3}`)

type fakeEngine struct {
	mu    sync.Mutex
	tools bool
	// behaviour switches
	breakStructure string // structure whose structured request returns no code
	leakStructure  string // structure whose structured request leaks a control token
	rejectTools    bool   // HTTP 500 when messages contain a tool role
	seen           []adapters.GenRequest
}

func (f *fakeEngine) Name() string                                        { return "fake" }
func (f *fakeEngine) Detect(context.Context) (int, error)                 { return 100, nil }
func (f *fakeEngine) Tokenize(context.Context, string) (int, bool, error) { return 0, false, nil }
func (f *fakeEngine) Capabilities() adapters.Caps                         { return adapters.Caps{Tools: f.tools} }
func (f *fakeEngine) ParseFlags(string) (map[string]any, map[string]any)  { return nil, nil }
func (f *fakeEngine) Probe(context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	return schema.EngineInfo{}, schema.ModelInfo{}, nil
}

func structureOf(msgs []adapters.Message) string {
	switch {
	case len(msgs) == 1:
		return "plain"
	case msgs[0].Role == "system":
		return tasks.StructSystem
	case msgs[len(msgs)-1].Role == "tool":
		return tasks.StructToolCall
	}
	return tasks.StructAssistantTurn
}

func (f *fakeEngine) Complete(_ context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	f.mu.Lock()
	f.seen = append(f.seen, req)
	f.mu.Unlock()
	all := ""
	for _, m := range req.Messages {
		all += m.Content + "\n"
	}
	ok := adapters.GenResult{FinishReason: "stop", CompletionTokens: 4}
	if code := codeRE.FindString(all); code != "" { // a template-check request
		st := structureOf(req.Messages)
		if st == tasks.StructToolCall && f.rejectTools {
			return ok, &adapters.HTTPError{Status: 500, Body: "tools require --jinja"}
		}
		ok.Text = code
		if st == f.breakStructure {
			ok.Text = "I do not know"
		}
		if st == f.leakStructure {
			ok.Text = code + "<|im_end|>"
		}
		return ok, nil
	}
	return ok, errors.New("unknown prompt")
}

func newEnv(t *testing.T, ad adapters.Adapter, profile schema.Profile) *runner.Env {
	t.Helper()
	def := runner.Profiles(profile)
	pl := runner.NewPlanner(runner.RealClock, def)
	pl.BeginPhase(runner.P7)
	return &runner.Env{Adapter: ad, Clock: runner.RealClock, Run: &schema.Run{Profile: profile, SuiteVersion: schema.SuiteVersion},
		RunID: "run-test", Planner: pl, Profile: def, Slots: 2}
}

func rowOf(rows []schema.TemplateCheck, st string) schema.TemplateCheck {
	for _, r := range rows {
		if r.Structure == st {
			return r
		}
	}
	return schema.TemplateCheck{Structure: "MISSING"}
}

func TestTemplateChecks(t *testing.T) {
	ctrl := []string{"<|im_end|>"}
	for _, tc := range []struct {
		name  string
		eng   *fakeEngine
		check func(t *testing.T, rows []schema.TemplateCheck, env *runner.Env)
	}{
		{"healthy engine passes everywhere", &fakeEngine{tools: true}, func(t *testing.T, rows []schema.TemplateCheck, _ *runner.Env) {
			for _, st := range tasks.TemplateStructures() {
				if r := rowOf(rows, st); r.N != 2 || r.StructuredPass != 2 || r.PlainPass != 2 || r.Errors != 0 {
					t.Errorf("%s: %+v", st, r)
				}
			}
		}},
		{"broken system template: plain passes, structured fails", &fakeEngine{tools: true, breakStructure: tasks.StructSystem}, func(t *testing.T, rows []schema.TemplateCheck, _ *runner.Env) {
			if r := rowOf(rows, tasks.StructSystem); r.N != 2 || r.StructuredPass != 0 || r.PlainPass != 2 {
				t.Errorf("%+v", r)
			}
			if r := rowOf(rows, tasks.StructAssistantTurn); r.StructuredPass != 2 {
				t.Errorf("%+v", r)
			}
		}},
		{"leak counts and fails the pair", &fakeEngine{tools: true, leakStructure: tasks.StructAssistantTurn}, func(t *testing.T, rows []schema.TemplateCheck, _ *runner.Env) {
			if r := rowOf(rows, tasks.StructAssistantTurn); r.StructuredLeaks != 2 || r.StructuredPass != 0 || r.PlainLeaks != 0 || r.PlainPass != 2 {
				t.Errorf("%+v", r)
			}
		}},
		{"no tool support: skipped n=0 with reason", &fakeEngine{tools: false}, func(t *testing.T, rows []schema.TemplateCheck, env *runner.Env) {
			if r := rowOf(rows, tasks.StructToolCall); r.N != 0 || r.StructuredPass != 0 || r.Errors != 0 {
				t.Errorf("%+v", r)
			}
			if len(env.Run.Skips) != 1 || env.Run.Skips[0].Test != "template_checks:tool_call" || env.Run.Skips[0].Reason != schema.SkipUnsupported {
				t.Errorf("skips %+v", env.Run.Skips)
			}
			if len(env.Run.Hardware.DetectionWarnings) != 1 || !strings.Contains(env.Run.Hardware.DetectionWarnings[0], "no tool support") {
				t.Errorf("warnings %v", env.Run.Hardware.DetectionWarnings)
			}
			if r := rowOf(rows, tasks.StructSystem); r.N != 2 {
				t.Errorf("other structures still run: %+v", r)
			}
		}},
		{"engine rejects tool messages: skipped, not a failure", &fakeEngine{tools: true, rejectTools: true}, func(t *testing.T, rows []schema.TemplateCheck, env *runner.Env) {
			if r := rowOf(rows, tasks.StructToolCall); r.N != 0 || r.StructuredPass != 0 {
				t.Errorf("%+v", r)
			}
			if len(env.Run.Skips) != 1 || !strings.Contains(env.Run.Hardware.DetectionWarnings[0], "HTTP 500") {
				t.Errorf("skips %+v warnings %v", env.Run.Skips, env.Run.Hardware.DetectionWarnings)
			}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env := newEnv(t, tc.eng, schema.ProfileStandard)
			rows := runTemplateChecks(context.Background(), env, 2, ctrl, 0)
			if len(rows) != 3 {
				t.Fatalf("want 3 rows, got %+v", rows)
			}
			tc.check(t, rows, env)
		})
	}
}

func TestTemplateChecksSendToolStructure(t *testing.T) {
	eng := &fakeEngine{tools: true}
	runTemplateChecks(context.Background(), newEnv(t, eng, schema.ProfileStandard), 1, nil, 0)
	var withTools, requests int
	for _, r := range eng.seen {
		requests++
		if len(r.Tools) > 0 {
			withTools++
			if r.Extra["tool_choice"] != "none" || r.Messages[1].ToolCalls[0].Function.Name != "lookup_badge" || r.Messages[2].ToolCallID != r.Messages[1].ToolCalls[0].ID {
				t.Errorf("bad tool request %+v", r)
			}
		}
		if r.MaxTokens != tasks.TemplateMaxTokens || !r.DisableThinking {
			t.Errorf("request params %+v", r)
		}
	}
	if requests != 12 || withTools != 2 { // 3 structures x 2 pairs x 2 twins; tools only on structured tool_call
		t.Errorf("requests %d withTools %d", requests, withTools)
	}
}

func TestTemplateSeedFollowsChallengeOrRunID(t *testing.T) {
	e1 := newEnv(t, &fakeEngine{}, schema.ProfileStandard)
	e2 := newEnv(t, &fakeEngine{}, schema.ProfileStandard)
	e2.RunID = "other"
	if templateSeed(e1) == templateSeed(e2) {
		t.Error("run id must change the seed")
	}
	e1.Run.Challenge = &schema.Challenge{Seed: 99}
	e2.Run.Challenge = &schema.Challenge{Seed: 99}
	if templateSeed(e1) != 99 || templateSeed(e2) != 99 {
		t.Error("challenge seed wins")
	}
	if templatePairsFor(schema.ProfileStandard) != 2 || templatePairsFor(schema.ProfileFull) != 4 {
		t.Error("pairs per profile")
	}
}

func TestContextErrors(t *testing.T) {
	for body, want := range map[string]bool{
		`{"error":{"message":"the request exceeds the available context size, try increasing it","n_ctx":4096}}`: true,
		`{"message":"This model's maximum context length is 4096 tokens."}`:                                      true,
		`{"error":"model crashed"}`: false,
	} {
		if got := isContextError(fmt.Errorf("x: %w", &adapters.HTTPError{Status: 400, Body: body})); got != want {
			t.Errorf("%s: %v", body, got)
		}
	}
}
