package phases

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/client/internal/taskgrade"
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

func TestGradeTaskAndSummarize(t *testing.T) {
	it, _ := tasks.ItemAt(2, "arith_word", 0)
	good := "Final answer: " + it.Answer
	ctrl := []string{"<|im_end|>"}
	var items []schema.TaskItem
	for _, tc := range []struct {
		name string
		res  adapters.GenResult
		err  error
		want schema.TaskItem // checked fields only
	}{
		{"correct", adapters.GenResult{Text: good, CompletionTokens: 5, FinishReason: "stop"}, nil, schema.TaskItem{ClientCorrect: true}},
		{"leak is wrong", adapters.GenResult{Text: good + "<|im_end|>", CompletionTokens: 5, FinishReason: "stop"}, nil, schema.TaskItem{ForbiddenHit: ctrl}},
		{"wrong", adapters.GenResult{Text: "Final answer: nope", CompletionTokens: 5, FinishReason: "stop"}, nil, schema.TaskItem{}},
		{"answer in reasoning", adapters.GenResult{Reasoning: good, CompletionTokens: 9, FinishReason: "stop"}, nil, schema.TaskItem{ClientCorrect: true, AnswerInReasoning: true, AnswerChannel: schema.AnswerChannelReasoning}},
		{"reasoning plus content is fine", adapters.GenResult{Reasoning: "hm", Text: good, CompletionTokens: 9, FinishReason: "stop"}, nil, schema.TaskItem{ClientCorrect: true}},
		{"empty stop reply is wrong, not an error", adapters.GenResult{FinishReason: "stop", CompletionTokens: 1}, nil, schema.TaskItem{}},
		{"nothing arrived is truncated", adapters.GenResult{}, nil, schema.TaskItem{Errored: true, ErrorKind: errKindTruncated}},
		{"partial text, no finish reason is truncated", adapters.GenResult{Text: good, CompletionTokens: 5}, nil, schema.TaskItem{Errored: true, ErrorKind: errKindTruncated}},
		{"clean end without finish reason is graded", adapters.GenResult{Text: good, CompletionTokens: 5, StreamEnded: true}, nil, schema.TaskItem{ClientCorrect: true}},
		{"http error", adapters.GenResult{}, &adapters.HTTPError{Status: 500}, schema.TaskItem{Errored: true, ErrorKind: errKindHTTP}},
		{"timeout", adapters.GenResult{}, context.DeadlineExceeded, schema.TaskItem{Errored: true, ErrorKind: errKindTimeout}},
	} {
		var got schema.TaskItem
		if tc.err != nil {
			got = erroredTask(it, tc.err)
		} else {
			got = gradeTask(it, tc.res, ctrl)
		}
		if got.ClientCorrect != tc.want.ClientCorrect || got.Errored != tc.want.Errored || got.ErrorKind != tc.want.ErrorKind ||
			got.AnswerInReasoning != tc.want.AnswerInReasoning || got.AnswerChannel != tc.want.AnswerChannel ||
			strings.Join(got.ForbiddenHit, ",") != strings.Join(tc.want.ForbiddenHit, ",") {
			t.Errorf("%s: got %+v", tc.name, got)
		}
		items = append(items, got)
	}
	s := taskgrade.Summarize(items)["arith_word"]
	// scorable: correct, leak, wrong, reasoning-only, reasoning+content, empty stop, clean end = 7; errors: 4.
	if s.N != 7 || s.Correct != 4 || s.Errors != 4 || s.AnswerInReasoning != 1 || s.ReasoningChannel != 1 {
		t.Errorf("summary %+v", s)
	}
}

// The whole reply is uploaded and graded: suite 1.x cut it at 2,048 bytes, which made 1,337 of 2,858 wrong answers of
// suite 1.9 unknowable. A reply over the suite 2 cap keeps its end, where the answer is.
func TestGradeTaskGradesUploadedText(t *testing.T) {
	it, _ := tasks.ItemAt(2, "arith_word", 0)
	good := "Final answer: " + it.Answer
	for _, tc := range []struct {
		name    string
		work    int // repetitions before the answer
		clipped bool
	}{{"short", 0, false}, {"over the old cap", 200, false}, {"over the new cap", 2000, true}} {
		text := strings.Repeat("Thinking about the numbers. ", tc.work) + good
		for _, channel := range []string{"", schema.AnswerChannelReasoning} {
			res := adapters.GenResult{Text: text, FinishReason: "stop"}
			if channel != "" {
				res = adapters.GenResult{Reasoning: text, FinishReason: "stop"}
			}
			got := gradeTask(it, res, nil)
			server, _ := tasks.GradeReply(2, 0, it, got.Output, nil)
			if !got.ClientCorrect || !server || got.Clipped != tc.clipped || got.AnswerChannel != channel || len(got.Output) > schema.MaxTaskOutputBytes {
				t.Errorf("%s/%s: correct=%v server=%v clipped=%v channel=%q %d bytes", tc.name, channel, got.ClientCorrect, server, got.Clipped, got.AnswerChannel, len(got.Output))
			}
		}
	}
	cut := gradeTask(it, adapters.GenResult{Text: "still working", FinishReason: "length", CompletionTokens: 9}, nil)
	if cut.ClientCorrect || cut.Errored || !cut.Truncated {
		t.Errorf("a reply cut by the token limit: %+v", cut)
	}
}

func TestSummarizeLeavesOutExtras(t *testing.T) {
	s := taskgrade.Summarize([]schema.TaskItem{
		{Family: "trace", Index: 0, ClientCorrect: true},
		{Family: "trace", Index: 1, Truncated: true},
		{Family: "trace", Index: 2, Errored: true, ErrorKind: errKindUnavailable},
		{Family: "trace", Index: 3, Errored: true, ErrorKind: errKindHTTP},
		{Family: "trace", Index: tasks.SeededBase + 5, ClientCorrect: true},
	})["trace"]
	if s.N != 2 || s.Correct != 1 || s.Errors != 2 || s.Unavailable != 1 || s.Truncated != 1 {
		t.Errorf("summary %+v", s)
	}
}

func TestAccuracyNullWhenNothingScorable(t *testing.T) {
	it, _ := tasks.ItemAt(2, "strings", 0)
	sum := taskgrade.Summarize([]schema.TaskItem{erroredTask(it, errors.New("x")), erroredTask(it, errors.New("y"))})
	b, _ := json.Marshal(sum["strings"])
	if !strings.Contains(string(b), `"accuracy":null`) || !strings.Contains(string(b), `"errors":2`) || !strings.Contains(string(b), `"n":0`) {
		t.Errorf("got %s", b)
	}
}

// ---------- fake engine ----------

var codeRE = regexp.MustCompile(`[A-Z2-9]{3}-[A-Z2-9]{3}-[A-Z2-9]{3}`)

type fakeEngine struct {
	mu    sync.Mutex
	tools bool
	// behaviour switches
	breakStructure string // structure whose structured request returns no code
	leakStructure  string // structure whose structured request leaks a control token
	rejectTools    bool   // HTTP 500 when messages contain a tool role
	failEvery      int    // every Nth task request fails with HTTP 500
	reasoningOnly  bool   // task replies carry the answer only in reasoning
	cut            bool   // task replies are cut off by the token limit with no Final answer
	calls          int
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
	f.calls++
	n := f.calls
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
	if f.failEvery > 0 && n%f.failEvery == 0 {
		return ok, &adapters.HTTPError{Status: 500}
	}
	it, known := itemOf()[req.Messages[0].Content]
	switch {
	case !known:
		return ok, errors.New("unknown prompt")
	case f.cut:
		ok.Text, ok.FinishReason, ok.CompletionTokens = "Let me work through this step by step without finishing.", "length", req.MaxTokens
	case f.reasoningOnly:
		ok.Reasoning = tasks.Reference(it)
	default:
		ok.Text = tasks.Reference(it)
	}
	return ok, nil
}

// itemOf finds an item by its prompt.
var itemOf = sync.OnceValue(func() map[string]tasks.Item {
	m := map[string]tasks.Item{}
	for _, fam := range tasks.Names(2) {
		for _, it := range tasks.Items(2, fam, tasks.FixedPerFamily) {
			m[it.Prompt] = it
		}
	}
	return m
})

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

func TestTasksRunAccounting(t *testing.T) {
	eng := &fakeEngine{tools: true, failEvery: 7}
	env := newEnv(t, eng, schema.ProfileStandard)
	if err := (Tasks{}).Run(context.Background(), env); err != nil {
		t.Fatal(err)
	}
	out := env.Run.Tasks
	if out == nil || len(out.TemplateChecks) != 3 || len(out.ForbiddenTokens) == 0 {
		t.Fatalf("tasks %+v", out)
	}
	if out.ForbiddenTokens[0] == "" {
		t.Error("generic list expected for an adapter without ControlTokenReader")
	}
	errs, scorable, wrong := 0, 0, 0
	for _, s := range out.Summary {
		errs += s.Errors
		scorable += s.N
		wrong += s.N - s.Correct
	}
	if errs == 0 {
		t.Error("expected harness errors")
	}
	if wrong != 0 {
		t.Errorf("harness errors must not be scored wrong: %d wrong of %d", wrong, scorable)
	}
	nErr := 0
	for _, it := range out.Items {
		if it.Errored {
			nErr++
			if it.ErrorKind != errKindHTTP {
				t.Errorf("kind %q", it.ErrorKind)
			}
		}
	}
	if nErr != errs {
		t.Errorf("errored items %d != summary errors %d", nErr, errs)
	}
	for _, s := range out.Summary {
		if s.TruncatedRetry != 0 {
			t.Errorf("a complete first answer was retried: %+v", s)
		}
	}
	for _, it := range out.Items {
		if it.TruncatedRetry {
			t.Errorf("item %s/%d was retried without a truncation: %+v", it.Family, it.Index, it)
		}
	}
}

// The task suite is accuracy work, not timed perf: reaching the profile's wall-clock cap must not stop it, mark
// the run incomplete, or emit the old cap warning. Every family runs the full 40 items.
func TestTasksRunIgnoresWallClockCap(t *testing.T) {
	clk := &fakeClock{t: time.Now()}
	def := runner.Profiles(schema.ProfileStandard)
	pl := runner.NewPlanner(clk, def)
	pl.BeginPhase(runner.P7)
	clk.Advance(def.Cap + time.Hour) // far past both the phase budget and the hard cap
	env := &runner.Env{
		Adapter: &fakeEngine{tools: true}, Clock: clk,
		Run:   &schema.Run{Complete: true, Profile: schema.ProfileStandard, SuiteVersion: schema.SuiteVersion},
		RunID: "tasks-cap", Planner: pl, Profile: def, Slots: 2,
	}
	elapsedBefore := pl.Elapsed()
	if err := (Tasks{}).Run(context.Background(), env); err != nil {
		t.Fatal(err)
	}
	if !env.Run.Complete {
		t.Fatal("an untimed task suite marked the run incomplete")
	}
	wantItems := maxPerFamily * len(tasks.Names(2))
	if env.Run.Tasks == nil || len(env.Run.Tasks.Items) != wantItems {
		got := 0
		if env.Run.Tasks != nil {
			got = len(env.Run.Tasks.Items)
		}
		t.Fatalf("task items = %d, want %d (the full suite)", got, wantItems)
	}
	for fam, s := range env.Run.Tasks.Summary {
		if s.N != maxPerFamily {
			t.Errorf("%s: %d scorable items, want %d", fam, s.N, maxPerFamily)
		}
	}
	for _, w := range env.Run.Hardware.DetectionWarnings {
		if strings.Contains(w, "tasks: cap reached") {
			t.Fatalf("old cap warning still emitted: %v", env.Run.Hardware.DetectionWarnings)
		}
	}
	// The planner clock was paused during P7: the task suite's wall time must not consume the run's cap budget.
	if after := pl.Elapsed(); after != elapsedBefore {
		t.Errorf("planner elapsed advanced by %s during the paused task suite", after-elapsedBefore)
	}
}

// A cut reply counts as it is and is marked. No item is asked twice.
func TestTasksRunCutReplies(t *testing.T) {
	eng := &fakeEngine{cut: true}
	env := newEnv(t, eng, schema.ProfileStandard)
	if err := (Tasks{}).Run(context.Background(), env); err != nil {
		t.Fatal(err)
	}
	for fam, s := range env.Run.Tasks.Summary {
		if s.N != maxPerFamily || (fam != "constraints" && s.Correct != 0) || // a short text can follow the rules by chance
			s.Truncated != s.N || s.TruncatedRetry != 0 || s.Errors != 0 {
			t.Errorf("%s: %+v", fam, s)
		}
	}
	asked := 0
	for _, req := range eng.seen {
		if _, ok := itemOf()[req.Messages[0].Content]; ok {
			asked++
		}
	}
	if want := maxPerFamily * len(tasks.Names(2)); asked != want || len(env.Run.Tasks.Items) != want {
		t.Errorf("%d requests, %d items, want %d", asked, len(env.Run.Tasks.Items), want)
	}
}

func TestTasksRunReasoningOnly(t *testing.T) {
	env := newEnv(t, &fakeEngine{reasoningOnly: true}, schema.ProfileStandard)
	if err := (Tasks{}).Run(context.Background(), env); err != nil {
		t.Fatal(err)
	}
	for fam, s := range env.Run.Tasks.Summary {
		if s.N == 0 || s.Correct != s.N || s.AnswerInReasoning != s.N || s.ReasoningChannel != s.N {
			t.Errorf("%s: %+v", fam, s)
		}
	}
	for _, it := range env.Run.Tasks.Items {
		if it.AnswerChannel != schema.AnswerChannelReasoning || !it.ClientCorrect || it.Output == "" {
			t.Errorf("%s/%d: %+v", it.Family, it.Index, it)
		}
	}
}

// poolEngine fails like an engine whose slots share one context: requests that do not fit together break.
type poolEngine struct {
	fakeEngine
	pool             int
	pmu              sync.Mutex
	used, over, peak int
	inFlight         int
	docs             []int // the items about documents, in the order they came
	crowded          int   // how many of them were not alone
}

func (e *poolEngine) Complete(ctx context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	n := len(req.Messages[0].Content)/4 + req.MaxTokens
	e.pmu.Lock()
	e.used += n
	e.inFlight++
	e.peak = max(e.peak, e.inFlight)
	if e.used > e.pool {
		e.over++
	}
	if it := itemOf()[req.Messages[0].Content]; it.Family == docFamily {
		e.docs = append(e.docs, it.Index)
		if e.inFlight > 1 {
			e.crowded++
		}
		if req.NoCache {
			e.crowded++
		}
	}
	e.pmu.Unlock()
	time.Sleep(time.Millisecond)
	r, err := e.fakeEngine.Complete(ctx, req)
	e.pmu.Lock()
	e.used -= n
	e.inFlight--
	e.pmu.Unlock()
	return r, err
}

// A public run with 4 slots at n_ctx 16384 lost 37 to 39 of 40 kv_retrieve items to shared context.
func TestTasksRunSchedulesByContext(t *testing.T) {
	for _, tc := range []struct{ nctx, unavailable int }{{16384, 0}, {8192, 20}, {0, 0}} {
		eng := &poolEngine{pool: tc.nctx}
		if tc.nctx == 0 {
			eng.pool = 16384 // the client does not know it
		}
		env := newEnv(t, eng, schema.ProfileStandard)
		env.NCtx, env.Slots = tc.nctx, 4
		if err := (Tasks{}).Run(context.Background(), env); err != nil {
			t.Fatal(err)
		}
		if eng.over != 0 || eng.peak < 4 {
			t.Errorf("n_ctx %d: %d requests over the pool, peak %d in flight", tc.nctx, eng.over, eng.peak)
		}
		qa := env.Run.Tasks.Summary["doc_qa"]
		if qa.Unavailable != tc.unavailable || qa.Errors != tc.unavailable || qa.N != 40-tc.unavailable || qa.Correct != qa.N {
			t.Errorf("n_ctx %d: %+v", tc.nctx, qa)
		}
		// The questions about one document come one after the other and alone, so an engine can keep the document.
		if eng.crowded > 0 || !slices.IsSorted(eng.docs) || len(eng.docs) != qa.N {
			t.Errorf("n_ctx %d: document questions in the order %v, %d of them not alone or not cached", tc.nctx, eng.docs, eng.crowded)
		}
		if warned := strings.Contains(strings.Join(env.Run.Hardware.DetectionWarnings, "\n"), "do not fit the served context"); warned != (tc.unavailable > 0) {
			t.Errorf("n_ctx %d: warnings %v", tc.nctx, env.Run.Hardware.DetectionWarnings)
		}
	}
}

func TestContextErrorIsUnavailable(t *testing.T) {
	it, _ := tasks.ItemAt(2, "doc_qa", 3)
	for body, want := range map[string]string{
		`{"error":{"message":"the request exceeds the available context size, try increasing it","n_ctx":4096}}`: errKindUnavailable,
		`{"message":"This model's maximum context length is 4096 tokens."}`:                                      errKindUnavailable,
		`{"error":"model crashed"}`: errKindHTTP,
	} {
		if got := erroredTask(it, fmt.Errorf("x: %w", &adapters.HTTPError{Status: 400, Body: body})); got.ErrorKind != want {
			t.Errorf("%s: kind %q", body, got.ErrorKind)
		}
	}
}
