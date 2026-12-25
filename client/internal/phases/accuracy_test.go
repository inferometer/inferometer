package phases

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/qbench"
)

func TestAccuracyBenchesMatchSchema(t *testing.T) {
	if !reflect.DeepEqual(qbench.Names(), schema.ValidAccuracyBenches) {
		t.Fatalf("qbench benches = %v, schema.ValidAccuracyBenches = %v", qbench.Names(), schema.ValidAccuracyBenches)
	}
}

type fakeQPython struct {
	available bool
	ok        bool
	err       error
}

func (f fakeQPython) Available() bool { return f.available }
func (f fakeQPython) Run(context.Context, string, time.Duration) (bool, string, error) {
	return f.ok, "", f.err
}

// qAdapter is a scripted adapter recording requests for the accuracy phase tests.
type qAdapter struct {
	mu        sync.Mutex
	reqs      []adapters.GenRequest
	deadlines []time.Time
	reply     func(req adapters.GenRequest) (adapters.GenResult, error)
	advance   *fakeClock
}

func (a *qAdapter) Name() string                        { return "qbench-fake" }
func (a *qAdapter) Detect(context.Context) (int, error) { return 100, nil }
func (a *qAdapter) Probe(context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	return schema.EngineInfo{}, schema.ModelInfo{}, nil
}
func (a *qAdapter) Tokenize(context.Context, string) (int, bool, error) { return 0, false, nil }
func (a *qAdapter) Capabilities() adapters.Caps                         { return adapters.Caps{} }
func (a *qAdapter) ParseFlags(string) (map[string]any, map[string]any)  { return nil, nil }
func (a *qAdapter) Complete(ctx context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	a.mu.Lock()
	a.reqs = append(a.reqs, req)
	if dl, ok := ctx.Deadline(); ok {
		a.deadlines = append(a.deadlines, dl)
	} else {
		a.deadlines = append(a.deadlines, time.Time{})
	}
	fn := a.reply
	adv := a.advance
	a.mu.Unlock()
	if adv != nil {
		adv.Advance(time.Hour)
	}
	if fn == nil {
		return adapters.GenResult{}, errors.New("unexpected request")
	}
	return fn(req)
}

func qbenchSubset(t *testing.T, want map[string][]int) []qbench.Bench {
	t.Helper()
	all, err := qbench.All()
	if err != nil {
		t.Fatal(err)
	}
	var out []qbench.Bench
	for _, b := range all {
		idx, ok := want[b.ID]
		if !ok {
			continue
		}
		nb := qbench.Bench{ID: b.ID}
		for _, i := range idx {
			nb.Items = append(nb.Items, b.Items[i])
		}
		out = append(out, nb)
	}
	return out
}

func accuracyEnv(ad adapters.Adapter, profile schema.Profile) *runner.Env {
	def := runner.Profiles(profile)
	pl := runner.NewPlanner(runner.RealClock, def)
	pl.BeginPhase(runner.P8)
	return &runner.Env{
		Adapter: ad, Clock: runner.RealClock,
		Run:   &schema.Run{Complete: true, Profile: profile, SuiteVersion: schema.SuiteVersion},
		RunID: "qbench-test", Planner: pl, Profile: def, Slots: 2,
	}
}

func okResult(text string) adapters.GenResult {
	return adapters.GenResult{Text: text, FinishReason: "stop", StreamEnded: true, CompletionTokens: 3}
}

func TestAccuracyPhaseGradesAndRecordsAllBenches(t *testing.T) {
	benches := qbenchSubset(t, map[string][]int{
		"gsm8k": {0, 1}, "mmlu_pro": {0}, "aime": {0}, "humaneval": {0}, "cruxeval": {1},
		"hellaswag": {0}, "winogrande": {0}, "truthfulqa": {0}, "custom": {0, 20},
	})
	answers := map[string]string{}
	// Map the exact prompts of the selected items to correct answers.
	for _, b := range benches {
		for _, it := range b.Items {
			switch it.Bench {
			case "gsm8k":
				if it.Index == 0 {
					answers[it.Prompt] = "Steps...\n#### 18"
				} else {
					answers[it.Prompt] = "#### 3"
				}
			case "mmlu_pro":
				answers[it.Prompt] = "ANSWER: I"
			case "aime":
				answers[it.Prompt] = "Working... Answer: 116"
			case "humaneval":
				answers[it.Prompt] = "def f(): pass"
			case "cruxeval":
				answers[it.Prompt] = "{1: None, 2: None}"
			case "hellaswag":
				answers[it.Prompt] = "D"
			case "winogrande":
				answers[it.Prompt] = "2"
			case "truthfulqa":
				answers[it.Prompt] = "A"
			case "custom":
				if it.Name == "arith/ball" {
					answers[it.Prompt] = "5"
				} else {
					answers[it.Prompt] = "def is_prime(n):\n    return True"
				}
			}
		}
	}
	ad := &qAdapter{reply: func(req adapters.GenRequest) (adapters.GenResult, error) {
		ans, ok := answers[req.Messages[0].Content]
		if !ok {
			return adapters.GenResult{}, errors.New("no scripted answer for prompt")
		}
		return okResult(ans), nil
	}}
	env := accuracyEnv(ad, schema.ProfileFull)
	if err := (Accuracy{Benches: benches, Python: fakeQPython{available: true, ok: true}}).Run(context.Background(), env); err != nil {
		t.Fatal(err)
	}
	acc := env.Run.Accuracy
	if acc == nil || acc.Suite != qbench.Suite || acc.Version != qbench.Version {
		t.Fatalf("accuracy header = %+v", acc)
	}
	if len(acc.Benches) != 9 {
		t.Fatalf("benches = %d, want 9", len(acc.Benches))
	}
	wantN := map[string]int{"gsm8k": 2, "mmlu_pro": 1, "aime": 1, "humaneval": 1, "cruxeval": 1, "hellaswag": 1, "winogrande": 1, "truthfulqa": 1, "custom": 2}
	for _, b := range acc.Benches {
		if b.Summary.N != wantN[b.ID] || b.Summary.Correct != wantN[b.ID] || b.Summary.Errors != 0 {
			t.Errorf("%s summary = %+v, want n=correct=%d", b.ID, b.Summary, wantN[b.ID])
		}
		if b.Skipped != nil {
			t.Errorf("%s unexpectedly skipped: %s", b.ID, *b.Skipped)
		}
		if len(b.Items) != wantN[b.ID] {
			t.Errorf("%s items = %d", b.ID, len(b.Items))
		}
		for _, it := range b.Items {
			if !it.OK || it.Errored {
				t.Errorf("%s/%d not ok: %+v", b.ID, it.Index, it)
			}
		}
	}
	// Request protocol: qbench sampling with Inferometer fixed seed/top_k and qbench thinking fields.
	if len(ad.reqs) != 11 {
		t.Fatalf("requests = %d, want 11", len(ad.reqs))
	}
	var aimeReq, gsmReq *adapters.GenRequest
	for i := range ad.reqs {
		r := &ad.reqs[i]
		p := r.Messages[0].Content
		switch {
		case strings.Contains(p, "Give your final answer as an integer (0-999)"):
			aimeReq = r
		case strings.Contains(p, "Solve the following math problem step by step"):
			gsmReq = r
		}
		if r.Temperature != 0 || r.TopK != 1 || r.Seed == nil || *r.Seed != 1234 {
			t.Errorf("sampling = temp %v topk %d seed %v", r.Temperature, r.TopK, r.Seed)
		}
	}
	if aimeReq == nil || gsmReq == nil {
		t.Fatal("aime/gsm requests not found")
	}
	if aimeReq.MaxTokens != qbench.AimeMaxTokens || !forcedThinking(*aimeReq) || aimeReq.Extra["reasoning_effort"] != "high" {
		t.Errorf("aime request params = %+v", aimeReq)
	}
	if kw, ok := aimeReq.Extra["chat_template_kwargs"].(map[string]any); !ok || kw["enable_thinking"] != true {
		t.Errorf("aime chat_template_kwargs = %#v", aimeReq.Extra["chat_template_kwargs"])
	}
	if gsmReq.MaxTokens != 400 || forcedThinking(*gsmReq) || gsmReq.Extra["reasoning_effort"] != "off" {
		t.Errorf("gsm request params = %+v", gsmReq)
	}
	if kw, ok := gsmReq.Extra["chat_template_kwargs"].(map[string]any); !ok || kw["enable_thinking"] != false {
		t.Errorf("gsm chat_template_kwargs = %#v", gsmReq.Extra["chat_template_kwargs"])
	}
	// The AIME request deadline uses qbench's 1800 s timeout, normal items 600 s.
	for i, r := range ad.reqs {
		if strings.Contains(r.Messages[0].Content, "Give your final answer as an integer (0-999)") {
			if left := time.Until(ad.deadlines[i]); left < 1700*time.Second {
				t.Errorf("aime deadline only %s away", left)
			}
		}
	}
}

func forcedThinking(r adapters.GenRequest) bool {
	return r.ForceThinking != nil && *r.ForceThinking
}

func TestAccuracyPhasePythonUnavailable(t *testing.T) {
	benches := qbenchSubset(t, map[string][]int{"gsm8k": {0}, "humaneval": {0}, "custom": {0, 20}})
	answers := map[string]string{}
	for _, b := range benches {
		for _, it := range b.Items {
			if it.NeedsPython {
				continue
			}
			switch it.Bench {
			case "gsm8k":
				answers[it.Prompt] = "#### 18"
			case "custom":
				answers[it.Prompt] = "5"
			}
		}
	}
	ad := &qAdapter{reply: func(req adapters.GenRequest) (adapters.GenResult, error) {
		return okResult(answers[req.Messages[0].Content]), nil
	}}
	env := accuracyEnv(ad, schema.ProfileFull)
	if err := (Accuracy{Benches: benches, Python: fakeQPython{available: false}}).Run(context.Background(), env); err != nil {
		t.Fatal(err)
	}
	if len(ad.reqs) != 2 {
		t.Fatalf("requests = %d, want 2 (no requests for ungradable Python items)", len(ad.reqs))
	}
	acc := env.Run.Accuracy
	if len(acc.Benches) != 3 {
		t.Fatalf("benches = %d", len(acc.Benches))
	}
	he := acc.Benches[1]
	if he.ID != "humaneval" || he.Skipped == nil || *he.Skipped != schema.SkipUnsupported || he.Summary.N != 0 || len(he.Items) != 0 {
		t.Fatalf("humaneval should be skipped: %+v", he)
	}
	custom := acc.Benches[2]
	if custom.Summary.N != 1 || custom.Summary.Correct != 1 || custom.Summary.Errors != 1 {
		t.Fatalf("custom summary = %+v, want 1 correct and 1 python error", custom.Summary)
	}
	var codeErr bool
	for _, it := range custom.Items {
		if it.Index == 20 {
			codeErr = it.Errored && it.ErrorKind == schema.AccuracyErrUnsupported && !it.OK && strings.Contains(it.Error, "python")
		}
	}
	if !codeErr {
		t.Fatalf("custom code item not recorded as unsupported error: %+v", custom.Items)
	}
	skips := map[string]string{}
	for _, s := range env.Run.Skips {
		skips[s.Test] = s.Reason
	}
	if skips["qbench:humaneval"] != schema.SkipUnsupported || skips["qbench:custom:python"] != schema.SkipUnsupported {
		t.Fatalf("skips = %v", skips)
	}
	found := false
	for _, w := range env.Run.Hardware.DetectionWarnings {
		if strings.Contains(w, "python") {
			found = true
		}
	}
	if !found {
		t.Fatal("no python-unavailable warning recorded")
	}
	// Summary accuracy serializes null for the skipped bench.
	b, err := json.Marshal(he)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), `"accuracy":null`) {
		t.Errorf("skipped bench JSON lacks null accuracy: %s", b)
	}
}

func TestAccuracyPhaseErrorsExcludedFromAccuracy(t *testing.T) {
	benches := qbenchSubset(t, map[string][]int{"gsm8k": {0, 1}, "mmlu_pro": {0}})
	var gsm0, gsm1 string
	for _, b := range benches {
		for _, it := range b.Items {
			if it.Bench == "gsm8k" && it.Index == 0 {
				gsm0 = it.Prompt
			}
			if it.Bench == "gsm8k" && it.Index == 1 {
				gsm1 = it.Prompt
			}
		}
	}
	ad := &qAdapter{reply: func(req adapters.GenRequest) (adapters.GenResult, error) {
		p := req.Messages[0].Content
		switch p {
		case gsm0:
			return okResult("#### 18"), nil
		case gsm1:
			return adapters.GenResult{}, &adapters.HTTPError{Status: 500, Body: "boom"}
		default:
			// mmlu: no finish reason -> truncated stream, not a wrong answer.
			return adapters.GenResult{Text: "I"}, nil
		}
	}}
	env := accuracyEnv(ad, schema.ProfileFull)
	if err := (Accuracy{Benches: benches, Python: fakeQPython{available: true}}).Run(context.Background(), env); err != nil {
		t.Fatal(err)
	}
	acc := env.Run.Accuracy
	gsm := acc.Benches[0]
	if gsm.Summary.N != 1 || gsm.Summary.Correct != 1 || gsm.Summary.Errors != 1 {
		t.Fatalf("gsm summary = %+v", gsm.Summary)
	}
	if len(gsm.Items) != 2 || gsm.Items[0].Errored || !gsm.Items[1].Errored || gsm.Items[1].ErrorKind != schema.AccuracyErrHTTP {
		t.Fatalf("gsm items = %+v", gsm.Items)
	}
	mmlu := acc.Benches[1]
	if mmlu.Summary.N != 0 || mmlu.Summary.Errors != 1 || len(mmlu.Items) != 1 || mmlu.Items[0].ErrorKind != schema.AccuracyErrTruncated {
		t.Fatalf("mmlu items = %+v summary = %+v", mmlu.Items, mmlu.Summary)
	}
	if !env.Run.Complete {
		t.Fatal("item harness errors must not mark the run incomplete")
	}
}

func TestAccuracyPhaseCancelledStillStoresSection(t *testing.T) {
	benches := qbenchSubset(t, map[string][]int{"gsm8k": {0}})
	ad := &qAdapter{}
	env := accuracyEnv(ad, schema.ProfileFull)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := (Accuracy{Benches: benches, Python: fakeQPython{available: true}}).Run(ctx, env)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if env.Run.Accuracy == nil || len(env.Run.Accuracy.Benches) != 1 {
		t.Fatalf("partial accuracy section = %+v", env.Run.Accuracy)
	}
	if len(ad.reqs) != 0 {
		t.Fatalf("sent %d requests after cancel", len(ad.reqs))
	}
	if b := env.Run.Accuracy.Benches[0]; b.Summary.N != 0 || len(b.Items) != 0 {
		t.Fatalf("cancelled bench should have no scored items: %+v", b)
	}
}

func TestAccuracyPhaseUntimedAndUncapped(t *testing.T) {
	benches := qbenchSubset(t, map[string][]int{"gsm8k": {0}})
	ad := &qAdapter{reply: func(req adapters.GenRequest) (adapters.GenResult, error) { return okResult("#### 18"), nil }}
	clk := &fakeClock{t: time.Unix(0, 0)}
	ad.advance = clk
	def := runner.Profiles(schema.ProfileFull)
	pl := runner.NewPlanner(clk, def)
	pl.BeginPhase(runner.P8)
	before := pl.Elapsed()
	env := &runner.Env{Adapter: ad, Clock: clk, Run: &schema.Run{Complete: true, Profile: schema.ProfileFull, SuiteVersion: schema.SuiteVersion},
		RunID: "qbench-untimed", Planner: pl, Profile: def, Slots: 1}
	if err := (Accuracy{Benches: benches, Python: fakeQPython{available: true}}).Run(context.Background(), env); err != nil {
		t.Fatal(err)
	}
	if after := pl.Elapsed(); after != before {
		t.Errorf("planner elapsed advanced by %s during paused P8 (clock advanced 1h during request)", after-before)
	}
}

// Without the user's explicit yes, no code from the model runs: the code tasks are not sent, and they have no result
// instead of a wrong one.
func TestAccuracyPhaseWithoutPermissionToRunCode(t *testing.T) {
	defer func(old bool) { RunModelCode = old }(RunModelCode)
	RunModelCode = false
	benches := qbenchSubset(t, map[string][]int{"humaneval": {0}, "custom": {0, 20}})
	ad := &qAdapter{reply: func(adapters.GenRequest) (adapters.GenResult, error) { return okResult("5"), nil }}
	env := accuracyEnv(ad, schema.ProfileFull)
	if err := (Accuracy{Benches: benches}).Run(context.Background(), env); err != nil {
		t.Fatal(err)
	}
	if len(ad.reqs) != 1 {
		t.Errorf("%d requests, want only the one task without code", len(ad.reqs))
	}
	he, custom := env.Run.Accuracy.Benches[0], env.Run.Accuracy.Benches[1]
	if he.Skipped == nil || *he.Skipped != schema.SkipRestricted || he.Summary.N != 0 || len(he.Items) != 0 {
		t.Errorf("humaneval = %+v", he)
	}
	if custom.Summary.N != 1 || custom.Summary.Correct != 1 || custom.Summary.Errors != 1 {
		t.Errorf("custom = %+v; a task that did not run must not count", custom.Summary)
	}
	for _, it := range custom.Items {
		if it.Index == 20 && (!it.Errored || !strings.HasPrefix(it.Error, "not run")) {
			t.Errorf("code task = %+v, want it marked as not run", it)
		}
	}
	if w := strings.Join(env.Run.Hardware.DetectionWarnings, "\n"); !strings.Contains(w, "--run-model-code") {
		t.Errorf("the warnings do not say how to allow it: %s", w)
	}
}
