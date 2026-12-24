package phases

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/tasks"
)

// scriptedAdapter returns one scripted result per Complete call.
type scriptedAdapter struct {
	mu        sync.Mutex
	responses []adapters.GenResult
	errs      []error
	calls     []adapters.GenRequest
}

func (a *scriptedAdapter) Name() string                        { return "scripted" }
func (a *scriptedAdapter) Detect(context.Context) (int, error) { return 100, nil }
func (a *scriptedAdapter) Probe(context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	return schema.EngineInfo{}, schema.ModelInfo{}, nil
}
func (a *scriptedAdapter) Tokenize(context.Context, string) (int, bool, error) { return 0, false, nil }
func (a *scriptedAdapter) Capabilities() adapters.Caps                         { return adapters.Caps{} }
func (a *scriptedAdapter) ParseFlags(string) (map[string]any, map[string]any)  { return nil, nil }
func (a *scriptedAdapter) Complete(_ context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.calls = append(a.calls, req)
	i := len(a.calls) - 1
	if i >= len(a.responses) {
		return adapters.GenResult{}, errors.New("unexpected call")
	}
	var err error
	if i < len(a.errs) {
		err = a.errs[i]
	}
	return a.responses[i], err
}

func taskReq(maxTokens int) adapters.GenRequest {
	return adapters.GenRequest{Messages: []adapters.Message{{Role: "user", Content: "question"}}, MaxTokens: maxTokens}
}

func TestCompleteTaskRetriesTruncatedAnswer(t *testing.T) {
	ad := &scriptedAdapter{responses: []adapters.GenResult{
		{Text: "Let me work through this step by step.", FinishReason: "length"},
		{Text: "Final answer: 42", FinishReason: "stop"},
	}}
	env := newEnv(t, ad, schema.ProfileQuick)
	got, retried, err := completeTask(context.Background(), env, "arith_word", taskReq(64))
	if err != nil {
		t.Fatal(err)
	}
	if !retried || got.Text != "Final answer: 42" || got.FinishReason != "stop" {
		t.Fatalf("got %+v retried=%v", got, retried)
	}
	if len(ad.calls) != 2 || ad.calls[1].MaxTokens != 64+truncationAllowance {
		t.Fatalf("calls = %d, second max_tokens = %d", len(ad.calls), ad.calls[len(ad.calls)-1].MaxTokens)
	}
}

func TestCompleteTaskDoesNotRetryAFinalAnswer(t *testing.T) {
	ad := &scriptedAdapter{responses: []adapters.GenResult{
		{Text: "Final answer: 42\n\nThis is", FinishReason: "length"}, // still length, but the answer line is finished
	}}
	env := newEnv(t, ad, schema.ProfileQuick)
	got, retried, err := completeTask(context.Background(), env, "arith_word", taskReq(64))
	if err != nil {
		t.Fatal(err)
	}
	if retried || !strings.HasPrefix(got.Text, "Final answer: 42\n") || len(ad.calls) != 1 {
		t.Fatalf("got %+v retried=%v calls=%d", got, retried, len(ad.calls))
	}
}

// Suite 1.7 did not retry once "Final answer:" had started, so 142 public kv_retrieve items were scored wrong for a
// correct answer that the token limit had cut.
func TestCompleteTaskRetriesUnfinishedAnswer(t *testing.T) {
	for _, tc := range []struct {
		name, family string
		first        adapters.GenResult
	}{
		{"answer line cut", "kv_retrieve", adapters.GenResult{Text: "Final answer: abc123, de", FinishReason: "length"}},
		{"instruction reply cut", "constraints", adapters.GenResult{Text: "A quiet morning in", FinishReason: "length"}},
		{"budget spent on reasoning", "arith_word", adapters.GenResult{Reasoning: "thinking", FinishReason: "length"}},
	} {
		ad := &scriptedAdapter{responses: []adapters.GenResult{tc.first, {Text: "full reply", FinishReason: "stop"}}}
		got, retried, err := completeTask(context.Background(), newEnv(t, ad, schema.ProfileQuick), tc.family, taskReq(64))
		if err != nil || !retried || got.Text != "full reply" || len(ad.calls) != 2 || ad.calls[1].MaxTokens != 64+1024 {
			t.Errorf("%s: %+v retried=%v err=%v calls=%d", tc.name, got, retried, err, len(ad.calls))
		}
	}
}

// A failed retry must not fall back to the unfinished first attempt, which would be scored as a wrong answer.
func TestCompleteTaskFailedRetryIsAnError(t *testing.T) {
	first := adapters.GenResult{Text: "Let me work", FinishReason: "length"}
	it, _ := tasks.ItemAt(2, "arith_word", 0)
	for _, tc := range []struct {
		err  error
		kind string
	}{{&adapters.HTTPError{Status: 500}, errKindHTTP}, {context.DeadlineExceeded, errKindTimeout}} {
		ad := &scriptedAdapter{responses: []adapters.GenResult{first, {}}, errs: []error{nil, tc.err}}
		_, retried, err := completeTask(context.Background(), newEnv(t, ad, schema.ProfileQuick), "arith_word", taskReq(64))
		if err == nil || !retried {
			t.Fatalf("%s: err=%v retried=%v", tc.kind, err, retried)
		}
		if ti := erroredTask(it, err); !ti.Errored || ti.ErrorKind != tc.kind {
			t.Errorf("%s: %+v", tc.kind, ti)
		}
	}
}

// deadlineAdapter records the time left on each attempt and uses up some of it.
type deadlineAdapter struct {
	scriptedAdapter
	left []time.Duration
}

func (a *deadlineAdapter) Complete(ctx context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	d, _ := ctx.Deadline()
	a.left = append(a.left, time.Until(d))
	time.Sleep(50 * time.Millisecond)
	return a.scriptedAdapter.Complete(ctx, req)
}

func TestCompleteTaskAttemptsHaveTheirOwnLimit(t *testing.T) {
	ad := &deadlineAdapter{scriptedAdapter: scriptedAdapter{responses: []adapters.GenResult{
		{Text: "work", FinishReason: "length"}, {Text: "Final answer: 1", FinishReason: "stop"}}}}
	if _, _, err := completeTask(context.Background(), newEnv(t, ad, schema.ProfileQuick), "arith_word", taskReq(64)); err != nil {
		t.Fatal(err)
	}
	for i, tokens := range []int{64, 64 + 1024} {
		if want := attemptTimeout(tokens); ad.left[i] > want || ad.left[i] < want-40*time.Millisecond {
			t.Errorf("attempt %d has %s left, want %s", i, ad.left[i], want)
		}
	}
}

func TestCompleteTaskFullContextIsUnavailable(t *testing.T) {
	ad := &scriptedAdapter{responses: []adapters.GenResult{{Text: "Final answer: ab", FinishReason: "length", PromptTokens: 8150, CompletionTokens: 40}}}
	env := newEnv(t, ad, schema.ProfileQuick)
	env.NCtx = 8192
	_, _, err := completeTask(context.Background(), env, "kv_retrieve", taskReq(256))
	it, _ := tasks.ItemAt(2, "kv_retrieve", 2)
	if ti := erroredTask(it, err); ti.ErrorKind != schema.TaskErrUnavailable || len(ad.calls) != 1 {
		t.Errorf("err=%v item=%+v calls=%d", err, ti, len(ad.calls))
	}
}

// The non-task path (perf, oracle, canary, fidelity, template checks) must not take the truncation retry.
func TestCompleteWithAllowanceDoesNotRetryTruncation(t *testing.T) {
	ad := &scriptedAdapter{responses: []adapters.GenResult{
		{Text: "partial step-by-step answer", FinishReason: "length"},
	}}
	env := newEnv(t, ad, schema.ProfileQuick)
	got, err := completeWithAllowance(context.Background(), env, taskReq(64))
	if err != nil {
		t.Fatal(err)
	}
	if got.Text != "partial step-by-step answer" || len(ad.calls) != 1 {
		t.Fatalf("got %+v calls=%d, want one non-retried call", got, len(ad.calls))
	}
}
