package phases

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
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
	got, retried, err := completeTask(context.Background(), env, taskReq(64))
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
		{Text: "Final answer: 42", FinishReason: "length"}, // still length, but the answer is present
	}}
	env := newEnv(t, ad, schema.ProfileQuick)
	got, retried, err := completeTask(context.Background(), env, taskReq(64))
	if err != nil {
		t.Fatal(err)
	}
	if retried || got.Text != "Final answer: 42" || len(ad.calls) != 1 {
		t.Fatalf("got %+v retried=%v calls=%d", got, retried, len(ad.calls))
	}
}

func TestCompleteTaskDoesNotRetryEmptyContent(t *testing.T) {
	// Empty content is the reasoning-only fallback's job, not the truncation retry's.
	ad := &scriptedAdapter{responses: []adapters.GenResult{
		{Reasoning: "thinking", FinishReason: "length"},
	}}
	env := newEnv(t, ad, schema.ProfileQuick)
	_, retried, err := completeTask(context.Background(), env, taskReq(64))
	if err != nil {
		t.Fatal(err)
	}
	if retried || len(ad.calls) != 1 {
		t.Fatalf("retried=%v calls=%d", retried, len(ad.calls))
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
