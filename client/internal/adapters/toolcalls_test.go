package adapters

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"testing"
)

// TestOAIStreamToolCalls checks that OpenAI-style tool calls, streamed as fragments (id/name once,
// arguments in pieces), merge into one call with valid JSON arguments and count as output.
func TestOAIStreamToolCalls(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{"/v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, `data: {"choices":[{"delta":{"role":"assistant","content":null}}]}`+"\n\n")
		io.WriteString(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":"}}]}}]}`+"\n\n")
		io.WriteString(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Kyoto\"}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n")
		io.WriteString(w, `data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":7}}`+"\n\n")
		io.WriteString(w, "data: [DONE]\n\n")
	}})
	ad := mkAd(t, "generic", f.URL, "m")
	res, err := ad.Complete(context.Background(), GenRequest{
		Messages: []Message{{Role: "user", Content: "weather?"}},
		Tools:    []any{map[string]any{"type": "function"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.ToolCalls) != 1 {
		t.Fatalf("tool calls = %+v", res.ToolCalls)
	}
	tc := res.ToolCalls[0]
	if tc.ID != "call_1" || tc.Function.Name != "get_weather" {
		t.Fatalf("tool call = %+v", tc)
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err != nil || args["city"] != "Kyoto" {
		t.Fatalf("arguments %q err %v", tc.Function.Arguments, err)
	}
	if res.Text != "" || res.FinishReason != "tool_calls" {
		t.Fatalf("text %q finish %q", res.Text, res.FinishReason)
	}
	if res.PromptTokens != 12 || res.CompletionTokens != 7 {
		t.Fatalf("usage %d/%d", res.PromptTokens, res.CompletionTokens)
	}
	if res.TFirst.IsZero() || res.TLast.Before(res.TFirst) {
		t.Fatalf("timing T0 %v TFirst %v TLast %v", res.T0, res.TFirst, res.TLast)
	}
	body := f.last("/v1/chat/completions")
	if body == nil || body["tools"] == nil {
		t.Fatalf("request did not carry tools: %v", body)
	}
}
