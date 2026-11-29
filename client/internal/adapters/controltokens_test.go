package adapters

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"
)

func TestExtractControlTokens(t *testing.T) {
	for _, tc := range []struct {
		name, in string
		want     []string
	}{
		{"chatml", `{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}`, []string{"<|im_end|>", "<|im_start|>"}},
		{"llama3", `<|start_header_id|>{{r}}<|end_header_id|>{{c}}<|eot_id|>`, []string{"<|end_header_id|>", "<|eot_id|>", "<|start_header_id|>"}},
		{"gemma", `<start_of_turn>user\n{{c}}<end_of_turn>`, []string{"<end_of_turn>", "<start_of_turn>"}},
		{"mistral", `[INST] {{c}} [/INST]</s>`, []string{"</s>", "[/INST]", "[INST]"}},
		{"deepseek fullwidth", `<｜User｜>{{c}}<｜Assistant｜>`, []string{"<｜Assistant｜>", "<｜User｜>"}},
		{"plain text and think are not control tokens", `Answer: a < b and a | b, <think>x</think> {{ x }}`, nil},
	} {
		if got := ExtractControlTokens(tc.in); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s: got %q, want %q", tc.name, got, tc.want)
		}
	}
	long := strings.Repeat("x", 129)
	for _, tc := range []struct {
		name  string
		lists [][]string
		want  []string
	}{
		{"blanks, dups, newlines", [][]string{{"a", " ", "<x>x", "<x>x"}, {"line\nbreak"}}, []string{"<x>x"}},
		{"128 bytes kept, 129 dropped", [][]string{{strings.Repeat("y", 128), long}}, []string{strings.Repeat("y", 128)}},
		{"long verbatim bos does not displace real tokens", [][]string{{"<|im_end|>"}, {"<s>", long}}, []string{"<s>", "<|im_end|>"}},
	} {
		if got := MergeControlTokens(tc.lists...); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s: merge: %q", tc.name, got)
		}
	}
}

func TestControlTokensLlamaCpp(t *testing.T) {
	props := `{"default_generation_settings":{"n_ctx":4096},"total_slots":1,"build_info":"b5000-abcdef1","chat_template":"<|im_start|>{{role}}<|im_end|>","bos_token":"<s>","eos_token":"<|im_end|>"}`
	f := fake(t, map[string]http.HandlerFunc{"/props": func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, props) }})
	ad := mkAd(t, "llama.cpp", f.URL, "m")
	cr, ok := ad.(ControlTokenReader)
	if !ok {
		t.Fatal("llama.cpp adapter must implement ControlTokenReader")
	}
	got, err := cr.ControlTokens(context.Background())
	if err != nil || !reflect.DeepEqual(got, []string{"<s>", "<|im_end|>", "<|im_start|>"}) {
		t.Fatalf("got %q err %v", got, err)
	}
	if !ad.Capabilities().Tools {
		t.Error("llama.cpp profile declares tools")
	}
	// Engine without the endpoint: error, callers fall back to the generic list.
	g := fake(t, map[string]http.HandlerFunc{})
	if _, err := mkAd(t, "llama.cpp", g.URL, "m").(ControlTokenReader).ControlTokens(context.Background()); err == nil {
		t.Error("want error when /props is missing")
	}
}

func TestControlTokensOllama(t *testing.T) {
	show := `{"template":"{{ if .System }}<|start_header_id|>system<|end_header_id|>{{ .System }}<|eot_id|>{{ end }}","parameters":"stop                           \"<|eot_id|>\"\nstop \"\\n\"\ntop_k 20"}`
	f := fake(t, map[string]http.HandlerFunc{"/api/show": func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, show) }})
	got, err := mkAd(t, "ollama", f.URL, "m").(ControlTokenReader).ControlTokens(context.Background())
	want := []string{"<|end_header_id|>", "<|eot_id|>", "<|start_header_id|>"}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q err %v", got, err)
	}
	if mkAd(t, "ollama", f.URL, "m").Capabilities().Tools {
		t.Error("ollama native adapter does not send tool messages")
	}
}

func TestToolMessagesAndReasoningCaptured(t *testing.T) {
	sse := `data: {"choices":[{"delta":{"reasoning_content":"think "}}]}` + "\n\n" +
		`data: {"choices":[{"delta":{"reasoning":"more"},"finish_reason":"length"}],"usage":{"prompt_tokens":3,"completion_tokens":2}}` + "\n\n" + "data: [DONE]\n\n"
	f := fake(t, map[string]http.HandlerFunc{
		"/v1/models": func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, `{"data":[{"id":"m"}]}`) },
		"/v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, sse)
		}})
	req := GenRequest{Messages: []Message{
		{Role: "user", Content: "q"},
		{Role: "assistant", ToolCalls: []ToolCall{{ID: "c1", Type: "function", Function: ToolFunction{Name: "f", Arguments: "{}"}}}},
		{Role: "tool", ToolCallID: "c1", Content: "r"}},
		Tools: []any{map[string]any{"type": "function"}}, MaxTokens: 8}
	res, err := mkAd(t, "vllm", f.URL, "m").Complete(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "" || res.Reasoning != "think more" {
		t.Errorf("text %q reasoning %q", res.Text, res.Reasoning)
	}
	b := f.last("/v1/chat/completions")
	if b["tools"] == nil || !strings.Contains(string(mustJSON(b["messages"])), `"tool_call_id":"c1"`) || !strings.Contains(string(mustJSON(b["messages"])), `"tool_calls"`) {
		t.Errorf("body: %v", b)
	}
}

func mustJSON(v any) []byte {
	b, _ := json.Marshal(v)
	return b
}
