package adapters

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/inferometer/inferometer/data"
)

// chatPathServer records the path and decoded body of each POST and answers with a minimal chat SSE stream.
func chatPathServer(t *testing.T) (*httptest.Server, func() (string, map[string]any)) {
	t.Helper()
	var mu sync.Mutex
	var lastPath string
	var lastBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var b map[string]any
		_ = json.NewDecoder(r.Body).Decode(&b)
		mu.Lock()
		lastPath, lastBody = r.URL.Path, b
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`+"\n\n")
		io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(srv.Close)
	return srv, func() (string, map[string]any) {
		mu.Lock()
		defer mu.Unlock()
		return lastPath, lastBody
	}
}

// A chat request goes to {chat_prefix}{chat_path}; an unset chat_path keeps /chat/completions.
func TestDeclarativeChatPath(t *testing.T) {
	cases := []struct{ name, prefix, chatPath, want string }{
		{"default", "/v1", "", "/v1/chat/completions"},
		{"default prefix", "", "", "/v1/chat/completions"},
		{"override", "/v1", "/completions", "/v1/completions"},
		{"override custom prefix", "/api/v0", "/completions", "/api/v0/completions"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			srv, last := chatPathServer(t)
			eng := &data.Engine{ID: "t", Engine: "test", Name: "test", API: &data.API{
				Endpoints: data.APIEndpoints{ChatPrefix: c.prefix, ChatPath: c.chatPath},
			}}
			a := newDeclarative(eng, srv.URL, "m", nil)
			if _, err := a.Complete(context.Background(), GenRequest{
				Messages: []Message{{Role: "user", Content: "hi"}}, MaxTokens: 1,
			}); err != nil {
				t.Fatal(err)
			}
			if got, _ := last(); got != c.want {
				t.Fatalf("chat request path = %q, want %q", got, c.want)
			}
		})
	}
}

// raw_completions: false still turns a raw prompt into a single user turn, and that chat body now
// goes to the declared chat_path (RustingStrata: POST /v1/completions).
func TestDeclarativeRawPromptUsesChatPath(t *testing.T) {
	srv, last := chatPathServer(t)
	eng := &data.Engine{ID: "t", Engine: "test", Name: "test", API: &data.API{
		Endpoints: data.APIEndpoints{ChatPrefix: "/v1", ChatPath: "/completions", RawCompletions: false},
	}}
	a := newDeclarative(eng, srv.URL, "m", nil)
	res, err := a.Complete(context.Background(), GenRequest{Raw: true, Prompt: "hello", MaxTokens: 1})
	if err != nil {
		t.Fatal(err)
	}
	p, body := last()
	if p != "/v1/completions" {
		t.Fatalf("raw prompt path = %q, want /v1/completions", p)
	}
	if _, ok := body["prompt"]; ok {
		t.Fatalf("raw prompt must not use the completions body: %v", body)
	}
	msgs, _ := body["messages"].([]any)
	if len(msgs) != 1 {
		t.Fatalf("want one user turn, got %v", body["messages"])
	}
	if m, _ := msgs[0].(map[string]any); m["role"] != "user" || m["content"] != "hello" {
		t.Fatalf("user turn = %v", msgs[0])
	}
	if res.Text != "Hi" {
		t.Fatalf("text = %q", res.Text)
	}
}
