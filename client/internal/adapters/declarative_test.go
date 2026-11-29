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

// chatOnlyServer records the path and decoded body of each POST and answers with a minimal chat SSE
// stream. Every other POST route (notably /v1/completions) is a 404, like RustingStrata.
func chatOnlyServer(t *testing.T) (*httptest.Server, func() (string, map[string]any)) {
	t.Helper()
	var mu sync.Mutex
	var lastPath string
	var lastBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			io.WriteString(w, `{"error":{"message":"no route"}}`)
			return
		}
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

// A chat request goes to {chat_prefix}/chat/completions; the default prefix is /v1.
func TestDeclarativeChatPath(t *testing.T) {
	for _, prefix := range []string{"", "/v1"} {
		srv, last := chatOnlyServer(t)
		eng := &data.Engine{ID: "t", Engine: "test", Name: "test", API: &data.API{
			Endpoints: data.APIEndpoints{ChatPrefix: prefix},
		}}
		a := newDeclarative(eng, srv.URL, "m", nil)
		if _, err := a.Complete(context.Background(), GenRequest{
			Messages: []Message{{Role: "user", Content: "hi"}}, MaxTokens: 1,
		}); err != nil {
			t.Fatal(err)
		}
		if got, _ := last(); got != "/v1/chat/completions" {
			t.Fatalf("chat request path = %q, want /v1/chat/completions", got)
		}
	}
}

// raw_completions: false turns a raw prompt into a single user turn and sends it to the chat route,
// never to /v1/completions (RustingStrata serves only /v1/chat/completions).
func TestDeclarativeRawPromptUsesChat(t *testing.T) {
	srv, last := chatOnlyServer(t)
	eng := &data.Engine{ID: "t", Engine: "test", Name: "test", API: &data.API{
		Endpoints: data.APIEndpoints{ChatPrefix: "/v1", RawCompletions: false},
	}}
	a := newDeclarative(eng, srv.URL, "m", nil)
	res, err := a.Complete(context.Background(), GenRequest{Raw: true, Prompt: "hello", MaxTokens: 1})
	if err != nil {
		t.Fatal(err)
	}
	p, body := last()
	if p != "/v1/chat/completions" {
		t.Fatalf("raw prompt path = %q, want /v1/chat/completions", p)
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
