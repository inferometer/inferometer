package runner

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/prompt"
	"github.com/inferometer/inferometer/schema"
)

// chatOnlyEngine serves only POST /v1/chat/completions (404 on /v1/completions), like RustingStrata.
// It records every request path and body so the test can assert the warmup route and shape.
type chatOnlyEngine struct {
	mu     sync.Mutex
	paths  []string
	bodies []map[string]any
}

func (c *chatOnlyEngine) handler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			io.WriteString(w, `{"error":{"message":"no route"}}`)
			return
		}
		var b map[string]any
		_ = json.NewDecoder(r.Body).Decode(&b)
		c.mu.Lock()
		c.paths = append(c.paths, r.URL.Path)
		c.bodies = append(c.bodies, b)
		c.mu.Unlock()
		n := 1
		if v, ok := b["max_tokens"].(float64); ok && int(v) > 1 {
			n = int(v)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`+"\n\n")
		for i := 0; i < n; i++ {
			io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]}`+"\n\n")
		}
		io.WriteString(w, `data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":512,"completion_tokens":`+
			itoa(n)+`,"total_tokens":`+itoa(512+n)+`},"timings":{"prompt_n":512,"prompt_ms":1000,"prompt_per_second":512,"predicted_n":`+itoa(n)+`,"predicted_ms":500,"predicted_per_second":`+itoa(2*n)+`}}`+"\n\n")
		io.WriteString(w, "data: [DONE]\n\n")
	}
}

func (c *chatOnlyEngine) snapshot() ([]string, []map[string]any) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]string(nil), c.paths...), append([]map[string]any(nil), c.bodies...)
}

// The P2 warmup must succeed against an engine that has no /v1/completions route and declares
// raw_completions: false (RustingStrata). Before the fix the chat body was posted to the declared
// chat_path /v1/completions and every run died in P2 with a 404.
func TestWarmupUsesChatRoute(t *testing.T) {
	eng := &chatOnlyEngine{}
	srv := httptest.NewServer(eng.handler())
	defer srv.Close()

	f, ok := adapters.Get("rustingstrata")
	if !ok {
		t.Fatal("rustingstrata adapter not registered")
	}
	a := f(srv.URL, "m", nil)
	if a.Capabilities().RawCompletions {
		t.Fatal("rustingstrata must declare raw_completions: false")
	}
	clk := RealClock
	def := Profiles(schema.ProfileQuick)
	env := &Env{
		Adapter: a, Prompts: prompt.New(), Clock: clk,
		Run:     &schema.Run{},
		RunID:   "test",
		Planner: NewPlanner(clk, def), Profile: def,
	}
	if err := (WarmupPhase{}).Run(context.Background(), env); err != nil {
		t.Fatalf("warmup: %v", err)
	}

	paths, bodies := eng.snapshot()
	if len(paths) == 0 {
		t.Fatal("warmup made no requests")
	}
	for i, p := range paths {
		if p != "/v1/chat/completions" {
			t.Fatalf("warmup request %d went to %q, want /v1/chat/completions", i, p)
		}
	}
	// The warmup prompt is chat-shaped (system + user), never a raw completions body.
	last := bodies[len(bodies)-1]
	if _, ok := last["prompt"]; ok {
		t.Fatalf("warmup used a raw completions body: %v", last)
	}
	if msgs, _ := last["messages"].([]any); len(msgs) == 0 {
		t.Fatalf("warmup sent no messages: %v", last)
	}

	// A raw prompt on an engine without a raw endpoint arrives as one user turn on the chat route.
	if _, err := a.Complete(context.Background(), adapters.GenRequest{Raw: true, Prompt: "hello", MaxTokens: 1}); err != nil {
		t.Fatalf("raw prompt: %v", err)
	}
	paths, bodies = eng.snapshot()
	if got := paths[len(paths)-1]; got != "/v1/chat/completions" {
		t.Fatalf("raw prompt path = %q, want /v1/chat/completions", got)
	}
	msgs, _ := bodies[len(bodies)-1]["messages"].([]any)
	if len(msgs) != 1 {
		t.Fatalf("raw prompt: want one user turn, got %v", bodies[len(bodies)-1]["messages"])
	}
	if m, _ := msgs[0].(map[string]any); m["role"] != "user" || m["content"] != "hello" {
		t.Fatalf("raw prompt user turn = %v", msgs[0])
	}
}
