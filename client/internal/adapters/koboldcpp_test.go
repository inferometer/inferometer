package adapters

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// TestKoboldCppJinjaHonoursDisableThinking models the real failure: KoboldCpp only puts the answer in
// `content` when the model chat template is active (--jinja) and the request carries
// chat_template_kwargs.enable_thinking=false. Without the kwargs the answer arrives only in
// reasoning_content, which is what left task `content` empty before the launch-profile fix.
func TestKoboldCppJinjaHonoursDisableThinking(t *testing.T) {
	var mu sync.Mutex
	var bodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		bodies = append(bodies, body)
		mu.Unlock()

		thinkingOff := false
		if kw, ok := body["chat_template_kwargs"].(map[string]any); ok {
			if v, ok := kw["enable_thinking"].(bool); ok && !v {
				thinkingOff = true
			}
		}
		content, reasoning := "", "The reasoning channel says Final answer: 42"
		if thinkingOff {
			content, reasoning = "Final answer: 42", ""
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: %s\n\n", mustJSONString(map[string]any{
			"choices": []any{map[string]any{"delta": map[string]any{"content": content, "reasoning_content": reasoning}}},
		}))
		fmt.Fprintf(w, "data: %s\n\n", mustJSONString(map[string]any{
			"choices": []any{map[string]any{"delta": map[string]any{}, "finish_reason": "stop"}},
		}))
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(srv.Close)

	a := mkAd(t, "koboldcpp", srv.URL, "m")
	ctx := context.Background()
	req := GenRequest{Messages: []Message{{Role: "user", Content: "question"}}, MaxTokens: 16, DisableThinking: true}

	got, err := a.Complete(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if got.Text != "Final answer: 42" || got.Reasoning != "" {
		t.Fatalf("with thinking disabled: text=%q reasoning=%q", got.Text, got.Reasoning)
	}
	mu.Lock()
	first := bodies[0]
	mu.Unlock()
	kw, _ := first["chat_template_kwargs"].(map[string]any)
	if v, _ := kw["enable_thinking"].(bool); v {
		t.Fatalf("request did not ask for thinking off: %v", first)
	}

	// Without the request kwargs the same fake engine reasons instead of answering in content.
	req.DisableThinking = false
	got, err = a.Complete(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if got.Text != "" || got.Reasoning == "" {
		t.Fatalf("without thinking disabled: text=%q reasoning=%q", got.Text, got.Reasoning)
	}
}

func mustJSONString(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return string(b)
}

func TestLaunchArgsForEngine(t *testing.T) {
	for _, tc := range []struct{ engine, want string }{
		{"rustingstrata", "--cache-ram 0"},
		{"koboldcpp", "--jinja"},
	} {
		if got := strings.Join(LaunchArgsForEngine(tc.engine), " "); got != tc.want {
			t.Errorf("%s launch args = %q, want %q", tc.engine, got, tc.want)
		}
	}
}
