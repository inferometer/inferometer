package adapters

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
)

// Shapes captured from a real Strata 0.1.45 server (2026-11-28).
func strataServer(t *testing.T) (*httptest.Server, func() map[string]any) {
	var mu sync.Mutex
	var last map[string]any
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		io.WriteString(w, `{"status": "ok", "max_context": 131072, "model": "inkling-2-mini-iq4_nl", "loaded": true, "service": "strata"}`)
	})
	mux.HandleFunc("GET /props", func(w http.ResponseWriter, _ *http.Request) { // llama.cpp look-alike
		io.WriteString(w, `{"default_generation_settings": {"n_ctx": 131072, "params": {}}, "total_slots": 1, "model_alias": "inkling-2-mini-iq4_nl"}`)
	})
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, _ *http.Request) {
		io.WriteString(w, `{"object": "list", "data": [{"id": "inkling-2-mini-iq4_nl", "object": "model", "meta": {"n_ctx": 131072}}]}`)
	})
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, _ *http.Request) {
		io.WriteString(w, `{"engine": {"model": "inkling-2-mini-iq4_nl", "max_context": 131072, "version": "0.1.45", "context": 131072, "batch_slots": 0, "engine": "0.1.45", "backend": "cuda"}, "totals": {"drafts_offered": 0}}`)
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var b map[string]any
		json.NewDecoder(r.Body).Decode(&b)
		mu.Lock()
		last = b
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, `data: {"id": "c", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]}`+"\n\n")
		io.WriteString(w, ": keep-alive\n\n")
		io.WriteString(w, `data: {"id": "c", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": null}]}`+"\n\n")
		io.WriteString(w, `data: {"id": "c", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}], "usage": {"prompt_tokens": 16, "completion_tokens": 3, "total_tokens": 19}, "timings": {"cache_n": 0, "prompt_n": 16, "prompt_ms": 535.7, "prompt_per_second": 29.9, "predicted_n": 3, "predicted_ms": 83.4, "predicted_per_second": 36.0, "draft_n": 0, "draft_n_accepted": 0}}`+"\n\n")
		io.WriteString(w, "data: [DONE]\n\n")
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(404)
		io.WriteString(w, `{"error": {"message": "not found"}}`)
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, func() map[string]any { mu.Lock(); defer mu.Unlock(); return last }
}

func TestStrataDetectBeatsLlamaCpp(t *testing.T) {
	srv, _ := strataServer(t)
	a, scores := DetectBest(context.Background(), srv.URL, nil)
	if a == nil || a.Name() != "strata" {
		t.Fatalf("detected %v, scores %v", a, scores)
	}
}

func TestStrataProbeAndComplete(t *testing.T) {
	srv, last := strataServer(t)
	f, _ := Get("strata")
	a := f(srv.URL, "", nil)
	ei, mi, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ei.Version != "0.1.45" || ei.NCtx != 131072 || ei.Slots != 1 || len(mi.Evidence.ServedIDs) != 1 || ei.Backend != "cuda" {
		t.Fatalf("probe: %+v %+v", ei, mi)
	}
	res, err := a.Complete(context.Background(), GenRequest{Raw: true, Prompt: "hello", MaxTokens: 3, DisableThinking: true})
	if err != nil {
		t.Fatal(err)
	}
	b := last()
	if b["reasoning_effort"] != "none" || b["messages"] == nil {
		t.Fatalf("request body: %v", b)
	}
	if res.Native == nil || res.Native.TGTokPerSec != 36.0 || res.Native.PPTokPerSec != 29.9 || res.CompletionTokens != 3 {
		t.Fatalf("result: %+v native %+v", res, res.Native)
	}
}

// Precedence: Strata (mimics /props) -> strata, real llama.cpp -> llama.cpp, unknown OpenAI server -> generic.
func TestDetectionPrecedence(t *testing.T) {
	strataSrv, _ := strataServer(t)
	llama := fake(t, llamaRoutes(t))
	unknown := fake(t, map[string]http.HandlerFunc{"/v1/models": fx(t, "sglang/models.json", "application/json")})
	for _, c := range []struct{ url, want string }{{strataSrv.URL, "strata"}, {llama.URL, "llama.cpp"}, {unknown.URL, "generic"}} {
		a, scores := DetectBest(context.Background(), c.url, nil)
		if a == nil || a.Name() != c.want {
			t.Errorf("want %s got %v scores %v", c.want, a, scores)
		}
	}
	// llama.cpp must explicitly refuse a Strata-family /health, not just be outscored.
	if s, _ := mkAd(t, "llama.cpp", strataSrv.URL, "").Detect(context.Background()); s != 0 {
		t.Errorf("llama.cpp claimed a strata server: %d", s)
	}
	// Unverified owner-requested profiles stay at low scores on a plain Strata server.
	for _, n := range []string{"rustingstrata", "polystrata", "ninfer", "basalt"} {
		if s, _ := mkAd(t, n, strataSrv.URL, "").Detect(context.Background()); s >= 90 {
			t.Errorf("%s scored %d on strata", n, s)
		}
	}
}

// max_tokens=1 on Strata: role chunk with empty content, then one final chunk (finish+usage+timings), no content delta.
func TestStrataSingleTokenTTFT(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{"/v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`+"\n\n")
		io.WriteString(w, `data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":16,"completion_tokens":1,"total_tokens":17},"timings":{"prompt_n":16,"prompt_ms":500,"prompt_per_second":32,"predicted_n":1,"predicted_ms":30,"predicted_per_second":33}}`+"\n\n")
		io.WriteString(w, "data: [DONE]\n\n")
	}})
	res, err := mkAd(t, "strata", f.URL, "m").Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}, MaxTokens: 1})
	if err != nil {
		t.Fatal(err)
	}
	if res.TFirst.IsZero() || res.TFirst.Before(res.T0) || !res.TLast.Equal(res.TFirst) || len(res.Chunks) != 1 || res.Chunks[0].Tokens != 1 {
		t.Fatalf("TFirst=%v T0=%v chunks=%v", res.TFirst, res.T0, res.Chunks)
	}
}

// Basalt-Ampere v0.12.0-ampere.1 also answers as KoboldCpp and fills llama.cpp's /props. Taken for KoboldCpp it was measured
// with the wrong profile: no context length, no switch for thinking.
func TestDetectBasaltThatAnswersAsOthers(t *testing.T) {
	replies := map[string]string{
		"/v1/models":         `{"object":"list","data":[{"id":"m","owned_by":"basalt","meta":{"n_ctx":36864}}]}`,
		"/health":            `{"status":"ok","max_context":36864,"service":"basalt"}`,
		"/props":             `{"default_generation_settings":{"n_ctx":36864},"total_slots":1,"model_path":"/m/m.basalt","build_info":"basalt v0.12.0"}`,
		"/api/extra/version": `{"result":"KoboldCpp","version":"1.122.1-basalt-raw"}`,
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, ok := replies[r.URL.Path]
		if !ok {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()
	a, scores := DetectBest(context.Background(), srv.URL, srv.Client())
	if a == nil || a.Name() != "basalt" {
		t.Fatalf("detected %v, scores %v", a, scores)
	}
	if ei, _, err := a.Probe(context.Background()); err != nil || ei.NCtx != 36864 {
		t.Fatalf("n_ctx %d, err %v", ei.NCtx, err)
	}
}

// Without ignore_eos a model that ends at once on filler text gives no tokens, and the run stops at its warmup.
func TestBasaltIgnoreEOS(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{
		"/v1/chat/completions": fx(t, "llamacpp/chat_stream.sse", "text/event-stream"),
		"/v1/completions":      fx(t, "llamacpp/chat_stream.sse", "text/event-stream"),
	})
	a := mkAd(t, "basalt", f.URL, "m")
	for path, req := range map[string]GenRequest{
		"/v1/chat/completions": {Messages: []Message{{Role: "user", Content: "hi"}}, MaxTokens: 8},
		"/v1/completions":      {Raw: true, Prompt: "hi", MaxTokens: 8},
	} {
		if _, err := a.Complete(context.Background(), req); err != nil {
			t.Fatal(err)
		}
		if _, sent := f.last(path)["ignore_eos"]; sent {
			t.Fatalf("%s: ignore_eos sent without being asked for: %v", path, f.last(path))
		}
		req.IgnoreEOS = true
		if _, err := a.Complete(context.Background(), req); err != nil {
			t.Fatal(err)
		}
		if f.last(path)["ignore_eos"] != true {
			t.Fatalf("%s: ignore_eos not sent: %v", path, f.last(path))
		}
	}
}
