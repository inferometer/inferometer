package adapters

import (
	"context"
	"net/http"
	"testing"
)

// The six P-08 engines are all OpenAI-compatible. The four with verified captures keep their own tests;
// TGI and MLX-LM are declarative profiles registered from data/engines/*.yaml. These tests pin that the
// profiles are loadable, detectable and usable through the same registry as the Go adapters.
func jsonRoute(body string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(body))
	}
}

func TestTGIDeclarativeAdapter(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{
		"/info":                jsonRoute(`{"model_id":"Qwen/Qwen3-8B","max_total_tokens":32768,"max_concurrent_requests":64,"api_version":"2.4.1","speculate":0}`),
		"/v1/models":           jsonRoute(`{"data":[{"id":"Qwen/Qwen3-8B","max_model_len":32768}]}`),
		"/v1/chat/completions": fx(t, "llamacpp/chat_stream.sse", "text/event-stream"),
	})
	a := mkAd(t, "tgi", f.URL, "")
	if name := a.Name(); name != "tgi" {
		t.Fatalf("name = %q", name)
	}
	if score, err := a.Detect(context.Background()); err != nil || score < 90 {
		t.Fatalf("detect = %d, %v", score, err)
	}
	ei, mi, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ei.Version != "2.4.1" || ei.NCtx != 32768 || ei.Slots != 64 || ei.SpecDecoding {
		t.Fatalf("%+v", ei)
	}
	if len(mi.Evidence.ServedIDs) == 0 || mi.Evidence.ServedIDs[0] != "Qwen/Qwen3-8B" {
		t.Fatalf("%+v", mi.Evidence)
	}
	if _, err := a.Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}, MaxTokens: 2}); err != nil {
		t.Fatal(err)
	}
	if f.last("/v1/chat/completions") == nil {
		t.Fatal("chat completion did not reach /v1/chat/completions")
	}
}

func TestMerlinDeclarativeAdapter(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{
		"/version":             jsonRoute(`{"version":"0.35.0+merlin3.0.3.0.89ebf9e7a9","rust_frontend_version":"0.35.0"}`),
		"/v1/models":           jsonRoute(`{"object":"list","data":[{"id":"Qwen4-35B-A3B-Strata","object":"model","owned_by":"vllm","max_model_len":1048576,"root":"/models/Qwen4-35B-A3B-Strata"}]}`),
		"/v1/chat/completions": fx(t, "llamacpp/chat_stream.sse", "text/event-stream"),
	})
	// The wheel's +merlin version must outrank the generic vLLM adapter's /version + owned_by score.
	a, scores := DetectBest(context.Background(), f.URL, nil)
	if a == nil || a.Name() != "merlin" || scores["merlin"] != 99 {
		t.Fatalf("detected %v scores %v, want merlin", a, scores)
	}
	ei, mi, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ei.Name != "merlin" || ei.Version != "0.35.0+merlin3.0.3.0.89ebf9e7a9" || ei.Commit != "89ebf9e7a9" ||
		ei.Backend != "cuda" || ei.NCtx != 1048576 || ei.DetectedBy != "GET /version (+merlin)" {
		t.Fatalf("engine = %+v", ei)
	}
	if len(mi.Evidence.ServedIDs) != 1 || mi.Evidence.ServedIDs[0] != "Qwen4-35B-A3B-Strata" ||
		mi.Evidence.FileName != "Qwen4-35B-A3B-Strata" {
		t.Fatalf("model evidence = %+v", mi.Evidence)
	}
	caps := a.Capabilities()
	if !caps.RawCompletions || !caps.Tokenize || !caps.Tools || !caps.JSONSchema || !caps.CacheSalt || !caps.IgnoreEOS || !caps.MinTokens {
		t.Fatalf("caps = %+v", caps)
	}
	if _, err := a.Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}, MaxTokens: 2, DisableThinking: true}); err != nil {
		t.Fatal(err)
	}
	body := f.last("/v1/chat/completions")
	if body == nil || body["model"] != "Qwen4-35B-A3B-Strata" {
		t.Fatalf("chat body = %v", body)
	}
}

func TestMLXLMDeclarativeAdapter(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{
		"/v1/models":           jsonRoute(`{"data":[{"id":"qwen3-8b-mlx","owned_by":"mlx-lm","max_model_len":8192}]}`),
		"/v1/chat/completions": fx(t, "llamacpp/chat_stream.sse", "text/event-stream"),
	})
	a := mkAd(t, "mlx-lm", f.URL, "")
	if name := a.Name(); name != "mlx-lm" {
		t.Fatalf("name = %q", name)
	}
	if score, err := a.Detect(context.Background()); err != nil || score < 80 {
		t.Fatalf("detect = %d, %v", score, err)
	}
	ei, mi, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ei.NCtx != 8192 || len(mi.Evidence.ServedIDs) == 0 || mi.Evidence.ServedIDs[0] != "qwen3-8b-mlx" {
		t.Fatalf("%+v %+v", ei, mi.Evidence)
	}
	if _, err := a.Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}, MaxTokens: 2}); err != nil {
		t.Fatal(err)
	}
	if f.last("/v1/chat/completions") == nil {
		t.Fatal("chat completion did not reach /v1/chat/completions")
	}
}
