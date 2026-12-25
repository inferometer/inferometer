package adapters

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

// What each engine's own API says about drafting, as its source writes it (see "drafting" and "spec_decoding" in data/engines).
func TestReportsDrafting(t *testing.T) {
	yes, no := true, false
	for _, c := range []struct {
		name, engine, path, body string
		want                     *bool
	}{
		{"llama.cpp with a drafter", "llama.cpp", "/slots", `[{"id":0,"n_ctx":4096,"speculative":true}]`, &yes},
		{"llama.cpp without", "llama.cpp", "/slots", `[{"id":0,"n_ctx":4096,"speculative":false}]`, &no},
		{"llama.cpp with --no-slots", "llama.cpp", "/none", ``, nil},
		{"SGLang without", "sglang", "/get_server_info", `{"version":"0.5","speculative_algorithm":null}`, &no},
		{"SGLang with", "sglang", "/get_server_info", `{"version":"0.5","speculative_algorithm":"EAGLE3"}`, &yes},
		{"SGLang that does not know the field", "sglang", "/get_server_info", `{"version":"0.5"}`, nil},
		{"Strata with MTP", "strata", "/metrics", `{"engine":{"drafting":"mtp"},"totals":{"drafts_offered":0}}`, &yes},
		{"Strata without a drafter", "strata", "/metrics", `{"engine":{"drafting":"off"},"totals":{"drafts_offered":0}}`, nil}, // repeats of earlier text are not in this field
		{"Strata that drafted from repeated text", "strata", "/metrics", `{"engine":{"drafting":"off"},"totals":{"drafts_offered":12}}`, &yes},
		{"PolyStrata with DFlash2", "polystrata", "/metrics", `{"engine":{"drafting":"dflash2"}}`, &yes},
		{"NInfer without", "ninfer", "/metrics", "ninfer_model_info{model_name=\"m\",speculative_backend=\"none\"} 1\n", &no},
		{"NInfer with", "ninfer", "/metrics", "ninfer_model_info{model_name=\"m\",speculative_backend=\"mtp\"} 1\n", &yes},
		{"Basalt that drafted", "basalt", "/metrics", "basalt_draft_tokens_total{model=\"m\"} 40\n", &yes},
		{"Basalt that did not yet", "basalt", "/metrics", "basalt_draft_tokens_total{model=\"m\"} 0\n", nil},
		{"Merlin that drafted", "merlin", "/metrics", "vllm:spec_decode_num_drafts_total{engine=\"0\"} 7\n", &yes},
		{"vLLM that drafted", "vllm", "/metrics", "vllm:spec_decode_num_drafts_total{engine=\"0\"} 7\n", &yes},
		{"vLLM without", "vllm", "/metrics", "vllm:num_requests_running{engine=\"0\"} 0\n", nil},
		{"TabbyAPI with a draft model", "tabbyapi", "/v1/model", `{"id":"m","parameters":{"draft":{"id":"d"}}}`, &yes},
		{"TabbyAPI without", "tabbyapi", "/v1/model", `{"id":"m","parameters":{"draft":null}}`, nil}, // MTP and n-grams do not show here
	} {
		t.Run(c.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != c.path {
					http.NotFound(w, r)
					return
				}
				_, _ = w.Write([]byte(c.body))
			}))
			defer srv.Close()
			f, ok := Get(c.engine)
			if !ok {
				t.Fatal("no adapter")
			}
			got := f(srv.URL, "", srv.Client()).(DraftingReporter).ReportsDrafting(context.Background())
			if (got == nil) != (c.want == nil) || got != nil && *got != *c.want {
				t.Errorf("got %v, want %v", show(got), show(c.want))
			}
		})
	}
}

func show(b *bool) string {
	s, _ := json.Marshal(b)
	return string(s)
}

func TestOllamaDrafts(t *testing.T) {
	yes, no := true, false
	for _, c := range []struct {
		modelfile, parameters string
		want                  *bool
	}{
		{"FROM /blobs/sha256-a\nTEMPLATE x", "temperature 1", &no},
		{"FROM /blobs/sha256-a\nDRAFT /blobs/sha256-b", "", &yes},
		{"FROM /blobs/sha256-a\nDRAFT /blobs/sha256-b", "draft_num_predict              0", &no},
		{"FROM /blobs/sha256-a", "draft_num_predict 3", nil}, // only if the model has built-in draft layers
	} {
		if got := ollamaDrafts(c.modelfile, c.parameters); show(got) != show(c.want) {
			t.Errorf("%q %q: got %s, want %s", c.modelfile, c.parameters, show(got), show(c.want))
		}
	}
}

func TestDraftCounts(t *testing.T) {
	if d := llamaDraft(json.RawMessage(`{"draft_n":0,"draft_n_accepted":0}`)); d == nil || d.Offered != 0 {
		t.Errorf("Strata sends zeros without drafting: %+v", d)
	}
	if d := llamaDraft(json.RawMessage(`{"predicted_n":5}`)); d != nil {
		t.Errorf("no counts: %+v", d)
	}
	if d := (koboldPerf{DraftSuccess: 6, DraftFailed: 4}).draft(); d == nil || d.Offered != 10 || d.Accepted != 6 {
		t.Errorf("koboldcpp: %+v", d)
	}
	if d := (koboldPerf{}).draft(); d != nil {
		t.Errorf("koboldcpp without drafting: %+v", d)
	}
}
