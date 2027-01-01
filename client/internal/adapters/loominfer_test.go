package adapters

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"testing"
)

const loomModels = `{"data":[{"id":"example","owned_by":"loom","max_model_len":1048576,"num_layers":40}]}`

func TestLoomInferDetection(t *testing.T) {
	for _, tc := range []struct{ root, want string }{
		{`{"name":"LoomInfer","endpoints":["/health","/system","/v1/models"]}`, "loominfer"},
		{`{"name":"LoomInfer-proxy","endpoints":["/system"]}`, "generic"},
		{`{"name":"LoomInfer","endpoints":["/v1/models"]}`, "generic"},
	} {
		f := fake(t, map[string]http.HandlerFunc{
			"/":          jsonRoute(tc.root),
			"/v1/models": jsonRoute(loomModels),
		})
		a, scores := DetectBest(context.Background(), f.URL, nil)
		if a == nil || a.Name() != tc.want {
			t.Errorf("root %s: scores %v, want %s", tc.root, scores, tc.want)
		}
	}
}

func TestLoomInferProbe(t *testing.T) {
	const health = `{"max_active_seqs":4,"max_draft_k":7}`
	yes, no := true, false
	for _, tc := range []struct {
		name, system, health, backend string
		slots                         int
		drafting                      *bool
	}{
		{"auto", `{"framework":{"backend":"CUDA","effective_draft_k":7,"max_active_seqs":32,"model_dir":"private-marker","serving":{"max_connections":256}},"hardware":{"hostname":"private-marker"}}`, "", "cuda", 32, &yes},
		{"disabled", `{"framework":{"backend":"Metal (Apple UMA)","effective_draft_k":0,"max_draft_k":7,"drafter":"DFly2/DFlash2"}}`, health, "metal", 4, &no},
		{"only capability", `{"framework":{"max_draft_k":7,"drafter":"DFly2/DFlash2"}}`, health, "", 4, nil},
		{"health only", "", health, "", 4, nil},
		{"model list only", "", "", "", 0, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			routes := map[string]http.HandlerFunc{
				"/v1/models": jsonRoute(loomModels),
			}
			if tc.health != "" {
				routes["/health"] = jsonRoute(tc.health)
			}
			if tc.system != "" {
				routes["/system"] = jsonRoute(tc.system)
			}
			f := fake(t, routes)
			a := mkAd(t, "loominfer", f.URL, "")
			ctx := context.Background()
			e, m, err := a.Probe(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if e.Name != "loominfer" || e.Backend != tc.backend || e.Slots != tc.slots || e.NCtx != 1048576 || len(m.Evidence.ServedIDs) != 1 || m.Evidence.ServedIDs[0] != "example" {
				t.Fatalf("engine %+v, model %+v", e, m)
			}
			c := a.Capabilities()
			if c.MaxSlots != tc.slots || !c.RawCompletions || !c.Logprobs || c.NativeTimings {
				t.Errorf("caps %+v", c)
			}
			var reported *bool
			if e.Drafting != nil {
				reported = e.Drafting.Reported
			}
			if e.SpecDecoding != (tc.drafting != nil && *tc.drafting) || show(reported) != show(tc.drafting) {
				t.Errorf("spec %v, drafting %+v, want %s", e.SpecDecoding, e.Drafting, show(tc.drafting))
			}
			if got := a.(DraftingReporter).ReportsDrafting(ctx); show(got) != show(tc.drafting) {
				t.Errorf("drafting after probe = %s, want %s", show(got), show(tc.drafting))
			}
			doc, err := json.Marshal([]any{e, m})
			if err != nil || bytes.Contains(doc, []byte("private-marker")) || a.(LocalModelPathProvider).LocalModelPath() != "" {
				t.Fatalf("unexpected local model path or system data in probe, marshal error %v", err)
			}
		})
	}
}
