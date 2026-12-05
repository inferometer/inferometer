package quantdetail

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/inferometer/inferometer/schema"
)

// Shape captured from a real Strata q4_lite /metrics (2026-12-06).
const strataMetrics = `{"engine":{"model":"Qwen4-35B-A3B-Compact.strata","max_context":32768,"arch":"qwen4exp_q4_lite","backend":"cuda","layers":40,"vocab":248320,"tier":"B","vram_ranks":104,"host_ranks":151,"spec":"mtp","vram_experts":4183,"host_experts":6057,"embed_host":1},"totals":{"drafts_offered":0}}`

func TestFromMetricsStrata(t *testing.T) {
	qv := fromMetricsJSON([]byte(strataMetrics))
	if qv == nil {
		t.Fatal("no detail")
	}
	if qv.Format != "strata" || qv.Geometry != "qwen4exp_q4_lite" || qv.Tier != "B" || qv.Spec != "mtp" {
		t.Fatalf("unexpected %+v", qv)
	}
	if qv.Layers != 40 || qv.Vocab != 248320 || !qv.EmbedOnHost {
		t.Fatalf("layers/vocab/embed: %+v", qv)
	}
	if qv.Experts == nil || qv.Experts.Count != 10240 || qv.Experts.VRAM != 4183 || qv.Experts.Host != 6057 {
		t.Fatalf("experts: %+v", qv.Experts)
	}
	if qv.Source != "metrics" {
		t.Fatalf("source = %q", qv.Source)
	}
}

func TestFromMetricsRejectsWithoutPack(t *testing.T) {
	cases := map[string]string{
		"no engine":     `{"totals":{"drafts_offered":0}}`,
		"no pack facts": `{"engine":{"model":"x","max_context":4096}}`,
		"prometheus":    `# HELP llamacpp:prompt_tokens_total Prompt tokens`,
		"not an object": `[]`,
	}
	for name, body := range cases {
		if qv := fromMetricsJSON([]byte(body)); qv != nil {
			t.Errorf("%s: got %+v, want nil", name, qv)
		}
	}
}

func TestFromMetricsEndpointFailsSoft(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/metrics" {
			w.Write([]byte(strataMetrics))
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()
	if qv := FromMetrics(context.Background(), srv.Client(), srv.URL); qv == nil || qv.Format != "strata" {
		t.Fatalf("got %+v", qv)
	}
	missing := httptest.NewServer(http.HandlerFunc(http.NotFound))
	defer missing.Close()
	if qv := FromMetrics(context.Background(), missing.Client(), missing.URL); qv != nil {
		t.Fatalf("404 must yield nil, got %+v", qv)
	}
	if qv := FromMetrics(context.Background(), nil, " "); qv != nil {
		t.Fatalf("empty endpoint must yield nil, got %+v", qv)
	}
}

func TestParseCompact(t *testing.T) {
	qv, err := Parse("format=exl3,tier=3.05bpw,geometry=qwen4exp,effective_bpw=3.05,experts=10240,ple_bpw=2.5,mtp_bytes=1_000_000,kv=q8,spec=mtp,layers=40,vocab=248320,embed_on_host=true")
	if err != nil {
		t.Fatal(err)
	}
	if qv.Format != "exl3" || qv.Tier != "3.05bpw" || qv.Geometry != "qwen4exp" || qv.KV != "q8" || qv.Spec != "mtp" {
		t.Fatalf("scalars: %+v", qv)
	}
	if qv.EffectiveBPW == nil || *qv.EffectiveBPW != 3.05 || qv.Layers != 40 || qv.Vocab != 248320 || !qv.EmbedOnHost {
		t.Fatalf("numbers: %+v", qv)
	}
	if qv.Experts == nil || qv.Experts.Count != 10240 || qv.PLE == nil || qv.PLE.BPW == nil || *qv.PLE.BPW != 2.5 {
		t.Fatalf("parts: %+v", qv)
	}
	if qv.MTP == nil || qv.MTP.Bytes != 1_000_000 {
		t.Fatalf("mtp: %+v", qv.MTP)
	}
}

func TestParseJSON(t *testing.T) {
	qv, err := Parse(`{"format":"exl3","tier":"4.5bpw","trunk_bpw":4.5}`)
	if err == nil {
		// trunk_bpw is the compact form's name; the JSON form takes nested objects.
		t.Fatalf("expected unknown-field error, got %+v", qv)
	}
	qv, err = Parse(`{"format":"exl3","tier":"4.5bpw","trunk":{"bpw":4.5},"effective_bpw":4.5}`)
	if err != nil {
		t.Fatal(err)
	}
	if qv.Trunk == nil || qv.Trunk.BPW == nil || *qv.Trunk.BPW != 4.5 || *qv.EffectiveBPW != 4.5 {
		t.Fatalf("got %+v", qv)
	}
}

func TestParseRejectsBadInput(t *testing.T) {
	for _, s := range []string{"tier", "layers=forty", "nonsense=1", "trunk_width=2", "embed_on_host=maybe"} {
		if qv, err := Parse(s); err == nil {
			t.Errorf("%q: expected error, got %+v", s, qv)
		}
	}
	if qv, err := Parse("  "); err != nil || qv != nil {
		t.Fatalf("blank: %+v %v", qv, err)
	}
}

func TestMergeExplicitWins(t *testing.T) {
	base := &schema.QuantDetail{Format: "strata", Tier: "B", Geometry: "qwen4exp_q4_lite", Spec: "mtp", Layers: 40}
	if got := Merge(base, nil); got == nil || got.Tier != "B" {
		t.Fatalf("base lost: %+v", got)
	}
	over := &schema.QuantDetail{Tier: "Compact"}
	got := Merge(base, over)
	if got.Tier != "Compact" || got.Geometry != "qwen4exp_q4_lite" || got.Spec != "mtp" {
		t.Fatalf("merge: %+v", got)
	}
	if base.Tier != "B" {
		t.Fatal("Merge mutated its input")
	}
	if Merge(nil, nil) != nil {
		t.Fatal("nil,nil must be nil")
	}
}
