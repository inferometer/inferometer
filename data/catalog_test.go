package data

import (
	"strings"
	"testing"
)

func TestLoad(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if len(c.GPUs) < 140 || len(c.CPUs) < 90 || len(c.Engines) != 16 || len(c.Models) < 28 {
		t.Fatalf("catalog too small: gpus=%d cpus=%d engines=%d models=%d", len(c.GPUs), len(c.CPUs), len(c.Engines), len(c.Models))
	}
}

func TestRequiredEntries(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	bySlug := map[string]GPU{}
	for _, g := range c.GPUs {
		bySlug[g.Slug] = g
	}
	g, ok := bySlug["geforce-rtx-2070-super"]
	if !ok || len(g.PCIIDs) != 1 || g.PCIIDs[0] != "10de:1e84" || g.VRAMGB == nil || *g.VRAMGB != 8 {
		t.Errorf("2070 SUPER wrong: %+v", g)
	}
	if _, ok := bySlug["radeon-rx-9070-xt"]; !ok {
		t.Error("missing RX 9070 XT")
	}
	for _, id := range []string{"llamacpp", "ik-llamacpp", "llamafile", "ollama", "lmstudio", "vllm", "sglang", "tgi", "koboldcpp", "tabbyapi", "mlx-lm"} {
		if _, ok := c.Engine(id); !ok {
			t.Errorf("missing engine %s", id)
		}
	}
	ol, _ := c.Engine("ollama")
	if ol.CoreEngine != "llamacpp" {
		t.Errorf("ollama core engine = %q", ol.CoreEngine)
	}
	for _, m := range []string{"qwen3.6-35b-a3b", "qwen3.8-27b", "inkling-2-small", "inkling-2-mini", "gpt-oss-20b", "gemma-4-26b-a4b", "gemma-4-12b", "ternary-bonsai-2.5-27b", "ternary-bonsai-2-9b"} {
		found := false
		for _, bm := range c.Models {
			found = found || bm.Slug == m
		}
		if !found {
			t.Errorf("missing model %s", m)
		}
	}
}

// Inkling-2-Mini is a sparse MoE: HF reports 26,388,646,440 total parameters and the model card 26.4B
// total with 5.4B effective active per token (3.4B per pass, the middle 12 layers run three times).
// Without params_total the derived metrics of its GGUF runs stay null, so the catalog must carry them.
func TestInkling2MiniParams(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range c.Models {
		if m.Slug != "inkling-2-mini" {
			continue
		}
		if m.ParamsTotal == nil || *m.ParamsTotal != 26.4 {
			t.Errorf("params_total = %v, want 26.4", m.ParamsTotal)
		}
		if m.ParamsActive == nil || *m.ParamsActive != 5.4 {
			t.Errorf("params_active = %v, want 5.4", m.ParamsActive)
		}
		if !m.IsMoE {
			t.Error("is_moe = false, want true")
		}
		return
	}
	t.Fatal("missing model inkling-2-mini")
}

func TestQuants(t *testing.T) {
	c, _ := Load()
	e, ok := c.Quants.LookupQuant("gguf", "q4_k_m")
	if !ok || e.Class != "4bit" {
		t.Errorf("Q4_K_M: %+v", e)
	}
	if e, _ := c.Quants.LookupQuant("gguf", "TQ1_0"); e.Class != "le2bit" {
		t.Errorf("TQ1_0: %+v", e)
	}
	for bpw, want := range map[float64]string{2.0: "le2bit", 3.0: "3bit", 4.0: "4bit", 5.0: "5bit", 6.0: "6bit", 8.0: "q8"} {
		if got := c.Quants.ClassifyBPW(bpw); got != want {
			t.Errorf("bpw %v: got %q want %q", bpw, got, want)
		}
	}
}

func TestValidateCatchesErrors(t *testing.T) {
	c, _ := Load()
	c.GPUs = append(c.GPUs, c.GPUs[0])
	c.Engines[0].FlagMap["-zzz"] = "no_type"
	c.Engines[0].CoreEngine = "nope"
	neg := int64(-1)
	c.Models[0].HFDownloads = &neg
	err := c.Validate()
	if err == nil {
		t.Fatal("want error")
	}
	for _, s := range []string{"duplicate slug", "no value_types", "unknown core_engine", "hf_downloads"} {
		if !strings.Contains(err.Error(), s) {
			t.Errorf("error lacks %q: %v", s, err)
		}
	}
}

func TestAPIProfiles(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"strata", "llamacpp", "lmstudio", "sglang", "koboldcpp", "tabbyapi", "rustingstrata", "polystrata", "ninfer", "basalt"} {
		e, ok := c.Engine(id)
		if !ok || e.API == nil || len(e.API.Detect.Rules) == 0 {
			t.Errorf("engine %s lacks an api profile", id)
		}
	}
	if e, _ := c.Engine("strata"); e.API.Timings.Format != "llama_cpp_timings" || e.API.Endpoints.RawCompletions {
		t.Errorf("strata api: %+v", e.API)
	}
	// RustingStrata serves chat-shaped bodies on POST /v1/completions, not /v1/chat/completions.
	if e, ok := c.Engine("rustingstrata"); !ok || e.API == nil || e.API.Endpoints.ChatPrefix != "/v1" ||
		e.API.Endpoints.ChatPath != "/completions" || e.API.Endpoints.RawCompletions {
		t.Errorf("rustingstrata endpoints: %+v", e.API)
	}
	// Engines without chat_path keep the built-in /chat/completions default (empty here).
	if e, _ := c.Engine("llamacpp"); e.API.Endpoints.ChatPath != "" {
		t.Errorf("llamacpp chat_path = %q, want default", e.API.Endpoints.ChatPath)
	}
	// validateAPI must reject bad profiles.
	bad := &API{
		Timings:   APITimings{Format: "bogus"},
		Detect:    APIDetect{Rules: []APIDetectRule{{Get: "x", Score: 5, When: []APICond{{Regex: "("}}}}},
		Endpoints: APIEndpoints{ChatPath: "completions"},
	}
	if len(validateAPI(bad)) < 4 {
		t.Errorf("bad profile accepted: %v", validateAPI(bad))
	}
}

// The weekly Hub sync annotates the catalog; /models orders by this value, so it must
// survive loading and point at the canonical repo rather than a quantizer mirror.
func TestModelsCarryHFDownloads(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	bySlug := map[string]BaseModel{}
	for _, m := range c.Models {
		bySlug[m.Slug] = m
	}
	for _, slug := range []string{"qwen3.8-27b", "ornith-1.5-9b", "inkling-2-mini", "gemma-4-26b-a4b"} {
		m, ok := bySlug[slug]
		if !ok {
			t.Fatalf("missing model %s", slug)
		}
		if m.HFDownloads == nil || *m.HFDownloads <= 0 {
			t.Errorf("%s: hf_downloads = %v, want a positive value", slug, m.HFDownloads)
		}
	}
	if m := bySlug["qwen3.8-27b"]; m.HFRepo != "Qwen/Qwen3.8-27B" {
		t.Errorf("qwen3.8-27b hf_repo = %q, want the canonical repo", m.HFRepo)
	}
}
