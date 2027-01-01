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
	if len(c.GPUs) < 140 || len(c.CPUs) < 90 || len(c.Engines) != 23 || len(c.Models) < 28 {
		t.Fatalf("catalog too small: gpus=%d cpus=%d engines=%d models=%d", len(c.GPUs), len(c.CPUs), len(c.Engines), len(c.Models))
	}
}

// The site gives a stable palette slot only to this explicit set. The slots live in the YAML (not in the
// alphabetical load order), so adding an engine cannot shift or silently take another engine's colour.
func TestEngineColorIndexes(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]int{
		"llamacpp": 0, "vllm": 1, "sglang": 2, "koboldcpp": 3,
		"ollama": 4, "lmstudio": 5, "mlx-lm": 6, "llamafile": 7,
	}
	got := map[string]int{}
	for _, e := range c.Engines {
		if e.ColorIndex == nil {
			if _, ok := want[e.ID]; ok {
				t.Errorf("engine %s: missing color_index", e.ID)
			}
			continue
		}
		if _, ok := want[e.ID]; !ok {
			t.Errorf("engine %s: unexpected color_index %d (only the core set may have one)", e.ID, *e.ColorIndex)
			continue
		}
		got[e.ID] = *e.ColorIndex
	}
	for id, idx := range want {
		if gotIdx, ok := got[id]; !ok || gotIdx != idx {
			t.Errorf("engine %s: color_index = %d (present=%v), want %d", id, gotIdx, ok, idx)
		}
	}
	seen := map[int]string{}
	for id, idx := range got {
		if other, ok := seen[idx]; ok {
			t.Errorf("engines %s and %s share color_index %d", other, id, idx)
		}
		seen[idx] = id
	}
	// Slot 0 must belong to llama.cpp only: an unset index must never fall through to the first slot.
	if seen[0] != "llamacpp" {
		t.Errorf("color_index 0 belongs to %q, want llamacpp", seen[0])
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
	// The electrical width, not the size of the connector.
	for slug, lanes := range map[string]int{"geforce-rtx-3050-8gb": 8, "geforce-rtx-3070": 16, "radeon-rx-6500-xt": 4, "tesla-v100-32gb-sxm2": 0} {
		if got := bySlug[slug].PCIeLanesMax; got != lanes {
			t.Errorf("%s has %d lanes, want %d", slug, got, lanes)
		}
	}
	if _, ok := bySlug["radeon-rx-9070-xt"]; !ok {
		t.Error("missing RX 9070 XT")
	}
	for _, id := range []string{"llamacpp", "ik-llamacpp", "pxa", "llamafile", "ollama", "lmstudio", "vllm", "sglang", "tgi", "koboldcpp", "tabbyapi", "mlx-lm", "merlin"} {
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

// A run from an engine that does not report a format lands with format "unknown". The quant class
// must still resolve when exactly one catalog entry carries that name, but never for a known-format
// lookup that has no exact entry.
func TestLookupQuantUnknownFormat(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	e, ok := c.Quants.LookupQuant("unknown", "compact")
	if !ok || e.Format != "strata" || e.Class != "le2bit" || e.BPW != 2.6 {
		t.Fatalf("unknown/compact = %+v, ok=%v", e, ok)
	}
	if _, ok := c.Quants.LookupQuant("gguf", "compact"); ok {
		t.Fatal("a known format must not fall back to another format's quant")
	}
}

func TestValidateCatchesErrors(t *testing.T) {
	c, _ := Load()
	c.GPUs = append(c.GPUs, c.GPUs[0])
	c.Engines[0].FlagMap["-zzz"] = "no_type"
	c.Engines[0].CoreEngine = "nope"
	c.GPUs[1].PCIeLanesMax = 12
	neg := int64(-1)
	c.Models[0].HFDownloads = &neg
	err := c.Validate()
	if err == nil {
		t.Fatal("want error")
	}
	for _, s := range []string{"duplicate slug", "pcie_lanes_max 12", "no value_types", "unknown core_engine", "hf_downloads"} {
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
	for _, id := range []string{"strata", "llamacpp", "lmstudio", "sglang", "koboldcpp", "tabbyapi", "rustingstrata", "polystrata", "ninfer", "basalt", "loominfer"} {
		e, ok := c.Engine(id)
		if !ok || e.API == nil || len(e.API.Detect.Rules) == 0 {
			t.Errorf("engine %s lacks an api profile", id)
		}
	}
	if e, _ := c.Engine("strata"); e.API.Timings.Format != "llama_cpp_timings" || e.API.Endpoints.RawCompletions {
		t.Errorf("strata api: %+v", e.API)
	}
	// validateAPI must reject bad profiles.
	bad := &API{Timings: APITimings{Format: "bogus"}, Detect: APIDetect{Rules: []APIDetectRule{{Get: "x", Score: 5, When: []APICond{{Regex: "("}}}}}}
	if len(validateAPI(bad)) < 3 {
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
