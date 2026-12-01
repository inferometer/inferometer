package benchinfo

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

const sampleDoc = `{
  "schema": "inferometer.benchinfo",
  "version": "1.0.0",
  "generated_at": "2026-12-01T00:00:00Z",
  "engine": {
    "name": "strata", "version": "0.1.70", "commit": "abc123", "tag": "v0.1.70",
    "source_url": "https://example.com/strata", "build": "linux-x86_64-hip",
    "backend": "rocm", "backend_version": "7.2.4",
    "wrapper_chain": [{"name": "polystrata", "version": "0.1.70"}, {"name": "strata", "version": "0.1.70"}],
    "spec_decoding": true, "spec_method": "mtp", "spec_draft_tokens": 2
  },
  "model": {
    "served_ids": ["Qwen3-8B"],
    "base_model": "qwen3-8b",
    "name": "Qwen3-8B",
    "format": "gguf",
    "quant": "Q4_K_M",
    "quant_class": "~4bit",
    "quantizer": "unsloth",
    "dtype": "bf16",
    "architecture": "qwen3",
    "params_total": 8190735360,
    "params_active": 8190735360,
    "experts_total": 0,
    "experts_active": 0,
    "context_length": 32768,
    "vocab_size": 151936,
    "tokenizer": "qwen2",
    "weight_bytes": 4980000000,
    "file_sha256": "abc",
    "hf_repo": "unsloth/Qwen3-8B-GGUF",
    "hf_revision": "main"
  },
  "runtime": {
    "context_size": 16384, "slots": 2, "parallel": 2,
    "batch_size": 8192, "ubatch_size": 512, "gpu_layers": 99,
    "offload": "full", "kv_cache_type": "q8_0", "kv_cache_dtype": "int8",
    "flash_attention": true, "expert_cache_mb": 4096, "resident_mb": 1024,
    "devices": [{"vendor": "amd", "name": "Radeon RX 9070 XT", "vram_mb": 16304}],
    "driver_version": "6.14", "runtime_version": "7.2.4"
  },
  "capabilities": {
    "openai": true, "chat": true, "streaming": true, "tokenize": true,
    "logprobs": {"prompt": true, "completion": true, "top_k": 5},
    "native_timings": true, "json_schema": true, "tools": false,
    "max_concurrency": 2
  },
  "cache": {
    "prompt_cache": true, "conversation_cache": true, "prefix_cache": "server",
    "cache_control": "launch", "cache_buster": "nonce",
    "disable_flags": ["--prompt-cache", "0"],
    "notes": "conversation cache must be disabled"
  },
  "api": {"health": "/health", "benchinfo": "/benchinfo"},
  "limits": {"max_context": 32768, "max_concurrency": 2, "max_request_bytes": 1048576},
  "provenance": {"builder": "community", "binary_sha256": "def", "compiler": "clang 20",
    "cuda_version": "", "rocm_version": "7.2.4", "build_flags": ["-DGGML_HIP=ON"]}
}`

// jsonServer serves the given exact paths as application/json; unknown paths 404.
func jsonServer(t *testing.T, routes map[string]string) *httptest.Server {
	t.Helper()
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, ok := routes[r.URL.Path]
		if !ok {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(s.Close)
	return s
}

func TestFetchWellKnownPointer(t *testing.T) {
	s := jsonServer(t, map[string]string{
		"/.well-known/benchinfo": `{"schema":"inferometer.benchinfo.discovery","version":"1.0","url":"/meta/benchinfo.json"}`,
		"/meta/benchinfo.json":   sampleDoc,
	})
	d, warn := Fetch(context.Background(), s.Client(), s.URL)
	if d == nil {
		t.Fatalf("no document (warnings %v)", warn)
	}
	if d.Version != "1.0.0" || d.Engine.Name != "strata" || d.Model.BaseModel != "qwen3-8b" {
		t.Fatalf("doc = %+v", d)
	}
}

func TestFetchDirectBenchinfo(t *testing.T) {
	s := jsonServer(t, map[string]string{"/benchinfo": sampleDoc})
	d, warn := Fetch(context.Background(), s.Client(), s.URL+"/")
	if d == nil || d.Engine.Version != "0.1.70" {
		t.Fatalf("doc = %+v, warnings = %v", d, warn)
	}
}

func TestFetchWellKnownServesFullDocument(t *testing.T) {
	s := jsonServer(t, map[string]string{"/.well-known/benchinfo": sampleDoc})
	d, warn := Fetch(context.Background(), s.Client(), s.URL)
	if d == nil || d.Engine.Name != "strata" {
		t.Fatalf("doc = %+v, warnings = %v", d, warn)
	}
}

func TestFetchRejectsUnsupportedVersion(t *testing.T) {
	s := jsonServer(t, map[string]string{
		"/benchinfo": strings.Replace(sampleDoc, `"version": "1.0.0"`, `"version": "2.0.0"`, 1),
	})
	d, warn := Fetch(context.Background(), s.Client(), s.URL)
	if d != nil {
		t.Fatalf("unsupported major accepted: %+v", d)
	}
	if len(warn) == 0 || !strings.Contains(strings.Join(warn, " "), "unsupported major version 2") {
		t.Fatalf("warnings = %v", warn)
	}
}

func TestFetchInvalidJSON(t *testing.T) {
	s := jsonServer(t, map[string]string{"/benchinfo": `{"schema":`})
	d, warn := Fetch(context.Background(), s.Client(), s.URL)
	if d != nil {
		t.Fatalf("invalid JSON accepted: %+v", d)
	}
	if len(warn) == 0 || !strings.Contains(strings.Join(warn, " "), "invalid JSON") {
		t.Fatalf("warnings = %v", warn)
	}
}

func TestFetchMissingFields(t *testing.T) {
	t.Run("missing schema is rejected", func(t *testing.T) {
		s := jsonServer(t, map[string]string{"/benchinfo": `{"version":"1.0.0"}`})
		if d, warn := Fetch(context.Background(), s.Client(), s.URL); d != nil || len(warn) == 0 {
			t.Fatalf("doc = %+v, warnings = %v", d, warn)
		}
	})
	t.Run("missing version is rejected", func(t *testing.T) {
		s := jsonServer(t, map[string]string{"/benchinfo": `{"schema":"inferometer.benchinfo"}`})
		if d, warn := Fetch(context.Background(), s.Client(), s.URL); d != nil || len(warn) == 0 {
			t.Fatalf("doc = %+v, warnings = %v", d, warn)
		}
	})
	t.Run("optional blocks may be absent", func(t *testing.T) {
		s := jsonServer(t, map[string]string{"/benchinfo": `{"schema":"inferometer.benchinfo","version":"1.4.2"}`})
		d, warn := Fetch(context.Background(), s.Client(), s.URL)
		if d == nil || d.Version != "1.4.2" || d.Engine.Name != "" {
			t.Fatalf("doc = %+v, warnings = %v", d, warn)
		}
	})
}

func TestFetchNoEndpoint(t *testing.T) {
	s := jsonServer(t, map[string]string{})
	d, warn := Fetch(context.Background(), s.Client(), s.URL)
	if d != nil || len(warn) != 0 {
		t.Fatalf("absent endpoint returned doc=%+v warnings=%v", d, warn)
	}
}

func TestFetchRejectsHTML(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		_, _ = io.WriteString(w, "<html>not an engine API</html>")
	}))
	defer s.Close()
	if d, warn := Fetch(context.Background(), s.Client(), s.URL); d != nil || len(warn) != 0 {
		t.Fatalf("HTML accepted: doc=%+v warnings=%v", d, warn)
	}
}

func TestFetchRejectsCrossOriginPointer(t *testing.T) {
	other := jsonServer(t, map[string]string{"/benchinfo": sampleDoc})
	s := jsonServer(t, map[string]string{
		"/.well-known/benchinfo": `{"schema":"inferometer.benchinfo.discovery","version":"1.0","url":"` + other.URL + `/benchinfo"}`,
	})
	d, warn := Fetch(context.Background(), s.Client(), s.URL)
	if d != nil {
		t.Fatalf("cross-origin pointer followed: %+v", d)
	}
	if len(warn) != 0 {
		t.Fatalf("warnings = %v", warn)
	}
}

func TestFetchSizeCap(t *testing.T) {
	big := `{"schema":"inferometer.benchinfo","version":"1.0.0","engine":{"name":"` +
		strings.Repeat("x", MaxDocBytes) + `"}}`
	s := jsonServer(t, map[string]string{"/benchinfo": big})
	if d, _ := Fetch(context.Background(), s.Client(), s.URL); d != nil {
		t.Fatal("oversized document accepted")
	}
}

func sample() *Doc {
	d, warn := parseDoc([]byte(sampleDoc))
	if d == nil {
		panic(warn)
	}
	return d
}

func TestApplyEngineMapsRuntime(t *testing.T) {
	e := schema.EngineInfo{Name: "probe-name", NCtx: 4096, Slots: 1, Backend: "cuda"}
	ApplyEngine(sample(), &e)
	if e.Name != "strata" || e.Version != "0.1.70" || e.Commit != "abc123" ||
		e.SourceURL != "https://example.com/strata" || e.SourceTag != "v0.1.70" || e.SourceRef != "abc123" {
		t.Fatalf("engine = %+v", e)
	}
	if e.Backend != "rocm" || e.BackendSource != schema.BackendSourceProbe {
		t.Fatalf("backend = %q (%q)", e.Backend, e.BackendSource)
	}
	if !e.SpecDecoding || e.NCtx != 16384 || e.Slots != 2 {
		t.Fatalf("runtime = %+v", e)
	}
	if len(e.WrapperChain) != 2 || e.WrapperChain[0].Name != "polystrata" {
		t.Fatalf("wrapper chain = %+v", e.WrapperChain)
	}
}

func TestApplyModelMapsEvidenceAndRaw(t *testing.T) {
	m := schema.ModelInfo{}
	ApplyModel(sample(), &m)
	ev := m.Evidence
	if len(ev.ServedIDs) != 1 || ev.ServedIDs[0] != "Qwen3-8B" || ev.FileSHA256 != "abc" ||
		ev.HFRepo != "unsloth/Qwen3-8B-GGUF" {
		t.Fatalf("evidence = %+v", ev)
	}
	g := ev.GGUF
	if g == nil {
		t.Fatal("GGUF block not built from complete metadata")
	}
	if g.Architecture != "qwen3" || g.WeightBytes != 4980000000 || g.ParamsTotal != 8190735360 ||
		g.ParamsActive != 8190735360 || g.ContextLength != 32768 || g.Name != "Qwen3-8B" {
		t.Fatalf("gguf = %+v", g)
	}
	if g.ExpertsTotal == nil || *g.ExpertsTotal != 0 {
		t.Fatalf("experts_total = %v (dense model must record 0)", g.ExpertsTotal)
	}
	raw, ok := ev.Raw["benchinfo"].(map[string]any)
	if !ok || raw["version"] != "1.0.0" {
		t.Fatalf("raw benchinfo = %+v", ev.Raw)
	}
	mod, ok := raw["model"].(map[string]any)
	if !ok || mod["dtype"] != "bf16" || mod["vocab_size"] != 151936 {
		t.Fatalf("raw model = %+v", raw["model"])
	}
	rt, ok := raw["runtime"].(map[string]any)
	if !ok || rt["kv_cache_type"] != "q8_0" {
		t.Fatalf("raw runtime = %+v", raw["runtime"])
	}
	if _, ok := raw["cache"]; !ok {
		t.Fatalf("raw cache missing: %+v", raw)
	}
}

func TestApplyModelDoesNotInventGGUF(t *testing.T) {
	d := sample()
	d.Model.WeightBytes = 0
	d.Model.ParamsTotal = 0
	d.Model.ParamsActive = 0
	m := schema.ModelInfo{}
	ApplyModel(d, &m)
	if m.Evidence.GGUF != nil {
		t.Fatalf("GGUF block invented without required values: %+v", m.Evidence.GGUF)
	}
}

func TestApplyIdentityDefaultsAndExplicitWins(t *testing.T) {
	d := sample()
	id := schema.ModelIdentity{}
	ApplyIdentity(d, &id)
	if id.BaseModel != "qwen3-8b" || id.Quant != "Q4_K_M" || id.Format != "gguf" || id.Quantizer != "unsloth" {
		t.Fatalf("identity = %+v", id)
	}
	explicit := schema.ModelIdentity{BaseModel: "mine", Quant: "FP8", Format: "safetensors", Quantizer: "me"}
	ApplyIdentity(d, &explicit)
	if explicit.BaseModel != "mine" || explicit.Quant != "FP8" || explicit.Format != "safetensors" || explicit.Quantizer != "me" {
		t.Fatalf("explicit identity overridden: %+v", explicit)
	}
}

func TestApplyIdentityUsesDtypeWithoutQuant(t *testing.T) {
	d := sample()
	d.Model.Quant = ""
	id := schema.ModelIdentity{}
	ApplyIdentity(d, &id)
	if id.Quant != "bf16" {
		t.Fatalf("quant = %q, want dtype fallback", id.Quant)
	}
}

func TestApplyCapabilitiesAndCacheFlags(t *testing.T) {
	c := adapters.Caps{}
	ApplyCapabilities(sample(), &c)
	if !c.Tokenize || !c.NativeTimings || !c.JSONSchema || c.Tools {
		t.Fatalf("caps = %+v", c)
	}
	if c.MaxSlots != 2 {
		t.Fatalf("max slots = %d", c.MaxSlots)
	}
	if c.CacheControl != "launch" || c.CacheBuster != "nonce" ||
		strings.Join(c.CacheDisableArgs, " ") != "--prompt-cache 0" {
		t.Fatalf("cache caps = %+v", c)
	}
}

func TestMergeRuntimeKeepsLaunchFlags(t *testing.T) {
	e := schema.EngineInfo{Flags: map[string]any{"ctx_size": 4096, "gpu_layers": 10}}
	MergeRuntime(sample(), &e)
	if e.Flags["ctx_size"] != 4096 || e.Flags["gpu_layers"] != 10 {
		t.Fatalf("launch flags overwritten: %+v", e.Flags)
	}
	if e.Flags["batch"] != 8192 || e.Flags["ubatch"] != 512 || e.Flags["parallel"] != 2 {
		t.Fatalf("runtime flags not merged: %+v", e.Flags)
	}
	if e.Flags["flash_attn"] != true || e.Flags["kv_cache_type_k"] != "q8_0" {
		t.Fatalf("runtime extras = %+v", e.Flags)
	}
	if e.FlagsExtra["offload"] != "full" || e.FlagsExtra["expert_cache_mb"] != int64(4096) {
		t.Fatalf("flags extra = %+v", e.FlagsExtra)
	}
}

// fakeAdapter implements the optional interfaces so the wrapper can be checked for forwarding.
type fakeAdapter struct {
	path      string
	loadCalls int
}

func (*fakeAdapter) Name() string                        { return "fake" }
func (*fakeAdapter) Detect(context.Context) (int, error) { return 0, nil }
func (*fakeAdapter) Probe(context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	return schema.EngineInfo{Name: "probe"}, schema.ModelInfo{}, nil
}
func (*fakeAdapter) Tokenize(context.Context, string) (int, bool, error) { return 0, false, nil }
func (*fakeAdapter) Complete(context.Context, adapters.GenRequest) (adapters.GenResult, error) {
	return adapters.GenResult{}, nil
}
func (*fakeAdapter) Capabilities() adapters.Caps                        { return adapters.Caps{Tokenize: true} }
func (*fakeAdapter) ParseFlags(string) (map[string]any, map[string]any) { return nil, nil }
func (f *fakeAdapter) LocalModelPath() string                           { return f.path }
func (f *fakeAdapter) Load(context.Context) (adapters.Load, error) {
	f.loadCalls++
	return adapters.Load{}, nil
}
func (*fakeAdapter) HasLoad() bool { return true }

func TestWrapOverlaysProbeCapsAndForwardsOptionalInterfaces(t *testing.T) {
	inner := &fakeAdapter{path: "/models/x"}
	w := Wrap(inner, sample())
	e, m, err := w.Probe(context.Background())
	if err != nil || e.Name != "strata" || m.Evidence.ServedIDs[0] != "Qwen3-8B" {
		t.Fatalf("probe = %+v %+v %v", e, m, err)
	}
	if c := w.Capabilities(); !c.NativeTimings || !c.Tokenize {
		t.Fatalf("caps = %+v", c)
	}
	p, ok := w.(adapters.LocalModelPathProvider)
	if !ok || p.LocalModelPath() != "/models/x" {
		t.Fatal("LocalModelPathProvider not forwarded")
	}
	lr := adapters.LoaderFor(w)
	if lr == nil {
		t.Fatal("LoadReader not forwarded")
	}
	if _, err := lr.Load(context.Background()); err != nil || inner.loadCalls != 1 {
		t.Fatalf("load calls = %d, err = %v", inner.loadCalls, err)
	}
}

func TestWrapNil(t *testing.T) {
	if Wrap(nil, sample()) != nil {
		t.Fatal("nil adapter wrapped")
	}
	var a adapters.Adapter = &fakeAdapter{}
	if Wrap(a, nil) != a {
		t.Fatal("nil document changed the adapter")
	}
}
