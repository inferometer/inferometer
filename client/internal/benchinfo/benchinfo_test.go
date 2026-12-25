package benchinfo

import (
	"context"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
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

// tegelDoc is a converted pack on a two-card machine: no parameter count, parts with their places, one card used.
const tegelDoc = `{"schema":"inferometer.benchinfo","version":"1.1.0",
 "engine":{"name":"tegel","backend":"cuda","spec_decoding":false},
 "model":{"quant":"UD-IQ4_XS","quantizer":"unsloth","weight_bytes":1000,"file_bytes":2500,"file_name":"/home/someone/models/q.pack",
  "source":{"hf_repo":"unsloth/X-GGUF","file_name":"C:\\\\Users\\\\someone\\\\X-UD-IQ4_XS.gguf","weight_bytes":950},
  "parts":{"experts":{"bytes":800,"quant":"IQ4_XS","vram_bytes":200,"ram_bytes":600,"disk_bytes":0},
           "trunk":{"bytes":200,"vram_bytes":200},"engram":{"bytes":1200,"vram_bytes":0,"ram_bytes":1200},"vision":{"bytes":90}}},
 "runtime":{"devices":[{"name":"NVIDIA GeForce RTX 3070","used":true},{"name":"NVIDIA GeForce RTX 2070 SUPER","used":false}],
  "settings":{"--kv":"int8","chunk":4096,"mmap":true,"model-path":"x","api-key":"abc","note":"/home/someone/x","addr":"10.0.0.1","nested":{"a":1}}},
 "capabilities":{"logprobs":{"completion":true,"top_k":20,"semantics":"raw"}}}`

func TestPackOnTwoCards(t *testing.T) {
	d, warn := parseDoc([]byte(tegelDoc))
	if d == nil {
		t.Fatal(warn)
	}
	var e schema.EngineInfo
	ApplyEngine(d, &e)
	if e.LogprobSemantics != "raw" || e.SpecDecoding || e.GPULayersFrac == nil || math.Abs(*e.GPULayersFrac-0.4) > 1e-9 {
		t.Errorf("engine = %+v, frac %v; want raw logprobs and 0.4 of the main weights on the GPU", e, e.GPULayersFrac)
	}
	q := QuantDetail(d)
	if q == nil || q.Source != "benchinfo" || q.Experts.Bytes != 800 || *q.Experts.HostBytes != 600 || *q.Experts.DiskBytes != 0 ||
		q.PLE.Bytes != 1200 || q.Trunk.HostBytes != nil || q.Vision.Bytes != 90 || q.MTP != nil {
		t.Errorf("quant detail = %+v", q)
	}
	gpus := []schema.GPU{{Index: 0, Name: "NVIDIA GeForce RTX 3070"}, {Index: 1, Name: "NVIDIA GeForce RTX 2070 SUPER"}}
	if got := GPUsUsed(d, gpus); !reflect.DeepEqual(got, []int{0}) {
		t.Errorf("gpus used = %v, want [0]", got)
	}
	var m schema.ModelInfo
	ApplyModel(d, &m)
	if m.Evidence.FileName != "q.pack" || m.Evidence.GGUF != nil {
		t.Errorf("evidence = %+v", m.Evidence)
	}
	b, _ := json.Marshal(m)
	for _, leak := range []string{"someone", "/home", "api-key", "model-path", "10.0.0.1", "nested"} {
		if strings.Contains(string(b), leak) {
			t.Errorf("%q reached the run document: %s", leak, b)
		}
	}
	mod := m.Evidence.Raw["benchinfo"].(map[string]any)["model"].(map[string]any)
	if mod["weight_bytes"] != int64(1000) || mod["file_bytes"] != int64(2500) || mod["source"].(map[string]any)["file_name"] != "X-UD-IQ4_XS.gguf" {
		t.Errorf("sizes = %+v", mod)
	}
	set := m.Evidence.Raw["benchinfo"].(map[string]any)["runtime"].(map[string]any)["settings"].(map[string]any)
	if !reflect.DeepEqual(set, map[string]any{"kv": "int8", "chunk": 4096.0, "mmap": true}) {
		t.Errorf("settings = %v", set)
	}
}

func TestPlacesStayUnknownRatherThanGuessed(t *testing.T) {
	n := func(v int64) *int64 { return &v }
	for name, p := range map[string]Parts{
		"nothing":             {},
		"experts only":        {Experts: &Part{Bytes: 10, VRAMBytes: n(5)}},
		"trunk has no place":  {Experts: &Part{Bytes: 10, VRAMBytes: n(5)}, Trunk: &Part{Bytes: 5}},
		"more than the total": {Trunk: &Part{Bytes: 5, VRAMBytes: n(6)}},
	} {
		if f, ok := gpuFraction(p); ok {
			t.Errorf("%s: fraction %v, want unknown", name, f)
		}
	}
	yes, no := true, false
	two := []schema.GPU{{Index: 0, Name: "RTX 3090"}, {Index: 1, Name: "RTX 3090"}}
	for name, dev := range map[string][]Device{
		"not said":            {{Name: "RTX 3090"}},
		"one of two twins":    {{Name: "RTX 3090", Used: &yes}, {Name: "RTX 3090", Used: &no}},
		"a card we can't see": {{Name: "RTX 4090", Used: &yes}},
	} {
		if got := GPUsUsed(&Doc{Runtime: Runtime{Devices: dev}}, two); got != nil {
			t.Errorf("%s: %v, want unknown", name, got)
		}
	}
	if got := GPUsUsed(&Doc{Runtime: Runtime{Devices: []Device{{Name: "RTX 3090", Used: &yes}, {Name: "RTX 3090", Used: &yes}}}}, two); len(got) != 2 {
		t.Errorf("both twins = %v", got)
	}
}

func TestFileSizeReadByTheClientWins(t *testing.T) {
	d := sample()
	m := schema.ModelInfo{Evidence: schema.ModelEvidence{GGUF: &schema.GGUFInfo{WeightBytes: 42}}}
	ApplyModel(d, &m)
	if m.Evidence.GGUF.WeightBytes != 42 {
		t.Errorf("weight bytes = %d, want the size read from the file", m.Evidence.GGUF.WeightBytes)
	}
}

// The published JSON Schema and the Go types must list the same fields.
func TestSchemaFileMatchesTypes(t *testing.T) {
	b, err := os.ReadFile("../../../schema/benchinfo.schema.json")
	if err != nil {
		t.Fatal(err)
	}
	var root map[string]any
	if err := json.Unmarshal(b, &root); err != nil {
		t.Fatal(err)
	}
	part := root["$defs"].(map[string]any)["part"].(map[string]any)
	var check func(path string, ty reflect.Type, s map[string]any)
	check = func(path string, ty reflect.Type, s map[string]any) {
		for ty.Kind() == reflect.Pointer || ty.Kind() == reflect.Slice {
			if ty.Kind() == reflect.Slice {
				s, _ = s["items"].(map[string]any)
			}
			ty = ty.Elem()
		}
		if ty.Kind() != reflect.Struct {
			return
		}
		if s["$ref"] == "#/$defs/part" {
			s = part
		}
		props, _ := s["properties"].(map[string]any)
		seen := 0
		for i := 0; i < ty.NumField(); i++ {
			name, _, _ := strings.Cut(ty.Field(i).Tag.Get("json"), ",")
			p, ok := props[name].(map[string]any)
			if !ok {
				t.Errorf("%s.%s is missing from benchinfo.schema.json", path, name)
				continue
			}
			seen++
			check(path+"."+name, ty.Field(i).Type, p)
		}
		if seen != len(props) {
			t.Errorf("%s: the schema file lists %d fields, the client reads %d", path, len(props), seen)
		}
	}
	check("doc", reflect.TypeOf(Doc{}), root)
}

func TestImpossibleNumbersBecomeUnknown(t *testing.T) {
	d, warn := parseDoc([]byte(`{"schema":"inferometer.benchinfo","version":"1.1",
		"runtime":{"context_size":10000000,"slots":1000000,"parallel":4},"limits":{"max_context":-1},
		"model":{"weight_bytes":2251799813685248,"experts_total":-4,"context_length":32768,"parts":{"trunk":{"bytes":-3}}}}`))
	if d == nil {
		t.Fatal(warn)
	}
	if d.Runtime.ContextSize != 0 || d.Runtime.Slots != 0 || d.Limits.MaxContext != 0 || d.Model.WeightBytes != 0 || d.Model.ExpertsTotal != nil || d.Model.Parts.Trunk.Bytes != 0 {
		t.Errorf("impossible values kept: %+v", d)
	}
	if d.Runtime.Parallel != 4 || d.Model.ContextLength != 32768 {
		t.Error("a good value was dropped")
	}
	if len(warn) != 1 || !strings.Contains(warn[0], "runtime.slots") || !strings.Contains(warn[0], "model.weight_bytes") {
		t.Errorf("warnings = %q", warn)
	}
}

// A part without a size may be most of the model, so the share on the GPU stays unknown.
func TestGPUFractionNeedsEverySize(t *testing.T) {
	n := func(v int64) *int64 { return &v }
	trunk := &Part{Bytes: 100, VRAMBytes: n(100)}
	if f, ok := gpuFraction(Parts{Trunk: trunk, Experts: &Part{RAMBytes: n(900)}}); ok {
		t.Errorf("fraction %v although the experts have no size", f)
	}
	experts := 64
	d := &Doc{Model: Model{ExpertsTotal: &experts, Parts: Parts{Trunk: trunk}}}
	var e schema.EngineInfo
	if ApplyEngine(d, &e); e.GPULayersFrac != nil {
		t.Errorf("fraction %v although the engine left out the experts", *e.GPULayersFrac)
	}
	d.Model.ExpertsTotal = nil
	if ApplyEngine(d, &e); e.GPULayersFrac == nil || *e.GPULayersFrac != 1 {
		t.Errorf("fraction %v, want 1 for a model without experts", e.GPULayersFrac)
	}
}
