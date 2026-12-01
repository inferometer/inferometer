package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
)

const testBenchinfoDoc = `{
  "schema": "inferometer.benchinfo",
  "version": "1.0.0",
  "engine": {
    "name": "strata", "version": "0.1.70", "commit": "abc123", "tag": "v0.1.70",
    "source_url": "https://github.com/Niko1221/Strata", "backend": "rocm",
    "spec_decoding": true
  },
  "model": {
    "served_ids": ["Qwen3-8B"], "base_model": "qwen3-8b", "format": "gguf",
    "quant": "Q4_K_M", "quant_class": "~4bit", "quantizer": "unsloth", "dtype": "bf16",
    "architecture": "qwen3", "params_total": 1000, "params_active": 1000,
    "context_length": 32768, "vocab_size": 151936, "tokenizer": "qwen2", "weight_bytes": 500
  },
  "runtime": {
    "context_size": 16384, "slots": 2,
    "devices": [{"vendor": "amd", "name": "Radeon RX 9070 XT", "vram_mb": 16304}]
  },
  "cache": {
    "prompt_cache": true, "cache_control": "launch",
    "disable_flags": ["--prompt-cache", "0"]
  }
}`

// withBenchinfoEnv installs a test endpoint, adapter and phases and returns the cleanup.
func withBenchinfoEnv(t *testing.T, doc string) (endpoint string) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/benchinfo" && r.URL.Path != "/.well-known/benchinfo" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, doc)
	}))
	t.Cleanup(srv.Close)

	oldD, oldH, oldP := detectAdapter, hardwareProbe, extraPhases
	t.Cleanup(func() { detectAdapter, hardwareProbe, extraPhases = oldD, oldH, oldP })
	detectAdapter = func(context.Context, string, string, string) (adapters.Adapter, error) {
		return &quickAdapter{pp: 1e6, tg: 1e6}, nil
	}
	hardwareProbe = func(context.Context) schema.Hardware {
		return schema.Hardware{CPU: schema.CPU{Model: "test cpu"}, GPUs: []schema.GPU{{Name: "test gpu"}}}
	}
	// Keep P0 (probe + cache-policy check) real; nothing else is under test here.
	extraPhases = func() map[string]runner.Phase {
		return map[string]runner.Phase{
			runner.P1: runner.StubPhase{Phase: runner.P1}, runner.P2: runner.StubPhase{Phase: runner.P2},
			runner.P3: runner.StubPhase{Phase: runner.P3}, runner.P3b: runner.StubPhase{Phase: runner.P3b},
			runner.P5: runner.StubPhase{Phase: runner.P5}, runner.P6: runner.StubPhase{Phase: runner.P6},
			runner.P7: runner.StubPhase{Phase: runner.P7},
		}
	}
	return srv.URL
}

func readRun(t *testing.T, path string) *schema.Run {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var run schema.Run
	if err := json.Unmarshal(b, &run); err != nil {
		t.Fatal(err)
	}
	return &run
}

func TestRunUsesBenchinfoAndKeepsConfirmation(t *testing.T) {
	endpoint := withBenchinfoEnv(t, testBenchinfoDoc)
	out := filepath.Join(t.TempDir(), "run.json")
	var w strings.Builder
	// Blank answers keep the benchinfo-derived defaults at every prompt. The input also answers
	// the process-inspection and source questions, which are unrelated to this test.
	err := runBenchmark(context.Background(), strings.NewReader(strings.Repeat("\n", 30)), &w, runOpts{
		endpoint: endpoint, profile: "quick", out: out,
	})
	if err != nil {
		t.Fatalf("%v\n%s", err, w.String())
	}
	log := w.String()
	if !strings.Contains(log, "Confirm what is being benchmarked") {
		t.Fatalf("benchinfo skipped the confirmation prompt:\n%s", log)
	}
	if !strings.Contains(log, "engine [strata]") {
		t.Fatalf("benchinfo engine name not used as the prompt default:\n%s", log)
	}

	run := readRun(t, out)
	if run.Engine.Name != "strata" || run.Engine.Version != "0.1.70" || run.Engine.Commit != "abc123" {
		t.Fatalf("engine identity = %+v", run.Engine)
	}
	if run.Engine.Backend != "rocm" || run.Engine.BackendSource != schema.BackendSourceProbe {
		t.Fatalf("backend = %q (%q)", run.Engine.Backend, run.Engine.BackendSource)
	}
	if !run.Engine.SpecDecoding || run.Engine.NCtx != 16384 || run.Engine.Slots != 2 {
		t.Fatalf("engine runtime = %+v", run.Engine)
	}
	id := run.Model.UserConfirmed
	if id == nil || id.BaseModel != "qwen3-8b" || id.Quant != "Q4_K_M" || id.Format != "gguf" || id.Quantizer != "unsloth" {
		t.Fatalf("model identity = %+v", id)
	}
	if g := run.Model.Evidence.GGUF; g == nil || g.Architecture != "qwen3" || g.WeightBytes != 500 {
		t.Fatalf("model evidence gguf = %+v", run.Model.Evidence.GGUF)
	}
	if raw, ok := run.Model.Evidence.Raw["benchinfo"].(map[string]any); !ok || raw["version"] != "1.0.0" {
		t.Fatalf("model evidence raw = %+v", run.Model.Evidence.Raw)
	}
	// Hardware identity is never taken from benchinfo's informational devices list.
	if len(run.Hardware.GPUs) != 1 || run.Hardware.GPUs[0].Name != "test gpu" {
		t.Fatalf("hardware gpus = %+v", run.Hardware.GPUs)
	}
	// cache.disable_flags are present but the launch command is empty: the existing warning must fire.
	warn := strings.Join(run.Hardware.DetectionWarnings, "\n")
	if !strings.Contains(warn, "launch command lacks") || !strings.Contains(warn, "--prompt-cache 0") {
		t.Fatalf("cache warning missing: %v", run.Hardware.DetectionWarnings)
	}
}

func TestRunExplicitFlagsOverrideBenchinfo(t *testing.T) {
	endpoint := withBenchinfoEnv(t, testBenchinfoDoc)
	out := filepath.Join(t.TempDir(), "run.json")
	var w strings.Builder
	err := runBenchmark(context.Background(), nil, &w, runOpts{
		endpoint: endpoint, profile: "quick", out: out, yes: true,
		baseModel: "mine", quant: "FP8", format: "safetensors", quantizer: "me",
		engineName: "myengine", engineBackend: "cuda",
		engineRepo: "https://github.com/me/fork", engineTag: "v9",
	})
	if err != nil {
		t.Fatalf("%v\n%s", err, w.String())
	}
	run := readRun(t, out)
	if run.Engine.Name != "myengine" {
		t.Fatalf("engine name = %q, want explicit --engine-name", run.Engine.Name)
	}
	if run.Engine.Backend != "cuda" || run.Engine.BackendSource != schema.BackendSourceFlag {
		t.Fatalf("backend = %q (%q), want explicit --engine-backend", run.Engine.Backend, run.Engine.BackendSource)
	}
	if run.Engine.SourceURL != "https://github.com/me/fork" || run.Engine.SourceTag != "v9" {
		t.Fatalf("source = %q tag = %q, want explicit --engine-repo/--engine-tag", run.Engine.SourceURL, run.Engine.SourceTag)
	}
	id := run.Model.UserConfirmed
	if id == nil || id.BaseModel != "mine" || id.Quant != "FP8" || id.Format != "safetensors" || id.Quantizer != "me" {
		t.Fatalf("model identity = %+v, want explicit flags", id)
	}
}

func TestRunWithoutBenchinfoFallsBackToProbes(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	defer srv.Close()
	out := filepath.Join(t.TempDir(), "run.json")

	oldD, oldH, oldP := detectAdapter, hardwareProbe, extraPhases
	defer func() { detectAdapter, hardwareProbe, extraPhases = oldD, oldH, oldP }()
	detectAdapter = func(context.Context, string, string, string) (adapters.Adapter, error) {
		return &quickAdapter{pp: 1e6, tg: 1e6}, nil
	}
	hardwareProbe = func(context.Context) schema.Hardware {
		return schema.Hardware{CPU: schema.CPU{Model: "test cpu"}, GPUs: []schema.GPU{{Name: "test gpu"}}}
	}
	extraPhases = func() map[string]runner.Phase {
		return map[string]runner.Phase{
			runner.P1: runner.StubPhase{Phase: runner.P1}, runner.P2: runner.StubPhase{Phase: runner.P2},
			runner.P3: runner.StubPhase{Phase: runner.P3}, runner.P3b: runner.StubPhase{Phase: runner.P3b},
			runner.P5: runner.StubPhase{Phase: runner.P5}, runner.P6: runner.StubPhase{Phase: runner.P6},
			runner.P7: runner.StubPhase{Phase: runner.P7},
		}
	}
	var w strings.Builder
	if err := runBenchmark(context.Background(), nil, &w, runOpts{endpoint: srv.URL, profile: "quick", out: out, yes: true}); err != nil {
		t.Fatalf("%v\n%s", err, w.String())
	}
	run := readRun(t, out)
	if run.Engine.Name != "fake" || run.Engine.NCtx != 65536 || run.Engine.Slots != 4 {
		t.Fatalf("probe fallback lost: %+v", run.Engine)
	}
	if id := run.Model.UserConfirmed; id == nil || id.BaseModel != "" || id.Quant != "" {
		t.Fatalf("probe fallback invented a model identity: %+v", id)
	}
	if _, ok := run.Model.Evidence.Raw["benchinfo"]; ok {
		t.Fatalf("no benchinfo endpoint, but evidence carries one: %+v", run.Model.Evidence.Raw)
	}
}
