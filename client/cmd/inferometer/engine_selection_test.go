package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
)

// llamaLookalike serves a llama.cpp-shaped /props, so scoring every adapter picks llama.cpp even when
// the engine is something else (RustingStrata). It records the paths it receives.
type llamaLookalike struct {
	mu    sync.Mutex
	paths []string
}

func (l *llamaLookalike) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/props", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"default_generation_settings":{"n_ctx":8192,"n_parallel":4},`+
			`"total_slots":4,"build_info":"b1234-abcdef0","model_path":"/tmp/fake.gguf"}`)
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"data":[{"id":"fake"}]}`)
	})
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "ok") })
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		l.mu.Lock()
		l.paths = append(l.paths, r.URL.Path)
		l.mu.Unlock()
		mux.ServeHTTP(w, r)
	})
}

// An explicit engine selection (manifest/catalog or --engine-name) must be used as-is. Without it the
// same endpoint is mis-detected as llama.cpp; a name that is not a registered adapter still falls back.
func TestDefaultDetectAdapterUsesExplicitEngine(t *testing.T) {
	l := &llamaLookalike{}
	srv := httptest.NewServer(l.handler())
	defer srv.Close()

	auto, err := defaultDetectAdapter(context.Background(), srv.URL, "", "")
	if err != nil {
		t.Fatalf("auto-detect: %v", err)
	}
	if auto.Name() != "llama.cpp" {
		t.Fatalf("auto-detect picked %q, want llama.cpp (the lookalike's /props)", auto.Name())
	}

	a, err := defaultDetectAdapter(context.Background(), srv.URL, "", "rustingstrata")
	if err != nil {
		t.Fatalf("explicit engine: %v", err)
	}
	if a.Name() != "rustingstrata" {
		t.Fatalf("explicit engine picked %q, want rustingstrata", a.Name())
	}
	if a.Capabilities().RawCompletions {
		t.Fatal("rustingstrata must keep raw_completions: false")
	}

	// A generic --engine-name is not a registered adapter: detection still decides.
	fallback, err := defaultDetectAdapter(context.Background(), srv.URL, "", "some-wrapper")
	if err != nil {
		t.Fatalf("fallback: %v", err)
	}
	if fallback.Name() != "llama.cpp" {
		t.Fatalf("generic name picked %q, want detection (llama.cpp)", fallback.Name())
	}
}

// A full compare run against a RustingStrata-like engine: the manifest entry selects the rustingstrata
// adapter, so P0 calibration and P2 warmup take the chat route and nothing reaches /v1/completions.
func TestCompareUsesCatalogAdapterNotLlamaDetection(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip()
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "fakeengine")
	if b, err := exec.Command("go", "build", "-o", bin, "../../internal/orchestrator/testdata/fakeengine").CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, b)
	}
	model := filepath.Join(dir, "m.gguf")
	os.WriteFile(model, []byte("GGUF\x03\x00\x00\x00"), 0o644)
	reqlog := filepath.Join(dir, "requests.log")

	mf := manifest.Manifest{Version: 1, SuiteVersion: "1.0", Engines: []manifest.Engine{
		{ID: "rustingstrata-linux", Engine: "rustingstrata", Backend: "cpu",
			Install: manifest.Install{Kind: manifest.KindSystem},
			Launch:  "{exe} --port {port} --model {model} --ctx {ctx} --chatonly --reqlog " + reqlog,
			Ready:   manifest.Ready{TimeoutS: 30}, Formats: []string{"gguf"}},
	}}
	data, _ := json.Marshal(mf)
	pub, priv, _ := ed25519.GenerateKey(nil)
	mp := filepath.Join(dir, "manifest.json")
	os.WriteFile(mp, data, 0o644)
	os.WriteFile(mp+".sig", []byte(manifest.Sign(data, priv)), 0o644)

	oldD, oldH, oldT, oldP := detectAdapter, hardwareProbe, newTelemetry, extraPhases
	defer func() { detectAdapter, hardwareProbe, newTelemetry, extraPhases = oldD, oldH, oldT, oldP }()
	// Compare launched the engine from the manifest, so it must never detect it.
	detectAdapter = func(context.Context, string, string, string) (adapters.Adapter, error) {
		t.Error("compare called detection; it must use the manifest's catalog adapter")
		return nil, fmt.Errorf("detection must not run in compare")
	}
	hardwareProbe, newTelemetry = nil, nil
	// Keep P0 (probe + calibration) and P2 (warmup) real; the rest is not what this test measures.
	extraPhases = func() map[string]runner.Phase {
		return map[string]runner.Phase{
			runner.P1: runner.StubPhase{Phase: runner.P1},
			runner.P3: runner.StubPhase{Phase: runner.P3}, runner.P3b: runner.StubPhase{Phase: runner.P3b},
			runner.P5: runner.StubPhase{Phase: runner.P5}, runner.P6: runner.StubPhase{Phase: runner.P6},
			runner.P7: runner.StubPhase{Phase: runner.P7},
		}
	}

	out := filepath.Join(dir, "out")
	var buf bytes.Buffer
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	err := runCompare(ctx, strings.NewReader(""), &buf, compareOpts{
		model: model, profile: "quick", manifestSrc: mp, outDir: out, yes: true,
		engineBin: map[string]string{"rustingstrata-linux": bin}, key: pub, readyInterval: 20 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("%v\n%s", err, buf.String())
	}

	b, err := os.ReadFile(filepath.Join(out, "rustingstrata-linux.run.json"))
	if err != nil {
		t.Fatal(err)
	}
	var run schema.Run
	if err := json.Unmarshal(b, &run); err != nil {
		t.Fatal(err)
	}
	if run.Failure != nil {
		t.Fatalf("run failed: %+v\n%s", run.Failure, buf.String())
	}
	if run.Engine.Name != "rustingstrata" {
		t.Errorf("engine.name = %q, want rustingstrata", run.Engine.Name)
	}
	if run.Engine.Backend != "cpu" || run.Engine.BackendSource != schema.BackendSourceManifest {
		t.Errorf("engine backend = %q (%s), want cpu from the manifest", run.Engine.Backend, run.Engine.BackendSource)
	}
	if run.Provenance == nil || run.Provenance.EngineProfile == nil || run.Provenance.EngineProfile.ID != "rustingstrata" {
		t.Errorf("engine profile provenance = %+v, want rustingstrata", run.Provenance)
	}
	if !strings.Contains(run.Engine.LaunchCmdRaw, "--cache-ram 0") {
		t.Errorf("launch command %q lacks the profile's cache-disable flag", run.Engine.LaunchCmdRaw)
	}
	for _, w := range run.Hardware.DetectionWarnings {
		if strings.Contains(w, "cache-policy") || strings.Contains(w, "lacks") {
			t.Errorf("cache flag was appended but the run still warns: %q", w)
		}
	}

	rb, err := os.ReadFile(reqlog)
	if err != nil {
		t.Fatalf("no request log: %v", err)
	}
	var chatBodies []string
	for _, line := range strings.Split(strings.TrimSpace(string(rb)), "\n") {
		if line == "" {
			continue
		}
		parts := strings.SplitN(line, " ", 3)
		path := parts[1]
		// /props is a declared probe source of the verified rustingstrata profile (build_info -> version),
		// so a profile-driven probe may read it. That this is not detection is proven by the detectAdapter
		// override above (it fails the test if compare calls detection) and by the rustingstrata profile ID.
		if path == "/v1/completions" {
			t.Errorf("request reached /v1/completions: %s", line)
		}
		if path == "/v1/chat/completions" {
			body := ""
			if len(parts) == 3 {
				body = parts[2]
			}
			chatBodies = append(chatBodies, body)
		}
	}
	// P0 calibration makes two 1-token probes, then P2 warmup generates.
	if len(chatBodies) < 3 {
		t.Fatalf("only %d chat requests; want P0 calibration and P2 warmup", len(chatBodies))
	}
	var calibration, warmup bool
	for _, body := range chatBodies {
		var obj map[string]any
		if err := json.Unmarshal([]byte(body), &obj); err != nil {
			t.Fatalf("chat body: %v", err)
		}
		if _, raw := obj["prompt"]; raw {
			t.Errorf("chat route received a raw completions body: %s", body)
		}
		if strings.Contains(body, "[calibration]") {
			calibration = true
		}
		if mt, _ := obj["max_tokens"].(float64); mt == 32 {
			warmup = true
		}
	}
	if !calibration {
		t.Error("P0 calibration did not use /v1/chat/completions")
	}
	if !warmup {
		t.Error("P2 warmup did not use /v1/chat/completions")
	}
}
