package main

import (
	"bufio"
	"context"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
)

// pathAdapter is an adapter whose probe reports a local model path hint.
type pathAdapter struct {
	quickAdapter
	path  string
	calls *int
}

func (p *pathAdapter) LocalModelPath() string {
	if p.calls != nil {
		*p.calls = *p.calls + 1
	}
	return p.path
}

func TestApplyLocalModelPrecision(t *testing.T) {
	modelDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(modelDir, "config.json"), []byte(`{"torch_dtype":"bfloat16"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	writeSafetensorsHeader(t, filepath.Join(modelDir, "model.safetensors"), "model.embed_tokens.weight", "BF16")

	t.Run("local path is detected before the prompt", func(t *testing.T) {
		calls := 0
		a := &pathAdapter{path: modelDir, calls: &calls}
		id := schema.ModelIdentity{}
		prec, ok := applyLocalModelPrecision(true, a, &id)
		if !ok || id.Quant != "BF16" || id.Format != "safetensors" {
			t.Fatalf("ok=%v id=%+v prec=%+v", ok, id, prec)
		}
		if prec.Source != "config.torch_dtype" || precisionSourceLabel(prec.Source) != "config.json" {
			t.Fatalf("source = %q", prec.Source)
		}
		if calls != 1 {
			t.Fatalf("path read %d times", calls)
		}
	})

	t.Run("explicit quant is not overridden and no path is read", func(t *testing.T) {
		calls := 0
		a := &pathAdapter{path: modelDir, calls: &calls}
		id := schema.ModelIdentity{Quant: "FP8"}
		if _, ok := applyLocalModelPrecision(true, a, &id); ok {
			t.Fatal("detection overrode --quant")
		}
		if id.Quant != "FP8" || calls != 0 {
			t.Fatalf("id=%+v calls=%d", id, calls)
		}
	})

	t.Run("missing path stays blank", func(t *testing.T) {
		calls := 0
		a := &pathAdapter{path: filepath.Join(t.TempDir(), "not-there"), calls: &calls}
		id := schema.ModelIdentity{}
		if _, ok := applyLocalModelPrecision(true, a, &id); ok {
			t.Fatal("missing path detected")
		}
		if id.Quant != "" || id.Format != "" {
			t.Fatalf("id=%+v", id)
		}
	})

	t.Run("container path that is not on this host stays blank", func(t *testing.T) {
		if _, err := os.Stat("/models"); err == nil {
			t.Skip("/models exists on this host")
		}
		a := &pathAdapter{path: "/models"}
		id := schema.ModelIdentity{}
		if _, ok := applyLocalModelPrecision(true, a, &id); ok {
			t.Fatal("container path detected")
		}
		if id.Quant != "" {
			t.Fatalf("id=%+v", id)
		}
	})

	t.Run("remote engine never touches the path", func(t *testing.T) {
		calls := 0
		a := &pathAdapter{path: modelDir, calls: &calls}
		id := schema.ModelIdentity{}
		if _, ok := applyLocalModelPrecision(false, a, &id); ok {
			t.Fatal("remote engine detected a local model")
		}
		if id.Quant != "" || calls != 0 {
			t.Fatalf("id=%+v calls=%d", id, calls)
		}
	})
}

func TestParseDepths(t *testing.T) {
	got, err := parseDepths([]string{"0,4k", "16k", "256k", "4096"})
	if err != nil {
		t.Fatal(err)
	}
	want := []int{0, 4096, 16384, 262144}
	if len(got) != len(want) {
		t.Fatalf("depths = %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("depths = %v, want %v", got, want)
		}
	}
	if _, err := parseDepths([]string{"nope"}); err == nil {
		t.Fatal("invalid depth accepted")
	}
}

func TestSlotsFromFlagsAndEnv(t *testing.T) {
	if got := slotsFromFlags(map[string]any{"max_num_seqs": float64(6)}); got != 6 {
		t.Fatalf("flag slots = %d", got)
	}
	if got := slotsFromEnv([]string{"OLLAMA_NUM_PARALLEL=3", "OTHER=1"}); got != 3 {
		t.Fatalf("env slots = %d", got)
	}
}

// The flag lifts a limit and restricts nothing: the run has no mark.
func TestNoTimeLimitFlag(t *testing.T) {
	for _, name := range []string{"run", "compare"} {
		cmd, _, err := rootCmd.Find([]string{name})
		if err != nil || cmd.Flags().Lookup("no-time-limit") == nil {
			t.Errorf("%s has no such flag: %v", name, err)
		}
	}
	if p := buildProvenance("", runOpts{noTimeLimit: true}); p != nil && p.Restrictions != nil {
		t.Errorf("%+v", p.Restrictions)
	}
}

func TestProvenanceRecordsSweepRestrictions(t *testing.T) {
	p := buildProvenance("", runOpts{
		maxConcurrency: 2, concurrency: []int{1, 2}, maxContext: 16384, depths: []string{"0,4k"},
	})
	if p == nil || p.Restrictions == nil {
		t.Fatalf("provenance = %+v", p)
	}
	r := p.Restrictions
	if r.MaxConcurrency != 2 || r.MaxContext != 16384 || len(r.Concurrency) != 2 || len(r.Depths) != 2 || r.Depths[1] != 4096 {
		t.Fatalf("restrictions = %+v", r)
	}
}

func TestPickBackend(t *testing.T) {
	tests := []struct{ flag, probe, libs, cmd, name, src string }{
		{"Vulkan", "cuda", "rocm", "", "vulkan", "flag"},
		{"vulkan", "", "", "", "vulkan", "flag"},
		{"", "cuda", "vulkan", "", "cuda", "probe"},
		{"", "", "vulkan", "cuda", "vulkan", "libs"},
		{"", "", "", "vulkan", "vulkan", "flag"},
		{"HIP", "", "", "", "rocm", "flag"},
		{"", "", "", "", "", ""},
	}
	for _, tc := range tests {
		if n, s := pickBackend(tc.flag, tc.probe, tc.libs, tc.cmd); n != tc.name || s != tc.src {
			t.Errorf("%+v: got %q %q", tc, n, s)
		}
	}
}

// An explicit --engine-backend vulkan is recorded as llama.cpp/vulkan; only a genuinely unknown backend warns.
func TestBackendUnknownWarning(t *testing.T) {
	if got := backendUnknownWarning("vulkan"); got != "" {
		t.Errorf("known backend warned: %q", got)
	}
	got := backendUnknownWarning("")
	if !strings.Contains(got, "backend unknown") || !strings.Contains(got, "--engine-backend") {
		t.Errorf("warning does not explain the unknown backend: %q", got)
	}
}

func TestDecideLocalUsesTheEndpointHost(t *testing.T) {
	tests := []struct {
		name, endpoint, override string
		want                     bool
	}{
		{"ipv4 loopback", "http://127.0.0.1:8080", "auto", true},
		{"ipv6 loopback", "http://[::1]:8080", "auto", true},
		{"localhost", "http://localhost:8080", "auto", true},
		{"another machine", "http://203.0.113.9:8080", "auto", false},
		{"tunnel override", "http://127.0.0.1:8080", "no", false},
		{"own address override", "http://203.0.113.9:8080", "yes", true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var w strings.Builder
			if got := decideLocal(noInput(), &w, runOpts{endpoint: tc.endpoint, engineLocal: tc.override}); got != tc.want {
				t.Errorf("decideLocal(%s, --engine-local=%s) = %v, want %v (%s)", tc.endpoint, tc.override, got, tc.want, w.String())
			}
		})
	}
}

func TestDecideLocalOwnInterfaceAddress(t *testing.T) {
	addrs, err := net.InterfaceAddrs()
	if err != nil {
		t.Skip(err)
	}
	for _, a := range addrs {
		ipn, ok := a.(*net.IPNet)
		if !ok || ipn.IP.IsLoopback() {
			continue
		}
		var w strings.Builder
		endpoint := "http://" + ipn.IP.String() + ":8080"
		if !decideLocal(noInput(), &w, runOpts{endpoint: endpoint, engineLocal: "auto"}) {
			t.Errorf("own interface address %s must be local (%s)", ipn.IP, w.String())
		}
		return
	}
	t.Skip("no non-loopback interface address")
}

func TestHardwareForRemoteCarriesNoGPUs(t *testing.T) {
	old := hardwareProbe
	defer func() { hardwareProbe = old }()
	hardwareProbe = func(context.Context) schema.Hardware {
		return schema.Hardware{CPU: schema.CPU{Model: "test cpu"}, GPUs: []schema.GPU{{Name: "test gpu"}}}
	}
	var w strings.Builder
	hw, err := hardwareFor(context.Background(), true, runOpts{}, &w)
	if err != nil || hw.Source != schema.HardwareLocal || hw.CPU.Model != "test cpu" || len(hw.GPUs) != 1 {
		t.Fatalf("local hardware = %+v, %v", hw, err)
	}
	hw, err = hardwareFor(context.Background(), false, runOpts{}, &w)
	if err != nil || hw.Source != schema.HardwareRemote || len(hw.GPUs) != 0 {
		t.Fatalf("remote hardware = %+v, %v", hw, err)
	}
}

func TestStartTelemetryOnlyForLocalEngine(t *testing.T) {
	old := newTelemetry
	defer func() { newTelemetry = old }()
	calls := 0
	newTelemetry = func(context.Context) (runner.TelemetrySampler, func() *schema.TelemetrySummary) {
		calls++
		return nil, func() *schema.TelemetrySummary { return &schema.TelemetrySummary{} }
	}
	if tele, stop := startTelemetry(context.Background(), false); tele != nil || stop != nil || calls != 0 {
		t.Fatalf("remote engine started telemetry (calls=%d)", calls)
	}
	if _, stop := startTelemetry(context.Background(), true); stop == nil || calls != 1 {
		t.Fatalf("local engine did not start telemetry (calls=%d)", calls)
	}
}

func TestAttachTelemetryDropsRemoteSummary(t *testing.T) {
	sum := &schema.TelemetrySummary{SampleHz: 4}
	local := &schema.Run{Hardware: schema.Hardware{Source: schema.HardwareLocal}}
	attachTelemetry(local, sum)
	if local.TelemetrySummary != sum {
		t.Error("local run lost its telemetry summary")
	}
	remote := &schema.Run{Hardware: schema.Hardware{Source: schema.HardwareRemote}}
	attachTelemetry(remote, sum)
	if remote.TelemetrySummary != nil {
		t.Error("remote run kept a local telemetry summary")
	}
}

func TestReconcileBackendForGPU(t *testing.T) {
	amd := schema.Hardware{GPUs: []schema.GPU{{Vendor: "amd", Name: "AMD Radeon RX 9070 XT"}}}
	nvidia := schema.Hardware{GPUs: []schema.GPU{{Vendor: "nvidia", Name: "RTX 4090"}}}
	if got := reconcileBackendForGPU("cuda", amd); got != "rocm" {
		t.Errorf("amd cuda = %q, want rocm", got)
	}
	if got := reconcileBackendForGPU("cuda", nvidia); got != "cuda" {
		t.Errorf("nvidia cuda = %q, want cuda", got)
	}
	if got := reconcileBackendForGPU("vulkan", amd); got != "vulkan" {
		t.Errorf("vulkan = %q, want vulkan", got)
	}
	if got := reconcileBackendForGPU("cuda", schema.Hardware{}); got != "cuda" {
		t.Errorf("no gpu = %q, want cuda", got)
	}
}

func TestParseGPUIndices(t *testing.T) {
	got, err := parseGPUIndices("1, 0", 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0] != 1 || got[1] != 0 {
		t.Fatalf("indices = %v, want [1 0] (order preserved)", got)
	}
	if got, err := parseGPUIndices("", 2); err != nil || got != nil {
		t.Fatalf("empty = %v, %v; want nil, nil", got, err)
	}
	for _, bad := range []string{"2", "-1", "0,0", "x", ","} {
		if _, err := parseGPUIndices(bad, 2); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
}

func TestApplyNgramQuant(t *testing.T) {
	e := &schema.EngineInfo{}
	applyNgramQuant(e, " BF16 ")
	if got := e.Flags["ngram_quant"]; got != "bf16" {
		t.Fatalf("ngram_quant = %v, want bf16", got)
	}
	applyNgramQuant(e, "   ")
	if got := e.Flags["ngram_quant"]; got != "bf16" {
		t.Fatalf("empty value overwrote the field: %v", got)
	}
}

// A bad --gpus value must stop the command before the benchmark, not after it.
func TestBadGPUListStopsBeforeTheRun(t *testing.T) {
	endpoint := withBenchinfoEnv(t, testBenchinfoDoc)
	started := false
	stub := extraPhases()
	extraPhases = func() map[string]runner.Phase { started = true; return stub }
	out := filepath.Join(t.TempDir(), "run.json")
	var w strings.Builder
	o := runOpts{endpoint: endpoint, profile: "quick", yes: true, engineLocal: "yes", out: out, gpus: "1"}
	err := runBenchmark(context.Background(), strings.NewReader(""), &w, o)
	if err == nil || !strings.Contains(err.Error(), "--gpus") || started {
		t.Fatalf("err=%v, benchmark started=%v", err, started)
	}
	o.gpus = "0"
	if err := runBenchmark(context.Background(), strings.NewReader(""), &w, o); err != nil {
		t.Fatal(err)
	}
	if got := readRun(t, out).Engine.GPUsUsed; len(got) != 1 || got[0] != 0 {
		t.Fatalf("gpus_used = %v", got)
	}
}

func noInput() *bufio.Reader { return bufio.NewReader(strings.NewReader("")) }

// An SSH tunnel looks like a local engine. The README promises a question, so there must be one, and only when it matters.
func TestAsksAboutTunnels(t *testing.T) {
	for _, c := range []struct {
		name, answer string
		o            runOpts
		local, asked bool
	}{
		{"local engine", "\n", runOpts{}, true, true},
		{"tunnel", "n\n", runOpts{}, false, true},
		{"the flag already says it", "", runOpts{engineLocal: "no"}, false, false},
		{"--yes", "", runOpts{yes: true}, true, false},
		{"started by compare", "", runOpts{launchedPID: 7}, true, false},
		{"another machine", "", runOpts{endpoint: "http://192.0.2.1:8080"}, false, false},
	} {
		if c.o.endpoint == "" {
			c.o.endpoint = "http://127.0.0.1:8080"
		}
		var w strings.Builder
		got := decideLocal(bufio.NewReader(strings.NewReader(c.answer)), &w, c.o)
		if asked := strings.Contains(w.String(), "SSH tunnel or port forward"); got != c.local || asked != c.asked {
			t.Errorf("%s: local=%v asked=%v; want %v %v", c.name, got, asked, c.local, c.asked)
		}
	}
}
