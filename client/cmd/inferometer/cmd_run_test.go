package main

import (
	"context"
	"net"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
)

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
			if got := decideLocal(&w, runOpts{endpoint: tc.endpoint, engineLocal: tc.override}); got != tc.want {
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
		if !decideLocal(&w, runOpts{endpoint: endpoint, engineLocal: "auto"}) {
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
