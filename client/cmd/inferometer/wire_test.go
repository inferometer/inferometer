package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/schema"
)

// The client knows the PID of an engine it launched, so the other-GPU-work check can exclude it without
// --inspect-process. An engine it did not launch still needs inspection, and without either the check warns.
func TestGPUWorkCheckUsesLaunchedPID(t *testing.T) {
	oldPID, oldRoots := enginePID, engineRoots
	defer func() { enginePID, engineRoots = oldPID, oldRoots }()

	const engine = 4242
	f := &execx.Fake{Paths: map[string]bool{"nvidia-smi": true}, Outputs: map[string]string{
		execx.Key("nvidia-smi", "--query-gpu=index,gpu_uuid", "--format=csv,noheader"):        "0, GPU-x\n",
		execx.Key("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"): "GPU-x, 4242\n",
	}}
	newHW := func() *schema.Hardware {
		return &schema.Hardware{DetectionWarnings: []string{}, GPUs: []schema.GPU{{Vendor: "nvidia", Name: "nvidia gpu"}}}
	}

	t.Run("launched engine excludes itself without the flag", func(t *testing.T) {
		enginePID, engineRoots = engine, nil
		hw := newHW()
		gpuWorkCheckWith(context.Background(), f, "linux", hw, "before P2")
		if len(hw.DetectionWarnings) != 0 {
			t.Fatalf("warnings = %v, want none", hw.DetectionWarnings)
		}
		if hw.GPUs[0].OtherComputeProcesses == nil || *hw.GPUs[0].OtherComputeProcesses != 0 {
			t.Fatalf("other compute processes = %v, want 0", hw.GPUs[0].OtherComputeProcesses)
		}
	})

	t.Run("unknown PID still warns", func(t *testing.T) {
		enginePID, engineRoots = 0, nil
		hw := newHW()
		gpuWorkCheckWith(context.Background(), f, "linux", hw, "before P2")
		if hw.GPUs[0].OtherComputeProcesses != nil {
			t.Fatalf("fabricated a count without an engine process: %v", *hw.GPUs[0].OtherComputeProcesses)
		}
		if !strings.Contains(strings.Join(hw.DetectionWarnings, "\n"), "not checked") {
			t.Fatalf("warnings = %v, want not checked", hw.DetectionWarnings)
		}
	})

	t.Run("inspect roots still identify an external engine", func(t *testing.T) {
		enginePID, engineRoots = 0, []int32{engine}
		hw := newHW()
		gpuWorkCheckWith(context.Background(), f, "linux", hw, "before P2")
		if len(hw.DetectionWarnings) != 0 {
			t.Fatalf("warnings = %v, want none", hw.DetectionWarnings)
		}
		if hw.GPUs[0].OtherComputeProcesses == nil || *hw.GPUs[0].OtherComputeProcesses != 0 {
			t.Fatalf("other compute processes = %v, want 0", hw.GPUs[0].OtherComputeProcesses)
		}
	})
}

// An engine that redirects to another host must not make the client hand over its API key.
func TestEngineKeyStaysWithTheEndpoint(t *testing.T) {
	got := map[string]string{}
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { got["other"] = r.Header.Get("Authorization") }))
	defer other.Close()
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got["engine"+r.URL.Path] = r.Header.Get("Authorization")
		switch r.URL.Path {
		case "/same":
			http.Redirect(w, r, "/v1/models", http.StatusTemporaryRedirect)
		case "/away":
			http.Redirect(w, r, other.URL+"/v1/models", http.StatusTemporaryRedirect)
		}
	}))
	defer engine.Close()
	defer func(k string) { apiKey = k }(apiKey)
	apiKey = "engine-key"
	for _, p := range []string{"/same", "/away"} {
		resp, err := engineHTTPClient(engine.URL).Get(engine.URL + p)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
	}
	if got["engine/same"] != "Bearer engine-key" || got["engine/v1/models"] != "Bearer engine-key" {
		t.Errorf("the endpoint did not get the key: %v", got)
	}
	if v, asked := got["other"]; !asked || v != "" {
		t.Errorf("the other host got %q (asked: %v)", v, asked)
	}
}
