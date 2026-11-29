package microbench

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/execx"
)

func TestBufferSize(t *testing.T) {
	tests := []struct {
		name         string
		l3, free, ex uint64
	}{
		{"default 1GiB", 16 * mib, 64 * gib, gib},
		{"4xL3 wins", 512 * mib, 64 * gib, 2 * gib},
		{"capped at 25% free", 16 * mib, 2 * gib, gib / 2},
		{"floor", 16 * mib, 100 * mib, minBuffer},
	}
	for _, tc := range tests {
		if got := BufferSize(tc.l3, tc.free); got != tc.ex {
			t.Errorf("%s: got %d want %d", tc.name, got, tc.ex)
		}
	}
}

func TestRAMSmall(t *testing.T) {
	mb, err := RAM(context.Background(), RAMOptions{BufferBytes: 16 * mib, Workers: 2, Reps: 2, Latency: false})
	if err != nil {
		t.Fatal(err)
	}
	for n, v := range map[string]*float64{"read": mb.RAMReadGBs, "write": mb.RAMWriteGBs, "copy": mb.RAMCopyGBs} {
		if v == nil || *v <= 0 {
			t.Errorf("%s bandwidth missing", n)
		}
	}
}

func TestRAMCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	start := time.Now()
	if _, err := RAM(ctx, RAMOptions{BufferBytes: 16 * mib, Workers: 2}); err == nil {
		t.Error("expected ctx error")
	}
	if time.Since(start) > time.Second {
		t.Error("cancel not respected")
	}
}

func TestLatency(t *testing.T) {
	ns, err := Latency(context.Background(), 8*mib)
	if err != nil || ns <= 0 {
		t.Fatalf("ns=%v err=%v", ns, err)
	}
}

func TestParseIBGPU(t *testing.T) {
	mb, err := parseIBGPU([]byte(`{"vram_read_gbs":448.2,"vram_copy_gbs":380.1,"h2d_gbs":12.1,"d2h_gbs":12.5,"fp16_tflops":18.4,"tool":"ibgpu-vulkan 0.1"}`))
	if err != nil || *mb.VRAMReadGBs != 448.2 || mb.GPUMicroSource != "ibgpu" || mb.Tool != "ibgpu-vulkan 0.1" {
		t.Fatalf("%+v %v", mb, err)
	}
	if _, err := parseIBGPU([]byte(`{}`)); err == nil {
		t.Error("empty output should error")
	}
	if _, err := parseIBGPU([]byte(`nope`)); err == nil {
		t.Error("bad json should error")
	}
}

func TestGPU(t *testing.T) {
	f := &execx.Fake{Paths: map[string]bool{"ibgpu": true}, Outputs: map[string]string{"/fake/bin/ibgpu": `{"h2d_gbs":11,"tool":"x"}`}}
	mb, err := GPU(context.Background(), f)
	if err != nil || mb == nil || *mb.H2DGBs != 11 {
		t.Fatalf("%+v %v", mb, err)
	}
	mb, err = GPU(context.Background(), &execx.Fake{})
	if mb != nil || err != nil {
		t.Errorf("missing helper must give nil,nil: %+v %v", mb, err)
	}
}

// TestFindIBGPUSibling covers the release layout: the helper is unpacked next to inferometer, not put on PATH.
func TestFindIBGPUSibling(t *testing.T) {
	dir := t.TempDir()
	name := "ibgpu"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	sibling := filepath.Join(dir, name)
	if err := os.WriteFile(sibling, []byte("fake helper"), 0o755); err != nil {
		t.Fatal(err)
	}
	exe := func() (string, error) { return filepath.Join(dir, "inferometer"), nil }

	if got := findIBGPUWith(&execx.Fake{}, exe); got != sibling {
		t.Errorf("sibling lookup = %q, want %q", got, sibling)
	}

	// Absent: no PATH entry, no sibling file. Lookup must come back empty, never a guessed path.
	empty := t.TempDir()
	exe = func() (string, error) { return filepath.Join(empty, "inferometer"), nil }
	if got := findIBGPUWith(&execx.Fake{}, exe); got != "" {
		t.Errorf("missing helper = %q, want empty", got)
	}

	// A directory with the helper's name is not a helper.
	if err := os.Mkdir(filepath.Join(empty, name), 0o755); err != nil {
		t.Fatal(err)
	}
	if got := findIBGPUWith(&execx.Fake{}, exe); got != "" {
		t.Errorf("directory named %s = %q, want empty", name, got)
	}

	// A failing helper is an error (the caller leaves the GPU fields null), not a panic or a fabricated number.
	bad := &execx.Fake{
		Paths:  map[string]bool{"ibgpu": true},
		Errors: map[string]error{execx.Key("/fake/bin/ibgpu"): errors.New("no Vulkan device")},
	}
	if mb, err := GPU(context.Background(), bad); mb != nil || err == nil {
		t.Errorf("failing helper = %+v, %v; want nil,error", mb, err)
	}
}
