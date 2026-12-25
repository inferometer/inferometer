package locality

import (
	"context"
	"os"
	"sync/atomic"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/client/internal/wingpu"
)

// fakeSampler reports idle load until busy is set, then the configured busy load.
type fakeSampler struct {
	busy         atomic.Bool
	gpuOK, cpuOK bool
	idleG, busyG float64
	idleC, busyC float64
	pwrOK        bool
	idleP, busyP float64
}

func (f *fakeSampler) GPUPower(context.Context) (float64, bool) {
	if f.busy.Load() {
		return f.busyP, f.pwrOK
	}
	return f.idleP, f.pwrOK
}

func (f *fakeSampler) GPUBusy(context.Context) (float64, bool) {
	if f.busy.Load() {
		return f.busyG, f.gpuOK
	}
	return f.idleG, f.gpuOK
}
func (f *fakeSampler) CPUBusy(context.Context) (float64, bool) {
	time.Sleep(5 * time.Millisecond)
	if f.busy.Load() {
		return f.busyC, f.cpuOK
	}
	return f.idleC, f.cpuOK
}

type slowAdapter struct {
	adapters.Adapter
	s *fakeSampler
}

func (a slowAdapter) Complete(context.Context, adapters.GenRequest) (adapters.GenResult, error) {
	a.s.busy.Store(true)
	time.Sleep(120 * time.Millisecond)
	a.s.busy.Store(false)
	return adapters.GenResult{}, nil
}

func TestProbe(t *testing.T) {
	cases := []struct {
		name string
		s    *fakeSampler
		want Verdict
	}{
		{"local gpu", &fakeSampler{gpuOK: true, cpuOK: true, idleG: 3, busyG: 95, idleC: 5, busyC: 9}, Local},
		{"local cpu-only engine", &fakeSampler{cpuOK: true, idleC: 4, busyC: 80}, Local},
		{"remote (tunnel)", &fakeSampler{gpuOK: true, cpuOK: true, idleG: 2, busyG: 3, idleC: 6, busyC: 8}, Remote},
		{"no samplers", &fakeSampler{}, Unknown},
		// Engine that keeps the GPU busy between requests (PolyStrata): util saturated, power rises.
		{"busy idle gpu, power rises", &fakeSampler{gpuOK: true, cpuOK: true, pwrOK: true, idleG: 88, busyG: 100, idleC: 20, busyC: 25, idleP: 105, busyP: 170}, Local},
		// Saturated util and no power reading: can't tell, must not claim remote.
		{"busy idle gpu, no power", &fakeSampler{gpuOK: true, cpuOK: true, idleG: 90, busyG: 95, idleC: 20, busyC: 22}, Unknown},
		{"remote with power reading", &fakeSampler{gpuOK: true, cpuOK: true, pwrOK: true, idleG: 2, busyG: 3, idleC: 5, busyC: 7, idleP: 18, busyP: 19}, Remote},
	}
	for _, c := range cases {
		got := Probe(context.Background(), slowAdapter{s: c.s}, c.s)
		if got.Verdict != c.want {
			t.Errorf("%s: got %v (%s), want %v", c.name, got.Verdict, got.Detail, c.want)
		}
	}
}

func TestHostIsThisMachine(t *testing.T) {
	if !HostIsThisMachine("http://127.0.0.1:8080") || !HostIsThisMachine("http://localhost:1") {
		t.Fatal("loopback")
	}
	if !HostIsThisMachine("http://0.0.0.0:8080") || !HostIsThisMachine("http://[::]:8080") {
		t.Fatal("the listen-on-all address is this machine")
	}
	if HostIsThisMachine("http://203.0.113.9:8080") {
		t.Fatal("TEST-NET address must not be local")
	}
}

func TestSystemSamplerWindowsGPUBusy(t *testing.T) {
	idle, err := os.ReadFile("../wingpu/testdata/snapshot_idle.txt")
	if err != nil {
		t.Fatal(err)
	}
	loaded, err := os.ReadFile("../wingpu/testdata/stream_loaded_vulkan.txt")
	if err != nil {
		t.Fatal(err)
	}
	key := execx.Key("powershell", wingpu.PowerShellArgs(wingpu.SnapshotScript)...)
	for _, tc := range []struct {
		name string
		out  string
		ok   bool
		min  float64
	}{
		{"idle snapshot", string(idle), true, 0},
		{"loaded (stream format, CRLF)", string(loaded), true, 60},
		{"empty", "", false, 0},
	} {
		s := SystemSampler{R: &execx.Fake{Paths: map[string]bool{"powershell": true}, Outputs: map[string]string{key: tc.out}}, GOOS: "windows"}
		got, ok := s.windowsGPUBusy(context.Background())
		if ok != tc.ok || got < tc.min {
			t.Errorf("%s: got %v %v", tc.name, got, ok)
		}
	}
	if _, ok := (SystemSampler{R: &execx.Fake{}, GOOS: "windows"}).windowsGPUBusy(context.Background()); ok {
		t.Error("no powershell must be unavailable")
	}
}

func TestSystemSamplerMinActive(t *testing.T) {
	if (SystemSampler{GOOS: "windows"}).MinActive() <= 0 || (SystemSampler{GOOS: "linux"}).MinActive() != 0 {
		t.Error("MinActive must be set on Windows only")
	}
}

func TestSystemSamplerGPUBusyWindows(t *testing.T) {
	loaded, _ := os.ReadFile("../wingpu/testdata/stream_loaded_vulkan.txt")
	key := execx.Key("powershell", wingpu.PowerShellArgs(wingpu.SnapshotScript)...)
	s := SystemSampler{R: &execx.Fake{Paths: map[string]bool{"powershell": true}, Outputs: map[string]string{key: string(loaded)}}, GOOS: "windows"}
	if v, ok := s.GPUBusy(context.Background()); !ok || v < 60 {
		t.Errorf("GPUBusy = %v %v", v, ok)
	}
}
