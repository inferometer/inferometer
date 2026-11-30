package telemetry

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"
	"time"

	"github.com/inferometer/inferometer/client/internal/execx"
)

func TestParseADLXLine(t *testing.T) {
	tests := []struct {
		name string
		line string
		ok   bool
		want adlxReading
	}{
		{
			name: "full",
			line: `{"gpu":0,"name":"AMD Radeon RX 9070 XT","edge_c":61.5,"hotspot_c":78,"power_w":245.3,"fan_rpm":1200,"gfx_mhz":2400,"mem_mhz":2500,"vram_used_mb":7582}`,
			ok:   true,
			want: adlxReading{GPU: 0, Name: "AMD Radeon RX 9070 XT", EdgeC: 61.5, HotspotC: 78, PowerW: 245.3, FanRPM: 1200, GfxMHz: 2400, MemMHz: 2500, VRAMUsedMB: 7582},
		},
		{
			name: "unsupported metrics omitted",
			line: `{"gpu":1,"name":"AMD Radeon(TM) Graphics","edge_c":45}`,
			ok:   true,
			want: adlxReading{GPU: 1, Name: "AMD Radeon(TM) Graphics", EdgeC: 45},
		},
		{name: "metadata line", line: `{"helper":"adlx-telemetry","version":"1.0.0"}`, ok: false},
		{name: "all zero", line: `{"gpu":0,"name":"AMD Radeon RX 9070 XT"}`, ok: false},
		{name: "negative index", line: `{"gpu":-1,"edge_c":50}`, ok: false},
		{name: "bad json", line: `{"gpu":0,`, ok: false},
		{name: "not json", line: `adlx: initializing`, ok: false},
		{name: "empty", line: ``, ok: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := parseADLXLine(tc.line)
			if ok != tc.ok || (ok && got != tc.want) {
				t.Errorf("got %+v ok=%v, want %+v ok=%v", got, ok, tc.want, tc.ok)
			}
		})
	}
}

func TestMergeGPUs(t *testing.T) {
	base := []GPUSample{{Index: 0, UtilPct: 77, VRAMUsedMB: 1024}}
	extra := []GPUSample{
		{Index: 0, TempC: 61, PowerW: 245, HasPower: true, SMClockMHz: 2400, MemClockMHz: 2500, VRAMUsedMB: 7582},
		{Index: 1, TempC: 45, VRAMUsedMB: 512},
	}
	got := mergeGPUs(base, extra)
	if len(got) != 2 {
		t.Fatalf("merge produced %d samples: %+v", len(got), got)
	}
	g := got[0]
	// Counter utilization and VRAM win; ADLX fills only what the counters lack.
	if g.UtilPct != 77 || g.VRAMUsedMB != 1024 || g.TempC != 61 || !g.HasPower || g.PowerW != 245 || g.SMClockMHz != 2400 {
		t.Errorf("merged GPU 0 = %+v", g)
	}
	if got[1].Index != 1 || got[1].TempC != 45 || got[1].VRAMUsedMB != 512 {
		t.Errorf("ADLX-only GPU = %+v", got[1])
	}
	// An existing power reading is never replaced by the helper.
	withPower := mergeGPUs([]GPUSample{{Index: 0, PowerW: 100, HasPower: true}}, []GPUSample{{Index: 0, PowerW: 999, HasPower: true}})
	if len(withPower) != 1 || withPower[0].PowerW != 100 {
		t.Errorf("power override: %+v", withPower)
	}
}

func TestADLXNameMapping(t *testing.T) {
	names := []string{"AMD Radeon(TM) Graphics", "AMD Radeon RX 9070 XT"}
	vendors := []string{"amd", "amd"}
	if i, ok := adlxMatchName(names, vendors, "AMD Radeon RX 9070 XT"); !ok || i != 1 {
		t.Errorf("exact name match = %d, %v", i, ok)
	}
	if i, ok := adlxMatchName(names, vendors, "AMD Radeon Graphics"); !ok || i != 0 {
		t.Errorf("(TM)-normalized name match = %d, %v", i, ok)
	}
	if _, ok := adlxMatchName(names, []string{"amd", "nvidia"}, "NVIDIA GeForce RTX 4090"); ok {
		t.Error("non-AMD index must not match")
	}
}

func noHelperNextToExe(t *testing.T) {
	t.Helper()
	old := exePath
	exePath = func() (string, error) { return filepath.Join(t.TempDir(), "inferometer.exe"), nil }
	t.Cleanup(func() { exePath = old })
}

func TestFindADLXNextToExecutable(t *testing.T) {
	dir := t.TempDir()
	helper := filepath.Join(dir, "adlx-telemetry.exe")
	if err := os.WriteFile(helper, []byte("fake"), 0o755); err != nil {
		t.Fatal(err)
	}
	old := exePath
	exePath = func() (string, error) { return filepath.Join(dir, "inferometer.exe"), nil }
	t.Cleanup(func() { exePath = old })

	s := New(Config{Runner: &execx.Fake{}})
	if got := s.findADLX(); got != helper {
		t.Errorf("findADLX = %q, want %q", got, helper)
	}
}

func TestSamplerWindowsADLX(t *testing.T) {
	noHelperNextToExe(t)
	wingpu, err := os.ReadFile("../wingpu/testdata/stream_loaded_vulkan.txt")
	if err != nil {
		t.Fatal(err)
	}
	adlx, err := os.ReadFile("testdata/adlx_stream.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	stream := &FakeStream{Outputs: map[string]string{
		"powershell":               string(wingpu),
		"/fake/bin/adlx-telemetry": string(adlx),
	}}
	s := New(Config{
		Runner:     &execx.Fake{Paths: map[string]bool{"powershell": true, "adlx-telemetry": true}},
		Stream:     stream,
		FS:         fstest.MapFS{},
		GOOS:       "windows",
		GPUVendors: []string{"amd", "amd"},
		GPUPCIIDs:  []string{"1002:7550", "1002:164e"},
		GPUVRAMGB:  []float64{15.8, 0.47},
		GPUNames:   []string{"AMD Radeon RX 9070 XT", "AMD Radeon(TM) Graphics"},
		Interval:   10 * time.Millisecond,
		NoSystem:   true,
	})
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	s.SetPhase("P3")
	time.Sleep(200 * time.Millisecond)
	samples, sum := s.Stop()

	if len(stream.Calls) != 2 || stream.Calls[0] != "powershell" || stream.Calls[1] != "/fake/bin/adlx-telemetry" {
		t.Fatalf("stream calls = %v", stream.Calls)
	}
	g, ok := sampleFor(samples, 0)
	if !ok {
		t.Fatalf("no GPU 0 sample in %d samples", len(samples))
	}
	if g.UtilPct <= 0 || g.VRAMUsedMB < 2000 {
		t.Errorf("counter fields lost: %+v", g)
	}
	if g.TempC != 62.25 || !g.HasPower || g.PowerW != 250 || g.SMClockMHz != 2410 {
		t.Errorf("ADLX fields not merged: %+v", g)
	}
	// One sample per GPU index per tick: the helper must merge, not duplicate.
	for _, smp := range samples {
		seen := map[int]bool{}
		for _, x := range smp.GPUs {
			if seen[x.Index] {
				t.Fatalf("duplicate GPU index %d in sample: %+v", x.Index, smp.GPUs)
			}
			seen[x.Index] = true
		}
	}
	if pt := sum.Phases["P3"]; len(pt.TempMaxC) == 0 || pt.TempMaxC[0] < 62 || len(pt.PowerAvgW) == 0 || pt.PowerAvgW[0] <= 0 {
		t.Errorf("summary temp/power = %+v", pt)
	}
	if w := s.Warnings(); len(w) != 0 {
		t.Errorf("warnings = %v", w)
	}
}

func TestSamplerWindowsADLXMissing(t *testing.T) {
	noHelperNextToExe(t)
	wingpu, err := os.ReadFile("../wingpu/testdata/stream_loaded_vulkan.txt")
	if err != nil {
		t.Fatal(err)
	}
	stream := &FakeStream{Outputs: map[string]string{"powershell": string(wingpu)}}
	s := New(Config{
		Runner:     &execx.Fake{Paths: map[string]bool{"powershell": true}},
		Stream:     stream,
		FS:         fstest.MapFS{},
		GOOS:       "windows",
		GPUVendors: []string{"amd"},
		GPUPCIIDs:  []string{"1002:7550"},
		GPUVRAMGB:  []float64{15.8},
		GPUNames:   []string{"AMD Radeon RX 9070 XT"},
		Interval:   10 * time.Millisecond,
		NoSystem:   true,
	})
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	time.Sleep(100 * time.Millisecond)
	samples, _ := s.Stop()

	g, ok := sampleFor(samples, 0)
	if !ok || g.UtilPct <= 0 || g.TempC != 0 || g.HasPower {
		t.Fatalf("fallback sample = %+v, ok=%v", g, ok)
	}
	w := s.Warnings()
	if len(w) != 1 || !strings.Contains(w[0], "adlx-telemetry.exe not found") {
		t.Errorf("warnings = %v", w)
	}
}
