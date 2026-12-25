package telemetry

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"math"
	"os"
	"strings"
	"testing"
	"testing/fstest"
	"time"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/klauspost/compress/zstd"
)

func TestParseNvidiaLine(t *testing.T) {
	tests := []struct {
		name, line string
		ok         bool
		want       GPUSample
	}{
		{"normal", "2026/11/27 22:05:22.906, 0, 29, 4, 7582, 44.43, 1005, 5000, 49, 0x0000000000000004", true,
			GPUSample{Index: 0, UtilPct: 29, MemUtilPct: 4, VRAMUsedMB: 7582, PowerW: 44.43, HasPower: true, SMClockMHz: 1005, MemClockMHz: 5000, TempC: 49, ThrottleMask: 4}},
		{"na power", "ts, 1, 0, 0, 100, [N/A], 300, 400, 30, 0x1", true,
			GPUSample{Index: 1, VRAMUsedMB: 100, SMClockMHz: 300, MemClockMHz: 400, TempC: 30, ThrottleMask: 1}},
		{"short", "a, b", false, GPUSample{}},
		{"bad index", "ts, x, 0, 0, 0, 0, 0, 0, 0, 0x0", false, GPUSample{}},
	}
	for _, tc := range tests {
		got, ok := parseNvidiaLine(tc.line)
		if ok != tc.ok || (ok && got != tc.want) {
			t.Errorf("%s: got %+v %v", tc.name, got, ok)
		}
	}
}

func mkSample(t0 time.Time, sec float64, phase string, util, power, clk float64, mask uint64) Sample {
	return Sample{T: t0.Add(time.Duration(sec * float64(time.Second))), Phase: phase, CPUPct: 10, RAMUsedGB: 8,
		GPUs: []GPUSample{{Index: 0, UtilPct: util, VRAMUsedMB: 2048, PowerW: power, HasPower: true, SMClockMHz: clk, ThrottleMask: mask}}}
}

func TestSummarize(t *testing.T) {
	t0 := time.Unix(1000, 0)
	var ss []Sample
	for i := 0; i <= 10; i++ { // P3: 10 s at 100 W then 200 W, util 0..100
		p := 100.0
		if i >= 5 {
			p = 200
		}
		ss = append(ss, mkSample(t0, float64(i), "P3", float64(i*10), p, 1800, 0))
	}
	// P4: clock drop to 1000 of 1800 (44%) with power cap => throttled
	ss = append(ss, mkSample(t0, 11, "P4", 100, 215, 1000, 0x4), mkSample(t0, 12, "P4", 100, 215, 1000, 0x4))
	// P5: clock drop but no power/temp reason => not throttled
	ss = append(ss, mkSample(t0, 13, "P5", 50, 100, 1000, 0x1))
	segs := []seg{{"P3", t0, t0.Add(10 * time.Second)}, {"P4", t0.Add(11 * time.Second), t0.Add(12 * time.Second)}, {"P5", t0.Add(13 * time.Second), t0.Add(14 * time.Second)}}
	sum := summarize(ss, segs, map[string]int{"P3": 100}, 4)

	p3 := sum.Phases["P3"]
	if p3.DurationS != 10 || math.Abs(p3.GPUUtilAvg[0]-50) > 1e-9 || p3.GPUUtilP95[0] != 100 || p3.VRAMPeakGB[0] != 2 {
		t.Errorf("P3 %+v", p3)
	}
	// trapezoid: 0-4s ->100*4=400; 4-5s -> 150; 5-10s -> 200*5=1000 => 1550
	if p3.EnergyJ == nil || math.Abs(*p3.EnergyJ-1550) > 1e-9 {
		t.Errorf("energy %v", p3.EnergyJ)
	}
	if p3.JPerToken == nil || math.Abs(*p3.JPerToken-15.5) > 1e-9 {
		t.Errorf("j/token %v", p3.JPerToken)
	}
	if p3.Throttled || !sum.Phases["P4"].Throttled || sum.Phases["P5"].Throttled {
		t.Errorf("throttle flags P3=%v P4=%v P5=%v", p3.Throttled, sum.Phases["P4"].Throttled, sum.Phases["P5"].Throttled)
	}
	if sum.Phases["P5"].JPerToken != nil {
		t.Error("no tokens => no J/token")
	}
	if got := percentile([]float64{1, 2, 3, 4}, 95); got != 4 {
		t.Errorf("p95 %v", got)
	}
}

func TestSummarizeTemperature(t *testing.T) {
	t0 := time.Unix(2000, 0)
	mk := func(sec float64, phase string, gpus ...GPUSample) Sample {
		return Sample{T: t0.Add(time.Duration(sec * float64(time.Second))), Phase: phase, CPUPct: 10, RAMUsedGB: 8, GPUs: gpus}
	}
	ss := []Sample{
		// P3: GPU 0 reads 50 then 60 then no reading; GPU 1 reads 70 once then no readings.
		mk(0, "P3", GPUSample{Index: 0, TempC: 50}, GPUSample{Index: 1, TempC: 70}),
		mk(1, "P3", GPUSample{Index: 0, TempC: 60}, GPUSample{Index: 1}),
		mk(2, "P3", GPUSample{Index: 0}, GPUSample{Index: 1, TempC: 0}),
		// P4: no temperature source at all.
		mk(3, "P4", GPUSample{Index: 0}, GPUSample{Index: 1}),
	}
	segs := []seg{{"P3", t0, t0.Add(2 * time.Second)}, {"P4", t0.Add(3 * time.Second), t0.Add(4 * time.Second)}}
	sum := summarize(ss, segs, nil, 1)

	p3 := sum.Phases["P3"]
	if len(p3.TempAvgC) != 2 || math.Abs(p3.TempAvgC[0]-55) > 1e-9 || math.Abs(p3.TempAvgC[1]-70) > 1e-9 {
		t.Errorf("temp avg %+v", p3.TempAvgC)
	}
	if len(p3.TempMaxC) != 2 || p3.TempMaxC[0] != 60 || p3.TempMaxC[1] != 70 {
		t.Errorf("temp max %+v", p3.TempMaxC)
	}
	// Zero readings are absent, not 0 °C: GPU 1's average stays 70 rather than 70/3.
	if p3.TempAvgC[1] < 70 {
		t.Errorf("zero readings dragged the average down: %v", p3.TempAvgC[1])
	}
	p4 := sum.Phases["P4"]
	if p4.TempAvgC != nil || p4.TempMaxC != nil {
		t.Errorf("no temp source must omit fields: avg=%v max=%v", p4.TempAvgC, p4.TempMaxC)
	}
	b, err := json.Marshal(p4)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(b), "temp_avg_c") || strings.Contains(string(b), "temp_max_c") {
		t.Errorf("empty temperature fields must be omitted from JSON: %s", b)
	}
}

func TestSummarizeRAM(t *testing.T) {
	t0 := time.Unix(3000, 0)
	mk := func(sec float64, phase string, ram float64) Sample {
		return Sample{T: t0.Add(time.Duration(sec * float64(time.Second))), Phase: phase, CPUPct: 10, RAMUsedGB: ram}
	}
	ss := []Sample{
		mk(0, "P3", 8), mk(1, "P3", 12), mk(2, "P3", 0), // zero = no reading, ignored
		mk(3, "P4", 0),
	}
	segs := []seg{{"P3", t0, t0.Add(2 * time.Second)}, {"P4", t0.Add(3 * time.Second), t0.Add(4 * time.Second)}}
	sum := summarize(ss, segs, nil, 1)

	p3 := sum.Phases["P3"]
	if p3.RAMPeakGB != 12 || math.Abs(p3.RAMAvgGB-10) > 1e-9 {
		t.Errorf("RAM peak/avg = %v/%v, want 12/10", p3.RAMPeakGB, p3.RAMAvgGB)
	}
	p4 := sum.Phases["P4"]
	if p4.RAMPeakGB != 0 || p4.RAMAvgGB != 0 {
		t.Errorf("no RAM readings = %v/%v, want 0/0", p4.RAMPeakGB, p4.RAMAvgGB)
	}
	b, err := json.Marshal(p4)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(b), "ram_avg_gb") {
		t.Errorf("missing RAM avg must be omitted from JSON: %s", b)
	}
}

func TestSamplerFakeStream(t *testing.T) {
	pr, pw := io.Pipe()
	fs := &FakeStream{Open: func() (io.ReadCloser, error) { return pr, nil }}
	go func() {
		for i := 0; i < 200; i++ {
			if _, err := io.WriteString(pw, "ts, 0, 55, 10, 4096, 120.5, 1700, 7000, 60, 0x0\n"); err != nil {
				return
			}
			time.Sleep(5 * time.Millisecond)
		}
	}()
	amd := fstest.MapFS{
		"sys/class/drm/card0/device/vendor":                      {Data: []byte("0x1002\n")},
		"sys/class/drm/card0/device/gpu_busy_percent":            {Data: []byte("77\n")},
		"sys/class/drm/card0/device/mem_info_vram_used":          {Data: []byte("1073741824\n")},
		"sys/class/drm/card0/device/hwmon/hwmon3/power1_average": {Data: []byte("150000000\n")},
	}
	s := New(Config{Runner: &execx.Fake{Paths: map[string]bool{"nvidia-smi": true}}, Stream: fs, FS: amd,
		GPUVendors: []string{"nvidia", "amd"}, Interval: 10 * time.Millisecond, NoSystem: true})
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	s.SetPhase("P3")
	time.Sleep(300 * time.Millisecond)
	s.SetTokens("P3", 10)
	samples, sum := s.Stop()
	pw.Close()
	if len(samples) < 5 {
		t.Fatalf("only %d samples", len(samples))
	}
	pt := sum.Phases["P3"]
	if len(pt.GPUUtilAvg) != 2 || pt.GPUUtilAvg[0] != 55 || pt.GPUUtilAvg[1] != 77 {
		t.Errorf("util %+v", pt.GPUUtilAvg)
	}
	if pt.VRAMPeakGB[1] != 1 || pt.PowerAvgW[0] != 120.5 || pt.PowerAvgW[1] != 150 {
		t.Errorf("vram/power %+v %+v", pt.VRAMPeakGB, pt.PowerAvgW)
	}
	if pt.EnergyJ == nil || pt.JPerToken == nil {
		t.Error("energy/jpt missing")
	}

	var buf bytes.Buffer
	if err := s.WriteBlob(&buf); err != nil {
		t.Fatal(err)
	}
	zr, _ := zstd.NewReader(&buf)
	raw, _ := io.ReadAll(zr)
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	var first Sample
	if len(lines) != len(samples) || json.Unmarshal([]byte(lines[0]), &first) != nil || first.T.IsZero() {
		t.Errorf("blob: %d lines vs %d samples", len(lines), len(samples))
	}
}

func TestStartTwice(t *testing.T) {
	s := New(Config{Runner: &execx.Fake{}, NoSystem: true})
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	if s.Start(context.Background()) == nil {
		t.Error("second Start should fail")
	}
	s.Stop()
}

func TestSamplerWindowsCounters(t *testing.T) {
	data, err := os.ReadFile("../wingpu/testdata/stream_loaded_vulkan.txt")
	if err != nil {
		t.Fatal(err)
	}
	fs := &FakeStream{Output: string(data)}
	s := New(Config{Runner: &execx.Fake{Paths: map[string]bool{"powershell": true}}, Stream: fs, GOOS: "windows",
		GPUVendors: []string{"amd", "amd"}, GPUPCIIDs: []string{"1002:7550", "1002:164e"}, GPUVRAMGB: []float64{15.8, 0.47},
		Interval: 10 * time.Millisecond, NoSystem: true})
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	s.SetPhase("P3")
	time.Sleep(200 * time.Millisecond)
	samples, sum := s.Stop()
	if len(fs.Calls) != 1 || fs.Calls[0] != "powershell" {
		t.Fatalf("stream calls: %v", fs.Calls)
	}
	var found bool
	for _, smp := range samples {
		for _, g := range smp.GPUs {
			if g.Index == 0 && g.VRAMUsedMB > 2000 && g.UtilPct >= 0 && !g.HasPower {
				found = true
			}
		}
	}
	if !found {
		t.Fatalf("no mapped GPU sample in %d samples", len(samples))
	}
	if pt := sum.Phases["P3"]; len(pt.GPUUtilAvg) != 2 || pt.GPUUtilAvg[0] <= 0 {
		t.Errorf("summary util %+v", pt.GPUUtilAvg)
	}
}

func TestSamplerWindowsNoPowerShell(t *testing.T) {
	fs := &FakeStream{}
	s := New(Config{Runner: &execx.Fake{}, Stream: fs, GOOS: "windows", GPUVendors: []string{"amd"}, NoSystem: true})
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	s.Stop()
	if len(fs.Calls) != 0 {
		t.Errorf("unexpected stream: %v", fs.Calls)
	}
}

func TestIsWSL(t *testing.T) {
	t.Setenv("WSL_DISTRO_NAME", "")
	tests := []struct {
		name string
		fs   fstest.MapFS
		env  string
		want bool
	}{
		{"osrelease", fstest.MapFS{"proc/sys/kernel/osrelease": {Data: []byte("6.6.87.2-microsoft-standard-WSL2\n")}}, "", true},
		{"proc version fallback", fstest.MapFS{"proc/version": {Data: []byte("Linux version 5.15-microsoft-standard")}}, "", true},
		{"env", fstest.MapFS{}, "Ubuntu-24.04", true},
		{"native linux", fstest.MapFS{"proc/sys/kernel/osrelease": {Data: []byte("6.8.0-149-generic\n")}}, "", false},
		{"no proc", fstest.MapFS{}, "", false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("WSL_DISTRO_NAME", tc.env)
			if got := isWSL(tc.fs); got != tc.want {
				t.Errorf("isWSL = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestWSLHostFallback(t *testing.T) {
	data, err := os.ReadFile("../wingpu/testdata/stream_loaded_vulkan.txt")
	if err != nil {
		t.Fatal(err)
	}
	stream := &FakeStream{Output: string(data)}
	s := New(Config{
		Runner:     &execx.Fake{Paths: map[string]bool{"powershell.exe": true}},
		Stream:     stream,
		FS:         wslFS(),
		GPUVendors: []string{"amd"},
		GPUPCIIDs:  []string{"1002:7550"},
		GPUVRAMGB:  []float64{15.8},
		Interval:   10 * time.Millisecond,
		NoSystem:   true,
	})
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	s.SetPhase("P3")
	time.Sleep(200 * time.Millisecond)
	samples, sum := s.Stop()
	if len(stream.Calls) != 1 || stream.Calls[0] != "powershell.exe" {
		t.Fatalf("stream calls: %v", stream.Calls)
	}
	g, ok := sampleFor(samples, 0)
	if !ok || g.UtilPct <= 0 || g.VRAMUsedMB < 2000 || g.HasPower {
		t.Fatalf("host sample = %+v, ok=%v", g, ok)
	}
	pt := sum.Phases["P3"]
	if len(pt.GPUUtilAvg) != 1 || pt.GPUUtilAvg[0] <= 0 || pt.VRAMPeakGB[0] < 2 {
		t.Errorf("summary = %+v", pt)
	}
	if w := s.Warnings(); len(w) != 0 {
		t.Errorf("warnings = %v", w)
	}
}

func TestWSLNoHostStreamWhenSysfsWorks(t *testing.T) {
	fsys := sysfsAMD()
	fsys["proc/sys/kernel/osrelease"] = &fstest.MapFile{Data: []byte("6.6.87.2-microsoft-standard-WSL2\n")}
	stream := &FakeStream{Output: "unused"}
	s := New(Config{
		Runner:     &execx.Fake{Paths: map[string]bool{"powershell.exe": true}},
		Stream:     stream,
		FS:         fsys,
		GPUVendors: []string{"amd"},
		Interval:   10 * time.Millisecond,
		NoSystem:   true,
	})
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	time.Sleep(60 * time.Millisecond)
	samples, _ := s.Stop()
	if len(stream.Calls) != 0 {
		t.Errorf("Linux sysfs worked but the host stream was started: %v", stream.Calls)
	}
	if g, ok := sampleFor(samples, 0); !ok || g.UtilPct != 77 {
		t.Errorf("sysfs sample = %+v, ok=%v", g, ok)
	}
	if w := s.Warnings(); len(w) != 0 {
		t.Errorf("warnings = %v", w)
	}
}

// Power that no GPU reported is left out; it used to be published as 0 W.
func TestSummarizeWithoutPowerReadings(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a, b := mkSample(t0, 0, "P3", 90, 0, 1800, 0), mkSample(t0, 1, "P3", 90, 0, 1800, 0)
	a.GPUs[0].HasPower, b.GPUs[0].HasPower = false, false
	p3 := summarize([]Sample{a, b}, []seg{{"P3", t0, t0.Add(time.Second)}}, nil, 4).Phases["P3"]
	if p3.PowerAvgW != nil || p3.EnergyJ != nil || len(p3.GPUUtilAvg) != 1 {
		t.Fatalf("power %v, energy %v, util %v", p3.PowerAvgW, p3.EnergyJ, p3.GPUUtilAvg)
	}
}
