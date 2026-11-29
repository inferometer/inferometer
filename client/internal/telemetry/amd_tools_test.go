package telemetry

import (
	"context"
	"os"
	"strings"
	"testing"
	"testing/fstest"
	"time"

	"github.com/inferometer/inferometer/client/internal/execx"
)

func fixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestParseAMDMetricFixtures(t *testing.T) {
	all := amdFieldUtil | amdFieldVRAM | amdFieldPower | amdFieldTemp | amdFieldSMClock | amdFieldMemClock
	tests := []struct {
		name   string
		parse  func([]byte) ([]amdMetric, error)
		file   string
		want   []amdMetric
		fields []uint8
	}{
		{
			name: "amd-smi 7.2 with units", parse: parseAMDSMIMetric, file: "amd_smi_metric_7_2.json",
			want:   []amdMetric{{index: 0, sample: GPUSample{UtilPct: 54, VRAMUsedMB: 7582, PowerW: 44.43, HasPower: true, SMClockMHz: 1005, MemClockMHz: 5000, TempC: 61}}},
			fields: []uint8{all},
		},
		{
			name: "amd-smi 6.4 bare numbers and gpu_data", parse: parseAMDSMIMetric, file: "amd_smi_metric_6_4.json",
			want:   []amdMetric{{index: 0, sample: GPUSample{VRAMUsedMB: 2048, SMClockMHz: 300, MemClockMHz: 400}}},
			fields: []uint8{amdFieldUtil | amdFieldVRAM | amdFieldSMClock | amdFieldMemClock},
		},
		{
			name: "rocm-smi 6.2", parse: parseROCMSMIMetric, file: "rocm_smi_6_2.json",
			want:   []amdMetric{{index: 0, bdf: "0000:03:00.0", sample: GPUSample{UtilPct: 58, VRAMUsedMB: 1024, PowerW: 19, HasPower: true, SMClockMHz: 1800, MemClockMHz: 1000, TempC: 45}}},
			fields: []uint8{all},
		},
		{
			name: "rocm-smi legacy N/A", parse: parseROCMSMIMetric, file: "rocm_smi_legacy.json",
			want:   []amdMetric{{index: 0, sample: GPUSample{}}},
			fields: []uint8{amdFieldUtil | amdFieldVRAM},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.parse(fixture(t, tc.file))
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(tc.want) {
				t.Fatalf("got %d entries, want %d: %+v", len(got), len(tc.want), got)
			}
			for i := range got {
				if got[i].index != tc.want[i].index || got[i].bdf != tc.want[i].bdf || got[i].sample != tc.want[i].sample {
					t.Errorf("entry %d = %+v, want %+v", i, got[i], tc.want[i])
				}
				if got[i].fields != tc.fields[i] {
					t.Errorf("entry %d fields = %06b, want %06b", i, got[i].fields, tc.fields[i])
				}
			}
		})
	}
}

func TestParseAMDMetricRejectsBadJSON(t *testing.T) {
	if _, err := parseAMDSMIMetric([]byte("nope")); err == nil {
		t.Error("amd-smi garbage should be an error")
	}
	if _, err := parseROCMSMIMetric([]byte("nope")); err == nil {
		t.Error("rocm-smi garbage should be an error")
	}
}

func wslFS() fstest.MapFS {
	return fstest.MapFS{
		"proc/sys/kernel/osrelease": {Data: []byte("6.6.87.2-microsoft-standard-WSL2\n")},
		"proc/version":              {Data: []byte("Linux version 6.6.87.2-microsoft-standard-WSL2 (root@build) #1 SMP")},
	}
}

func sysfsAMD() fstest.MapFS {
	return fstest.MapFS{
		"sys/class/drm/card0/device/vendor":             {Data: []byte("0x1002\n")},
		"sys/class/drm/card0/device/gpu_busy_percent":   {Data: []byte("77\n")},
		"sys/class/drm/card0/device/mem_info_vram_used": {Data: []byte("1073741824\n")},
	}
}

func runAMDSampler(t *testing.T, fsys fstest.MapFS, paths map[string]bool, outs map[string]string, vendors []string) (*Sampler, *execx.Fake, []Sample) {
	t.Helper()
	f := &execx.Fake{Paths: paths, Outputs: outs}
	s := New(Config{Runner: f, FS: fsys, GPUVendors: vendors, Interval: 10 * time.Millisecond, NoSystem: true})
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	time.Sleep(60 * time.Millisecond)
	samples, _ := s.Stop()
	return s, f, samples
}

func sampleFor(samples []Sample, idx int) (GPUSample, bool) {
	for _, smp := range samples {
		for _, g := range smp.GPUs {
			if g.Index == idx {
				return g, true
			}
		}
	}
	return GPUSample{}, false
}

func callsContain(f *execx.Fake, want string) bool {
	for _, c := range f.Calls {
		if c == want {
			return true
		}
	}
	return false
}

func TestAMDSysfsPreferred(t *testing.T) {
	s, f, samples := runAMDSampler(t, sysfsAMD(),
		map[string]bool{"amd-smi": true, "rocm-smi": true},
		map[string]string{
			"amd-smi metric --json": string(fixture(t, "amd_smi_metric_7_2.json")),
			"rocm-smi --json":       string(fixture(t, "rocm_smi_6_2.json")),
		},
		[]string{"amd"})

	g, ok := sampleFor(samples, 0)
	if !ok || g.UtilPct != 77 || g.VRAMUsedMB != 1024 {
		t.Fatalf("sysfs sample = %+v, ok=%v", g, ok)
	}
	if len(f.Calls) != 0 {
		t.Errorf("sysfs worked but tools were polled: %v", f.Calls)
	}
	if w := s.Warnings(); len(w) != 0 {
		t.Errorf("warnings = %v", w)
	}
}

func TestAMDFallsBackToAMDSMI(t *testing.T) {
	s, f, samples := runAMDSampler(t, wslFS(),
		map[string]bool{"amd-smi": true},
		map[string]string{"amd-smi metric --json": string(fixture(t, "amd_smi_metric_7_2.json"))},
		[]string{"amd"})

	g, ok := sampleFor(samples, 0)
	if !ok || g.UtilPct != 54 || g.VRAMUsedMB != 7582 || !g.HasPower || g.TempC != 61 || g.SMClockMHz != 1005 {
		t.Fatalf("amd-smi sample = %+v, ok=%v", g, ok)
	}
	if !callsContain(f, "amd-smi metric --json") {
		t.Errorf("amd-smi was not called: %v", f.Calls)
	}
	if callsContain(f, "rocm-smi --json") {
		t.Errorf("rocm-smi should not be called when amd-smi works: %v", f.Calls)
	}
	if w := s.Warnings(); len(w) != 0 {
		t.Errorf("warnings = %v", w)
	}
}

func TestAMDFallsBackToROCmSMIWhenAMDSMIMissing(t *testing.T) {
	s, f, samples := runAMDSampler(t, wslFS(),
		map[string]bool{"rocm-smi": true},
		map[string]string{"rocm-smi --json": string(fixture(t, "rocm_smi_6_2.json"))},
		[]string{"amd"})

	g, ok := sampleFor(samples, 0)
	if !ok || g.UtilPct != 58 || g.VRAMUsedMB != 1024 || !g.HasPower || g.TempC != 45 {
		t.Fatalf("rocm-smi sample = %+v, ok=%v", g, ok)
	}
	if !callsContain(f, "rocm-smi --json") {
		t.Errorf("rocm-smi was not called: %v", f.Calls)
	}
	if w := s.Warnings(); len(w) != 0 {
		t.Errorf("warnings = %v", w)
	}
}

func TestAMDFallsBackToROCmSMIWhenAMDSMIUnparsable(t *testing.T) {
	s, f, samples := runAMDSampler(t, wslFS(),
		map[string]bool{"amd-smi": true, "rocm-smi": true},
		map[string]string{
			"amd-smi metric --json": "not json",
			"rocm-smi --json":       string(fixture(t, "rocm_smi_6_2.json")),
		},
		[]string{"amd"})

	g, ok := sampleFor(samples, 0)
	if !ok || g.UtilPct != 58 {
		t.Fatalf("rocm-smi sample = %+v, ok=%v", g, ok)
	}
	if !callsContain(f, "amd-smi metric --json") || !callsContain(f, "rocm-smi --json") {
		t.Errorf("expected both tools to be tried: %v", f.Calls)
	}
	if w := s.Warnings(); len(w) != 0 {
		t.Errorf("warnings = %v", w)
	}
}

func TestAMDUnreadableSysfsCardUsesTool(t *testing.T) {
	fsys := fstest.MapFS{
		"proc/version":                         {Data: []byte("Linux version 6.6.87.2-microsoft-standard-WSL2")},
		"sys/class/drm/card0/device/vendor":    {Data: []byte("0x1002\n")},
		"sys/class/drm/card0/device/device":    {Data: []byte("0x7550\n")},
		"sys/class/drm/card0/device/uevent":    {Data: []byte("PCI_SLOT_NAME=0000:03:00.0\n")},
		"sys/class/drm/card0/device/power_dpm": {Data: []byte("\n")},
	}
	s, f, samples := runAMDSampler(t, fsys,
		map[string]bool{"amd-smi": true},
		map[string]string{"amd-smi metric --json": string(fixture(t, "amd_smi_metric_7_2.json"))},
		[]string{"amd"})

	g, ok := sampleFor(samples, 0)
	if !ok || g.UtilPct != 54 {
		t.Fatalf("tool sample = %+v, ok=%v", g, ok)
	}
	if !callsContain(f, "amd-smi metric --json") {
		t.Errorf("amd-smi was not called: %v", f.Calls)
	}
	if w := s.Warnings(); len(w) != 0 {
		t.Errorf("warnings = %v", w)
	}
}

func TestAMDPartialFieldsStayUnset(t *testing.T) {
	_, _, samples := runAMDSampler(t, wslFS(),
		map[string]bool{"amd-smi": true},
		map[string]string{"amd-smi metric --json": string(fixture(t, "amd_smi_metric_6_4.json"))},
		[]string{"amd"})

	g, ok := sampleFor(samples, 0)
	if !ok {
		t.Fatal("no sample")
	}
	if g.UtilPct != 0 || g.VRAMUsedMB != 2048 || g.SMClockMHz != 300 || g.MemClockMHz != 400 {
		t.Errorf("measured fields = %+v", g)
	}
	if g.HasPower || g.PowerW != 0 {
		t.Errorf("absent power must stay unset: %+v", g)
	}
	if g.TempC != 0 {
		t.Errorf("absent temperature must stay unset: %+v", g)
	}
}

func TestAMDMultiGPUIndexMapping(t *testing.T) {
	_, _, samples := runAMDSampler(t, wslFS(),
		map[string]bool{"amd-smi": true},
		map[string]string{"amd-smi metric --json": string(fixture(t, "amd_smi_metric_multi.json"))},
		[]string{"nvidia", "amd", "amd"})

	g1, ok1 := sampleFor(samples, 1)
	g2, ok2 := sampleFor(samples, 2)
	if !ok1 || !ok2 || g1.UtilPct != 11 || g2.UtilPct != 22 {
		t.Fatalf("mapped samples = %+v %+v (ok %v/%v)", g1, g2, ok1, ok2)
	}
	for _, idx := range []int{0, 3} {
		if g, ok := sampleFor(samples, idx); ok {
			t.Errorf("GPU %d must not be invented: %+v", idx, g)
		}
	}
	for _, smp := range samples {
		for _, g := range smp.GPUs {
			if g.UtilPct == 33 {
				t.Errorf("out-of-range tool entry was mapped: %+v", g)
			}
		}
	}
}

func TestAMDNoSignalWarning(t *testing.T) {
	s, _, samples := runAMDSampler(t, wslFS(), nil, nil, []string{"amd"})
	if len(samples) == 0 {
		t.Fatal("sampler produced no samples")
	}
	want := "WSL2: GPU telemetry unavailable (PowerShell interop disabled); install rocm-smi or enable interop"
	w := s.Warnings()
	if len(w) != 1 || w[0] != want {
		t.Fatalf("warnings = %v, want %q", w, want)
	}
}

func TestAMDNoSignalWarningWhenToolsUnparsable(t *testing.T) {
	s, _, _ := runAMDSampler(t, wslFS(),
		map[string]bool{"amd-smi": true, "rocm-smi": true},
		map[string]string{"amd-smi metric --json": "not json", "rocm-smi --json": "not json"},
		[]string{"amd"})
	want := "WSL2: GPU telemetry unavailable (PowerShell interop disabled); install rocm-smi or enable interop"
	if w := s.Warnings(); len(w) != 1 || w[0] != want {
		t.Fatalf("warnings = %v, want %q", w, want)
	}
}

func TestAMDNoWarningWithoutAMDGPUs(t *testing.T) {
	s, _, _ := runAMDSampler(t, wslFS(), nil, nil, []string{"nvidia"})
	if w := s.Warnings(); len(w) != 0 {
		t.Errorf("warnings = %v", w)
	}
}

func TestAMDNoSignalWarningText(t *testing.T) {
	// The exact shape the site looks for: a leading "AMD telemetry:" tag and the WSL hint.
	s := &Sampler{cfg: Config{FS: wslFS()}, amdChecked: true, amdGPUs: 1, amdSysfs: "none",
		amdToolNotes: []string{"amd-smi unavailable", "rocm-smi unavailable"}}
	s.finalizeAMD()
	got := s.amdWarn[0]
	if !strings.HasPrefix(got, "AMD telemetry: ") || !strings.Contains(got, "no sysfs card") ||
		!strings.Contains(got, "amd-smi and rocm-smi unavailable/unusable") || !strings.HasSuffix(got, "(WSL?)") {
		t.Errorf("warning = %q", got)
	}
}
