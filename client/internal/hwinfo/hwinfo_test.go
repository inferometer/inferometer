package hwinfo

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/schema"
)

// fixtureRunner answers commands from testdata/<case>/cmds.json: the longest key that is a
// substring of the command line wins; values are files relative to the case directory.
type fixtureRunner struct {
	dir  string
	cmds map[string]string
}

func newRunner(t *testing.T, dir string) *fixtureRunner {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, "cmds.json"))
	if err != nil {
		t.Fatal(err)
	}
	m := map[string]string{}
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	return &fixtureRunner{dir, m}
}

func (f *fixtureRunner) match(line string) (string, bool) {
	best := ""
	for k := range f.cmds {
		if strings.Contains(line, k) && len(k) > len(best) {
			best = k
		}
	}
	return best, best != ""
}

func (f *fixtureRunner) Run(_ context.Context, name string, args ...string) ([]byte, error) {
	k, ok := f.match(execx.Key(name, args...))
	if !ok {
		return nil, errors.New("no fixture")
	}
	return os.ReadFile(filepath.Join(f.dir, f.cmds[k]))
}

func (f *fixtureRunner) LookPath(name string) (string, error) {
	for k := range f.cmds {
		if k == name || strings.HasPrefix(k, name+" ") {
			return "/fake/" + name, nil
		}
	}
	if name == "powershell" {
		return "/fake/powershell", nil
	}
	return "", errors.New("not found")
}

func run(t *testing.T, name, goos string) schema.Hardware {
	t.Helper()
	dir := filepath.Join("testdata", name)
	var fsys = os.DirFS(filepath.Join(dir, "root"))
	if _, err := os.Stat(filepath.Join(dir, "root")); err != nil {
		fsys = os.DirFS(t.TempDir())
	}
	return DetectWith(context.Background(), newRunner(t, dir), Options{FS: fsys, GOOS: goos})
}

func TestDetect(t *testing.T) {
	tests := []struct {
		name, goos string
		check      func(t *testing.T, hw schema.Hardware)
	}{
		{"nvidia_2070s", "linux", func(t *testing.T, hw schema.Hardware) {
			eq(t, hw.CPU.Model, "AMD Ryzen 5 3600XT 6-Core Processor")
			eq(t, hw.CPU.Vendor, "AMD")
			eq(t, hw.CPU.Cores, 6)
			eq(t, hw.CPU.Threads, 12)
			eq(t, contains(hw.CPU.ISA, "avx2"), true)
			eq(t, contains(hw.CPU.ISA, "avx512f"), false)
			eq(t, hw.RAM.TotalGB, 62.72)
			eq(t, len(hw.GPUs), 1)
			g := hw.GPUs[0]
			eq(t, g.Vendor, "nvidia")
			eq(t, g.Name, "NVIDIA GeForce RTX 2070 SUPER")
			eq(t, g.PCIID, "10de:1e84")
			eq(t, g.SubsysID, "1458:4008")
			eq(t, g.VRAMGB, 8.0)
			eq(t, g.Compute, "7.5")
			eq(t, g.PowerLimitW, 215.0)
			eq(t, *g.PCIe, schema.PCIeLink{GenCur: 2, WidthCur: 16, GenMax: 3, WidthMax: 16})
			eq(t, hw.Runtimes["cuda_driver"], "13.0")
			eq(t, hw.OS.Name, "Ubuntu")
			eq(t, hw.OS.Version, "22.04")
			eq(t, hw.OS.Kernel, "6.8.0-149-generic")
			eq(t, hw.OS.WSL, false)
			eq(t, hw.Laptop != nil && !*hw.Laptop, true) // peripheral battery ignored
			eq(t, len(hw.DetectionWarnings), 0)
		}},
		{"dual_nvidia", "linux", func(t *testing.T, hw schema.Hardware) {
			eq(t, len(hw.GPUs), 2)
			eq(t, hw.GPUs[1].Index, 1)
			eq(t, hw.GPUs[1].PCIe.WidthCur, 8)
			eq(t, hw.GPUs[1].VRAMGB, 24.0)
			eq(t, hw.GPUs[0].PCIID, "10de:2204")
			eq(t, hw.Laptop == nil, true) // no power_supply dir => unknown
		}},
		{"amd_9070xt", "linux", func(t *testing.T, hw schema.Hardware) {
			eq(t, len(hw.GPUs), 1) // connector dirs ignored
			eq(t, hw.CPU.Model, "AMD Ryzen 5 3600XT 6-Core Processor")
			eq(t, hw.CPU.CPUID != nil, true)
			eq(t, *hw.CPU.CPUID, schema.CPUID{Family: 23, Model: 113, Stepping: 0})
			g := hw.GPUs[0]
			eq(t, g.Vendor, "amd")
			eq(t, g.PCIID, "1002:7550")
			eq(t, g.SubsysID, "1da2:e489")
			eq(t, g.Name, "AMD Radeon RX 9070 XT")
			eq(t, g.Compute, "gfx1201")
			eq(t, g.VRAMGB, 15.92)
			eq(t, *g.PCIe, schema.PCIeLink{GenCur: 4, WidthCur: 16, GenMax: 5, WidthMax: 16})
			eq(t, g.PowerLimitW, 304.0)
			eq(t, g.Driver, "6.14.14")
			eq(t, hw.Runtimes["rocm"], "6.4.1")
		}},
		{"wsl", "linux", func(t *testing.T, hw schema.Hardware) {
			eq(t, hw.OS.WSL, true)
			eq(t, hw.Laptop == nil, true)
			eq(t, len(hw.GPUs), 1)
		}},
		// Salad AMD nodes: WSL2 with /dev/dxg, no /dev/dri and no /sys/class/drm card. amd-smi is the only source.
		{"amd_wsl", "linux", func(t *testing.T, hw schema.Hardware) {
			eq(t, hw.OS.WSL, true)
			eq(t, hw.RAM.TotalGB, 24.0)
			eq(t, len(hw.GPUs), 1)
			g := hw.GPUs[0]
			eq(t, g.Vendor, "amd")
			eq(t, g.PCIID, "1002:7550")
			eq(t, g.Name, "AMD Radeon RX 9070 XT")
			eq(t, g.Compute, "gfx1201")
			eq(t, g.VRAMGB, 15.92)
			eq(t, g.PowerLimitW, 304.0)
			eq(t, hw.Runtimes["rocm"], "7.2.4")
		}},
		// Same node when amd-smi is unavailable/broken: rocminfo is the fallback Salad guarantees.
		{"amd_wsl_rocminfo", "linux", func(t *testing.T, hw schema.Hardware) {
			eq(t, hw.OS.WSL, true)
			eq(t, len(hw.GPUs), 1)
			g := hw.GPUs[0]
			eq(t, g.Vendor, "amd")
			eq(t, g.PCIID, "1002:7550")
			eq(t, g.Name, "AMD Radeon RX 9070 XT")
			eq(t, g.Compute, "gfx1201")
			eq(t, g.VRAMGB, 15.81)
			eq(t, hw.Runtimes["rocm"], "7.2.4")
		}},
		{"windows", "windows", func(t *testing.T, hw schema.Hardware) {
			eq(t, hw.CPU.Model, "13th Gen Intel(R) Core(TM) i7-13700K")
			eq(t, hw.CPU.Vendor, "Intel")
			eq(t, hw.CPU.Cores, 16)
			eq(t, hw.CPU.Threads, 24)
			eq(t, hw.CPU.L3MB, 30.0)
			eq(t, hw.RAM.TotalGB, 32.0)
			eq(t, hw.RAM.Type, "DDR5")
			eq(t, hw.RAM.SpeedMTs, 6000)
			eq(t, hw.RAM.DIMMs, 2)
			eq(t, len(hw.GPUs), 2)
			eq(t, hw.GPUs[0].PCIID, "10de:2702")
		}},
		{"macos", "darwin", func(t *testing.T, hw schema.Hardware) {
			eq(t, hw.CPU.Model, "Apple M2 Max")
			eq(t, hw.CPU.Vendor, "Apple")
			eq(t, hw.RAM.TotalGB, 64.0)
			eq(t, hw.RAM.Type, "unified")
			eq(t, len(hw.GPUs), 1)
			eq(t, hw.GPUs[0].Vendor, "apple")
			eq(t, hw.GPUs[0].Integrated, true)
			eq(t, hw.GPUs[0].Compute, "metal4")
			eq(t, hw.OS.Name, "macOS")
			eq(t, hw.OS.Version, "15.1")
			eq(t, hw.Laptop != nil && *hw.Laptop, true)
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			hw := run(t, tc.name, tc.goos)
			tc.check(t, hw)
			if len(hw.Fingerprint) != 64 {
				t.Errorf("fingerprint %q", hw.Fingerprint)
			}
			if hw.DetectionWarnings == nil {
				t.Error("warnings must be non-nil")
			}
		})
	}
}

func TestWindowsGPUs(t *testing.T) {
	hw := run(t, "windows", "windows")
	eq(t, hw.GPUs[0].Name, "NVIDIA GeForce RTX 4080 SUPER")
	eq(t, hw.GPUs[0].VRAMGB, 15.99)
	eq(t, hw.GPUs[0].SubsysID, "1043:1620")
	eq(t, hw.GPUs[1].Vendor, "intel")
	eq(t, hw.GPUs[1].PCIID, "8086:a780")
	eq(t, hw.GPUs[1].Integrated, true)
	eq(t, hw.Runtimes["cuda_driver"], "12.9")
	eq(t, hw.OS.Name, "Windows 11 Pro")
	eq(t, hw.Laptop != nil && !*hw.Laptop, true)
}

func TestFailSoft(t *testing.T) {
	hw := DetectWith(context.Background(), &execx.Fake{}, Options{FS: os.DirFS(t.TempDir()), GOOS: "linux"})
	if len(hw.DetectionWarnings) == 0 {
		t.Error("expected warnings for empty machine")
	}
	if hw.GPUs == nil || hw.Fingerprint == "" {
		t.Error("GPUs must be non-nil and fingerprint set")
	}
}

func TestFingerprint(t *testing.T) {
	a := schema.Hardware{CPU: schema.CPU{Model: "X"}, RAM: schema.RAM{TotalGB: 31.6},
		GPUs: []schema.GPU{{PCIID: "10de:2204", VRAMGB: 24}, {PCIID: "10de:1e84", VRAMGB: 8}}}
	b := a
	b.GPUs = []schema.GPU{a.GPUs[1], a.GPUs[0]}
	b.RAM.TotalGB = 32.2
	if Fingerprint(a) != Fingerprint(b) {
		t.Error("fingerprint must be order independent and RAM-rounded")
	}
	b.CPU.Model = "Y"
	if Fingerprint(a) == Fingerprint(b) {
		t.Error("cpu must matter")
	}
}

func TestParseDMI(t *testing.T) {
	in := `Memory Device
	Size: 16 GB
	Type: DDR4
	Speed: 3200 MT/s
	Configured Memory Speed: 3000 MT/s
Memory Device
	Size: No Module Installed
	Type: Unknown
Memory Device
	Size: 16 GB
	Type: DDR4
	Speed: 3200 MT/s
	Configured Memory Speed: 3000 MT/s
`
	var r schema.RAM
	parseDMI(in, &r)
	eq(t, r, schema.RAM{Type: "DDR4", SpeedMTs: 3000, DIMMs: 2})
}

func TestPCIID(t *testing.T) {
	eq(t, pciID("0x10DE", "0x1E84"), "10de:1e84")
	eq(t, pciID("0x1002", "xyz"), "")
	v, d := splitPCI("0x1E8410DE")
	eq(t, v+":"+d, "10de:1e84")
}

func contains(s []string, x string) bool {
	sort.Strings(s)
	for _, v := range s {
		if v == x {
			return true
		}
	}
	return false
}

func eq[T comparable](t *testing.T, got, want T) {
	t.Helper()
	if got != want {
		t.Errorf("got %v, want %v", got, want)
	}
}

func TestParseUdevMemory(t *testing.T) {
	var ram schema.RAM
	parseUdevMemory("E: MEMORY_DEVICE_0_SIZE=17179869184\nE: MEMORY_DEVICE_0_TYPE=DDR4\nE: MEMORY_DEVICE_0_CONFIGURED_SPEED_MTS=3200\nE: MEMORY_DEVICE_0_BANK_LOCATOR=P0 CHANNEL A\nE: MEMORY_DEVICE_1_SIZE=17179869184\nE: MEMORY_DEVICE_1_TYPE=DDR4\nE: MEMORY_DEVICE_1_SPEED_MTS=3600\nE: MEMORY_DEVICE_1_CONFIGURED_SPEED_MTS=3200\nE: MEMORY_DEVICE_1_BANK_LOCATOR=P0 CHANNEL B\nE: MEMORY_DEVICE_2_SIZE=0\n", &ram)
	if ram.Type != "DDR4" || ram.SpeedMTs != 3200 || ram.DIMMs != 2 || ram.Channels != 2 {
		t.Fatalf("%+v", ram)
	}
	if cpuListLen("0-15,32-47") != 32 || cpuListLen("3") != 1 {
		t.Fatal("cpuListLen")
	}
}

func TestWinRegistryVRAM(t *testing.T) {
	f := &execx.Fake{Outputs: map[string]string{
		execx.Key("powershell", "-NoProfile", "-NonInteractive", "-Command", winRegVRAMScript): `[{"Match":"PCI\\VEN_1002&DEV_7550&SUBSYS_54031849&REV_C0","Mem":17095983104},{"Match":"PCI\\VEN_1002&DEV_164E&SUBSYS_D0001458&REV_CB","Mem":536870912}]`,
	}}
	d := &detector{ctx: context.Background(), r: f}
	d.hw.GPUs = []schema.GPU{{Vendor: "amd", Name: "AMD Radeon RX 9070 XT", PCIID: "1002:7550", VRAMGB: 4}, {Vendor: "amd", Name: "AMD Radeon(TM) Graphics", PCIID: "1002:164e", VRAMGB: 0.5}}
	d.warn("GPU %s: WMI AdapterRAM is capped at 4 GB and may undercount VRAM", "AMD Radeon RX 9070 XT")
	d.winRegistryVRAM()
	if d.hw.GPUs[0].VRAMGB != 15.92 || d.hw.GPUs[0].Integrated || !d.hw.GPUs[1].Integrated || len(d.warnings) != 0 {
		t.Fatalf("gpus %+v warnings %v", d.hw.GPUs, d.warnings)
	}
}

func TestMacIntelVRAM(t *testing.T) {
	r := &execx.Fake{Outputs: map[string]string{
		"sysctl -n machdep.cpu.brand_string": "Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz",
		"system_profiler SPDisplaysDataType -json": `{"SPDisplaysDataType":[
			{"sppci_model":"Intel UHD Graphics 630","spdisplays_vendor":"sppci_vendor_Intel","spdisplays_vram_shared":"1536 MB"},
			{"sppci_model":"AMD Radeon Pro 5300M","spdisplays_vendor":"sppci_vendor_amd","spdisplays_vram":"4 GB"},
			{"sppci_model":"NVIDIA GeForce GT 650M","spdisplays_vendor":"sppci_vendor_Nvidia","spdisplays_vram":"512 MB"}]}`,
	}}
	d := &detector{ctx: context.Background(), r: r}
	d.macos()
	want := []struct {
		gb         float64
		integrated bool
	}{{1.5, true}, {4, false}, {0.5, false}}
	eq(t, len(d.hw.GPUs), len(want))
	for i, w := range want {
		eq(t, d.hw.GPUs[i].VRAMGB, w.gb)
		eq(t, d.hw.GPUs[i].Integrated, w.integrated)
	}
}

// limitRunner records the time limit of every command.
type limitRunner struct {
	execx.Fake
	limits []time.Duration
}

func (l *limitRunner) RunTimeout(_ context.Context, d time.Duration, _ string, _ ...string) ([]byte, error) {
	l.limits = append(l.limits, d)
	return []byte(`{"Name":"x"}`), nil
}

// A cold powershell.exe can take longer than the 3 s of other probes, and a timeout there loses the GPU.
func TestWindowsQueriesGetTimeForPowerShell(t *testing.T) {
	r := &limitRunner{}
	d := &detector{ctx: context.Background(), r: r}
	if rows, err := d.cim("Win32_VideoController", "Name"); err != nil || len(rows) != 1 {
		t.Fatalf("rows=%v err=%v", rows, err)
	}
	if len(r.limits) != 1 || r.limits[0] < 10*time.Second {
		t.Fatalf("limits %v", r.limits)
	}
}
