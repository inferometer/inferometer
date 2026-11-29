package hwinfo

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/client/internal/wingpu"
	"github.com/inferometer/inferometer/schema"
)

func gw(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile("testdata/gpuwork/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func nvFake(t *testing.T, apps string) *execx.Fake {
	return &execx.Fake{Paths: map[string]bool{"nvidia-smi": true}, Outputs: map[string]string{
		execx.Key("nvidia-smi", nvidiaIdxCmd, "--format=csv,noheader"):  gw(t, "nvidia_gpus.csv"),
		execx.Key("nvidia-smi", nvidiaAppsCmd, "--format=csv,noheader"): gw(t, apps),
	}}
}

func hwOf(vendors ...string) *schema.Hardware {
	hw := &schema.Hardware{DetectionWarnings: []string{}}
	for i, v := range vendors {
		hw.GPUs = append(hw.GPUs, schema.GPU{Index: i, Vendor: v, Name: v + " gpu"})
	}
	return hw
}

func counts(hw *schema.Hardware) []int {
	out := make([]int, len(hw.GPUs))
	for i, g := range hw.GPUs {
		out[i] = -1
		if g.OtherComputeProcesses != nil {
			out[i] = *g.OtherComputeProcesses
		}
	}
	return out
}

func TestCheckOtherGPUWorkNVIDIA(t *testing.T) {
	for _, tc := range []struct {
		name      string
		apps      string
		own       OwnPIDFunc
		want      []int
		warnParts []string // each must appear in some warning; "!x" must appear in none
	}{
		{"engine excluded", "nvidia_apps.csv", func(p int) bool { return p == 4242 }, []int{1, 1},
			[]string{"another application was using the GPU", "GPU 0: 1", "GPU 1: 1"}},
		{"engine unknown: nil, not the total", "nvidia_apps.csv", nil, []int{-1, -1},
			[]string{"not checked", "own process was not identified", "!another application"}},
		{"empty list while engine runs is blind, not 0", "nvidia_apps_empty.csv", func(int) bool { return false }, []int{-1, -1},
			[]string{"listed no compute process", "!another application"}},
		{"unparsable pid counts as other", "nvidia_apps_na.csv", func(p int) bool { return p == 1 }, []int{1, 0}, []string{"GPU 0: 1"}},
		{"own workers excluded", "nvidia_apps.csv", func(p int) bool { return p == 4242 || p == 5151 || p == 9001 }, []int{0, 0}, []string{"!another application"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hw := hwOf("nvidia", "nvidia")
			CheckOtherGPUWork(context.Background(), nvFake(t, tc.apps), "linux", hw, tc.own, "before P2")
			got := counts(hw)
			if got[0] != tc.want[0] || got[1] != tc.want[1] {
				t.Fatalf("counts %v, want %v (warnings %v)", got, tc.want, hw.DetectionWarnings)
			}
			all := strings.Join(hw.DetectionWarnings, "\n")
			for _, p := range tc.warnParts {
				if neg, ok := strings.CutPrefix(p, "!"); ok {
					if strings.Contains(all, neg) {
						t.Errorf("warning must not contain %q: %v", neg, hw.DetectionWarnings)
					}
				} else if !strings.Contains(all, p) {
					t.Errorf("warnings %v missing %q", hw.DetectionWarnings, p)
				}
			}
			for _, w := range hw.DetectionWarnings { // privacy: never pids
				for _, pid := range []string{"4242", "5151", "9001"} {
					if strings.Contains(w, pid) {
						t.Errorf("warning leaks a process id: %q", w)
					}
				}
			}
		})
	}
}

func TestCheckOtherGPUWorkKeepsMaxAcrossCheckpoints(t *testing.T) {
	hw := hwOf("nvidia", "nvidia")
	own := func(p int) bool { return p == 4242 }
	CheckOtherGPUWork(context.Background(), nvFake(t, "nvidia_apps.csv"), "linux", hw, own, "before P2")
	CheckOtherGPUWork(context.Background(), nvFake(t, "nvidia_apps_empty.csv"), "linux", hw, own, "before P6")
	if got := counts(hw); got[0] != 1 || got[1] != 1 {
		t.Fatalf("max not kept: %v", got)
	}
	CheckOtherGPUWork(context.Background(), nvFake(t, "nvidia_apps.csv"), "linux", hw, own, "before P2")
	if n := strings.Count(strings.Join(hw.DetectionWarnings, "\n"), "before P2"); n != 1 {
		t.Errorf("warnings should be deduplicated per identical text: %v", hw.DetectionWarnings)
	}
}

func TestCheckOtherGPUWorkAMD(t *testing.T) {
	f := &execx.Fake{Paths: map[string]bool{"amd-smi": true}, Outputs: map[string]string{
		"amd-smi process --json": gw(t, "amd_process.json")}}
	hw := hwOf("amd", "amd")
	CheckOtherGPUWork(context.Background(), f, "linux", hw, func(p int) bool { return p == 3100 }, "before P6")
	if got := counts(hw); got[0] != 1 || got[1] != 0 {
		t.Fatalf("counts %v", got)
	}
	if strings.Contains(strings.Join(hw.DetectionWarnings, " "), "other-app") {
		t.Error("process names must never be recorded")
	}
}

func TestCheckOtherGPUWorkFailSoft(t *testing.T) {
	for _, tc := range []struct {
		name   string
		goos   string
		hw     *schema.Hardware
		fake   *execx.Fake
		expect string
	}{
		{"no nvidia-smi", "linux", hwOf("nvidia"), &execx.Fake{}, "nvidia-smi not found"},
		{"nvidia query fails", "linux", hwOf("nvidia"), &execx.Fake{Paths: map[string]bool{"nvidia-smi": true}, Errors: map[string]error{
			execx.Key("nvidia-smi", nvidiaIdxCmd, "--format=csv,noheader"): errors.New("boom")}}, "gpu query failed"},
		{"amd garbage", "linux", hwOf("amd"), &execx.Fake{Paths: map[string]bool{"amd-smi": true}, Outputs: map[string]string{"amd-smi process --json": "nope"}}, "unparsable"},
		{"intel", "linux", hwOf("intel"), &execx.Fake{}, "unavailable for intel"},
		{"macos", "darwin", hwOf("apple"), &execx.Fake{}, "unavailable on darwin"},
		// Windows GPU Engine counters are routinely unavailable (Vulkan exposes no Compute/Cuda
		// instances): the failure is a debug log, never a user-facing detection warning.
		{"windows powershell fails", "windows", hwOf("nvidia"), &execx.Fake{}, ""},
		{"engine process unknown reads nothing", "linux", hwOf("nvidia"), &execx.Fake{}, "not checked"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			own := func(int) bool { return false }
			if tc.name == "engine process unknown reads nothing" {
				own = nil
			}
			CheckOtherGPUWork(context.Background(), tc.fake, tc.goos, tc.hw, OwnPIDFunc(own), "before P2")
			for _, g := range tc.hw.GPUs {
				if g.OtherComputeProcesses != nil {
					t.Fatalf("must not fabricate a count: %v", *g.OtherComputeProcesses)
				}
			}
			joined := strings.Join(tc.hw.DetectionWarnings, "\n")
			if tc.expect == "" {
				if joined != "" {
					t.Fatalf("unexpected warning(s): %v", tc.hw.DetectionWarnings)
				}
				return
			}
			if !strings.Contains(joined, tc.expect) {
				t.Fatalf("warnings %v missing %q", tc.hw.DetectionWarnings, tc.expect)
			}
		})
	}
}

func TestCheckOtherGPUWorkWindowsNoAdaptersIsDebugOnly(t *testing.T) {
	key := execx.Key("powershell", wingpu.PowerShellArgs(wingpu.ComputeSnapshotScript)...)
	f := &execx.Fake{Outputs: map[string]string{key: ""}}
	hw := hwOf("nvidia")
	CheckOtherGPUWork(context.Background(), f, "windows", hw, func(int) bool { return false }, "before P2")
	if len(hw.DetectionWarnings) != 0 {
		t.Fatalf("counters without adapters must not warn: %v", hw.DetectionWarnings)
	}
	for _, g := range hw.GPUs {
		if g.OtherComputeProcesses != nil {
			t.Fatalf("must not fabricate a count: %v", *g.OtherComputeProcesses)
		}
	}
}

func TestCheckOtherGPUWorkWindows(t *testing.T) {
	key := execx.Key("powershell", wingpu.PowerShellArgs(wingpu.ComputeSnapshotScript)...)
	f := &execx.Fake{Outputs: map[string]string{key: gw(t, "windows_compute.txt")}}
	hw := hwOf("nvidia", "amd")
	hw.GPUs[0].PCIID, hw.GPUs[1].PCIID = "10de:2684", "1002:7550"
	CheckOtherGPUWork(context.Background(), f, "windows", hw, func(p int) bool { return p == 4100 }, "before P2")
	if got := counts(hw); got[0] != 1 || got[1] != 1 {
		t.Fatalf("counts %v warnings %v", got, hw.DetectionWarnings)
	}
}

func TestParseAMDProcessesShapes(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   string
		want map[int]int
		err  bool
	}{
		{"wrapped", `{"gpu_data":[{"gpu":0,"process_list":[{"process_info":{"pid":"77"}}]}]}`, map[int]int{0: 1}, false},
		{"single object", `{"process_list":[{"process_info":"No running processes detected"}]}`, map[int]int{0: 0}, false},
		{"index by position", `[{"process_list":[]},{"process_list":[{"process_info":{"pid":5}}]}]`, map[int]int{0: 0, 1: 1}, false},
		{"scalar", `3`, nil, true},
	} {
		got, err := parseAMDProcesses([]byte(tc.in))
		if (err != nil) != tc.err {
			t.Fatalf("%s: err %v", tc.name, err)
		}
		for k, n := range tc.want {
			if len(got[k]) != n {
				t.Errorf("%s: gpu %d has %d, want %d", tc.name, k, len(got[k]), n)
			}
		}
	}
}

// WSL2 and containers: nvidia-smi lists nothing; an empty list there is never a measured 0, but a listed process is.
func TestCheckOtherGPUWorkBlindEnvironments(t *testing.T) {
	own := func(p int) bool { return p == 4242 }
	for _, tc := range []struct {
		name     string
		wsl, ctr bool
		apps     string
		want     []int
	}{
		{"native, processes listed", false, false, "nvidia_apps.csv", []int{1, 1}},
		{"wsl, nothing listed", true, false, "nvidia_apps_empty.csv", []int{-1, -1}},
		{"container, nothing listed", false, true, "nvidia_apps_empty.csv", []int{-1, -1}},
		{"native, nothing listed while engine runs", false, false, "nvidia_apps_empty.csv", []int{-1, -1}},
		{"wsl, processes actually listed", true, false, "nvidia_apps.csv", []int{1, 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hw := hwOf("nvidia", "nvidia")
			hw.OS.WSL, hw.OS.Container = tc.wsl, tc.ctr
			CheckOtherGPUWork(context.Background(), nvFake(t, tc.apps), "linux", hw, own, "before P2")
			if got := counts(hw); got[0] != tc.want[0] || got[1] != tc.want[1] {
				t.Fatalf("counts %v want %v (%v)", got, tc.want, hw.DetectionWarnings)
			}
			blind := tc.want[0] < 0
			if has := strings.Contains(strings.Join(hw.DetectionWarnings, "\n"), "listed no compute process"); has != blind {
				t.Errorf("blind warning=%v want %v: %v", has, blind, hw.DetectionWarnings)
			}
		})
	}
}

func TestCheckOtherGPUWorkAMDAbsentAndBlind(t *testing.T) {
	own := func(p int) bool { return p == 3100 }
	for _, tc := range []struct {
		name string
		out  string
		want []int
	}{
		{"gpu missing from output is nil", `[{"gpu":0,"process_list":[{"process_info":{"pid":3100}}]}]`, []int{0, -1}},
		{"no process anywhere is blind", `[{"gpu":0,"process_list":[{"process_info":"No running processes detected"}]},{"gpu":1,"process_list":[]}]`, []int{-1, -1}},
		{"listed elsewhere: empty GPU is 0", `[{"gpu":0,"process_list":[{"process_info":{"pid":3100}},{"process_info":{"pid":5}}]},{"gpu":1,"process_list":[]}]`, []int{1, 0}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &execx.Fake{Paths: map[string]bool{"amd-smi": true}, Outputs: map[string]string{"amd-smi process --json": tc.out}}
			hw := hwOf("amd", "amd")
			CheckOtherGPUWork(context.Background(), f, "linux", hw, own, "before P2")
			if got := counts(hw); got[0] != tc.want[0] || got[1] != tc.want[1] {
				t.Fatalf("counts %v want %v (%v)", got, tc.want, hw.DetectionWarnings)
			}
		})
	}
}
