package refpack

import (
	"bufio"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

// DetectResources gathers free RAM, per-GPU free VRAM, free disk at cacheDir and physical cores.
// hw comes from hwinfo (may be empty). Anything undetectable is -1.
func DetectResources(hw schema.Hardware, cacheDir string) Resources {
	r := Resources{FreeRAMGB: freeRAMGB(hw), FreeDiskGB: -1, Cores: PhysicalCores(hw)}
	if cacheDir != "" {
		_ = os.MkdirAll(cacheDir, 0o755)
		r.FreeDiskGB = FreeDiskGB(cacheDir)
	}
	r.FreeVRAMGB = mapFreeVRAM(hw, nvidiaFreeMiB())
	return r
}

// mapFreeVRAM pairs nvidia-smi's free-memory list (NVIDIA devices only) with the NVIDIA entries of
// hw.GPUs, in detection order. Non-NVIDIA cards must not consume a slot in the nvidia-smi-only list;
// indexing that list with the position in hw.GPUs misassigns VRAM on mixed-vendor machines.
func mapFreeVRAM(hw schema.Hardware, free []float64) []float64 {
	var out []float64
	slot := 0
	for _, g := range hw.GPUs {
		if g.Vendor != "nvidia" {
			continue // the GPU path uses CUDA only
		}
		v := g.VRAMGB * 0.92 // headroom
		if slot < len(free) && free[slot] > 0 {
			v = free[slot] / 1024 * 0.95
		}
		slot++
		out = append(out, v)
	}
	return out
}

// PhysicalCores prefers hwinfo's count, falling back to NumCPU/2 (SMT assumed) and at least 1.
func PhysicalCores(hw schema.Hardware) int {
	if hw.CPU.Cores > 0 {
		return hw.CPU.Cores
	}
	n := runtime.NumCPU() / 2
	if n < 1 {
		n = 1
	}
	return n
}

func freeRAMGB(hw schema.Hardware) float64 {
	if f, err := os.Open("/proc/meminfo"); err == nil {
		defer f.Close()
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			if v, ok := strings.CutPrefix(sc.Text(), "MemAvailable:"); ok {
				if kb, err := strconv.ParseFloat(strings.Fields(v)[0], 64); err == nil {
					return kb / (1 << 20)
				}
			}
		}
	}
	if hw.RAM.TotalGB > 0 {
		return hw.RAM.TotalGB * 0.7
	}
	return -1
}

// nvidiaFreeMiB asks nvidia-smi for memory.free per GPU (nil when unavailable).
func nvidiaFreeMiB() []float64 {
	out, err := exec.Command("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return nil
	}
	var res []float64
	for _, l := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		v, err := strconv.ParseFloat(strings.TrimSpace(l), 64)
		if err != nil {
			return nil
		}
		res = append(res, v)
	}
	return res
}
