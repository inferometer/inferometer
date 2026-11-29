package hwinfo

import (
	"github.com/klauspost/cpuid/v2"
	"github.com/shirou/gopsutil/v4/cpu"
	"github.com/shirou/gopsutil/v4/mem"
)

// liveCPU fills gaps using in-process probes (gopsutil, cpuid). No-op unless Options.Live.
func (d *detector) liveCPU() {
	if !d.o.Live {
		return
	}
	c := &d.hw.CPU
	if c.Cores == 0 {
		if n, err := cpu.CountsWithContext(d.ctx, false); err == nil {
			c.Cores = n
		}
	}
	if c.Threads == 0 {
		if n, err := cpu.CountsWithContext(d.ctx, true); err == nil {
			c.Threads = n
		}
	}
	if c.Model == "" || c.Vendor == "" {
		if infos, err := cpu.InfoWithContext(d.ctx); err == nil && len(infos) > 0 {
			if c.Model == "" {
				c.Model = infos[0].ModelName
			}
			if c.Vendor == "" {
				c.Vendor = vendorName(infos[0].VendorID)
			}
		}
	}
	if len(c.ISA) == 0 {
		feats := map[string]cpuid.FeatureID{
			"sse4.2": cpuid.SSE42, "avx": cpuid.AVX, "avx2": cpuid.AVX2, "fma": cpuid.FMA3, "f16c": cpuid.F16C,
			"avx512f": cpuid.AVX512F, "avx512bw": cpuid.AVX512BW, "avx512vl": cpuid.AVX512VL, "avx512vnni": cpuid.AVX512VNNI,
			"avx512bf16": cpuid.AVX512BF16, "amx": cpuid.AMXTILE, "neon": cpuid.ASIMD, "sve": cpuid.SVE,
		}
		for _, n := range []string{"sse4.2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512vnni", "avx512bf16", "amx", "neon", "sve"} {
			if cpuid.CPU.Supports(feats[n]) {
				c.ISA = append(c.ISA, n)
			}
		}
	}
	if d.hw.RAM.TotalGB == 0 {
		if v, err := mem.VirtualMemoryWithContext(d.ctx); err == nil {
			d.hw.RAM.TotalGB = round2(float64(v.Total) / (1 << 30))
		}
	}
}
