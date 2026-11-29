package telemetry

import (
	"bufio"
	"context"
	"sort"
	"time"

	"github.com/inferometer/inferometer/client/internal/wingpu"
)

// startWindowsGPU streams GPU utilization and dedicated-memory usage for non-NVIDIA adapters from
// the Windows performance counters through ONE long-lived PowerShell process (1 Hz; see package
// wingpu for the script, the locale fallback and the LUID-to-GPU-index heuristic). There is no
// power, clock or temperature source, so those fields stay unset (HasPower=false).
// Fail soft: no PowerShell or no counters means no GPU samples from this source.
func (s *Sampler) startWindowsGPU(ctx context.Context, nvidiaCovered bool) {
	if _, err := s.cfg.Runner.LookPath("powershell"); err != nil {
		return
	}
	var hw []wingpu.HWGPU
	for i, v := range s.cfg.GPUVendors {
		if v == "nvidia" && nvidiaCovered {
			continue // nvidia-smi already reports this one, with power
		}
		g := wingpu.HWGPU{Index: i}
		if i < len(s.cfg.GPUPCIIDs) {
			g.PCIID = s.cfg.GPUPCIIDs[i]
		}
		if i < len(s.cfg.GPUVRAMGB) {
			g.VRAMGB = s.cfg.GPUVRAMGB[i]
		}
		hw = append(hw, g)
	}
	if len(hw) == 0 {
		return
	}
	rc, err := s.cfg.Stream.Stream(ctx, "powershell", wingpu.PowerShellArgs(wingpu.StreamScript)...)
	if err != nil {
		return
	}
	s.winStream = rc
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		readWindowsGPU(ctx, bufio.NewScanner(rc), hw, &s.win)
	}()
}

func readWindowsGPU(ctx context.Context, sc *bufio.Scanner, hw []wingpu.HWGPU, l *nvLatest) {
	p := wingpu.NewParser()
	for sc.Scan() {
		if ctx.Err() != nil {
			return
		}
		tk, ok := p.Feed(sc.Text())
		if !ok {
			continue
		}
		keys := make([]string, 0, len(tk))
		for k := range tk {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		idx := wingpu.Map(p.Adapters, keys, hw)
		now := time.Now()
		for k, i := range idx {
			r, ok := tk[k]
			if !ok {
				continue
			}
			l.set(GPUSample{Index: i, UtilPct: r.UtilPct, VRAMUsedMB: r.MemBytes / (1 << 20)}, now)
		}
	}
}
