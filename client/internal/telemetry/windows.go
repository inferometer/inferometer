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
// exe is "powershell" on native Windows and "powershell.exe" for WSL2 interop; the same host helper
// can later carry an ADLX power/temperature source without changing the util/VRAM path.
func (s *Sampler) startWindowsGPU(ctx context.Context, exe string, hw []wingpu.HWGPU) bool {
	if len(hw) == 0 {
		return false
	}
	if _, err := s.cfg.Runner.LookPath(exe); err != nil {
		return false
	}
	rc, err := s.cfg.Stream.Stream(ctx, exe, wingpu.PowerShellArgs(wingpu.StreamScript)...)
	if err != nil {
		return false
	}
	s.winStream = rc
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		readWindowsGPU(ctx, bufio.NewScanner(rc), hw, &s.win, &s.winSignal)
	}()
	return true
}

// windowsHWGPUs builds the LUID-mapping table from the detected GPUs. An NVIDIA GPU already covered
// by nvidia-smi is skipped so its samples are not counted twice.
func (s *Sampler) windowsHWGPUs(nvidiaCovered bool) []wingpu.HWGPU {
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
	return hw
}

func readWindowsGPU(ctx context.Context, sc *bufio.Scanner, hw []wingpu.HWGPU, l *nvLatest, signal *bool) {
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
		if len(idx) > 0 {
			*signal = true
		}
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

// finalizeWSL records the reason WSL2 telemetry is empty. When the Linux AMD path had no signal and
// the host fallback could not start (no powershell.exe on PATH / interop disabled), the site should
// say so instead of showing blank GPU columns.
func (s *Sampler) finalizeWSL() {
	if !s.wsl || s.amdSignal || s.winSignal || !s.winHostTried {
		return
	}
	s.mu.Lock()
	s.amdWarn = append(s.amdWarn, "WSL2: GPU telemetry unavailable (PowerShell interop disabled); install rocm-smi or enable interop")
	s.mu.Unlock()
}
