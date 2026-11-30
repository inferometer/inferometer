package telemetry

// Native Windows AMD telemetry through the optional `adlx-telemetry` helper (client/tools/adlx-telemetry).
//
// The Windows GPU performance counters (windows.go) expose utilization and dedicated VRAM only. On
// RDNA4 the legacy ADL overdrive APIs are gone and neither amd-smi nor rocm-smi is shipped, so edge
// temperature, hotspot and package power come from AMD's ADLX API instead. The helper is a small
// native program that prints one JSON object per GPU per tick; it is discovered next to the client
// executable or on PATH. When it is absent, every ADLX field stays unset and finalizeWindows records
// one warning: values are never inferred.
//
// Helper wire format (one object per line, no wrapper):
//
//	{"gpu":0,"name":"AMD Radeon RX 9070 XT","edge_c":61.5,"hotspot_c":78.0,
//	 "power_w":245.3,"fan_rpm":1200,"gfx_mhz":2400,"mem_mhz":2500,"vram_used_mb":7582}
//
// Only fields ADLX actually returned are present. The client merges them into the counter samples:
// utilization and VRAM prefer the performance counters, ADLX fills temperature/power/clocks when the
// counters have nothing.

import (
	"bufio"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// adlxHelperName is the executable searched next to the client and on PATH. Windows appends ".exe"
// itself, so both spellings are tried.
const adlxHelperName = "adlx-telemetry"

// adlxReading is one line of helper output. Missing JSON fields stay zero, which the caller treats
// as "no reading" (the helper omits unsupported metrics).
type adlxReading struct {
	GPU        int     `json:"gpu"`
	Name       string  `json:"name"`
	EdgeC      float64 `json:"edge_c"`
	HotspotC   float64 `json:"hotspot_c"`
	PowerW     float64 `json:"power_w"`
	FanRPM     float64 `json:"fan_rpm"`
	GfxMHz     float64 `json:"gfx_mhz"`
	MemMHz     float64 `json:"mem_mhz"`
	VRAMUsedMB float64 `json:"vram_used_mb"`
}

func (r adlxReading) hasAny() bool {
	return r.EdgeC > 0 || r.HotspotC > 0 || r.PowerW > 0 || r.FanRPM > 0 ||
		r.GfxMHz > 0 || r.MemMHz > 0 || r.VRAMUsedMB > 0
}

// parseADLXLine accepts one helper line. A malformed line, a metadata line or an object with no
// usable metric is ignored rather than turned into a zero reading.
func parseADLXLine(line string) (adlxReading, bool) {
	line = strings.TrimSpace(line)
	if line == "" || line[0] != '{' {
		return adlxReading{}, false
	}
	var r adlxReading
	if err := json.Unmarshal([]byte(line), &r); err != nil {
		return adlxReading{}, false
	}
	if r.GPU < 0 || !r.hasAny() {
		return adlxReading{}, false
	}
	return r, true
}

// adlxArgs is the persistent 1 Hz stream. The client samples at 4 Hz and holds the last reading for
// 5 s, so one helper tick per second is enough for temperature and power.
func adlxArgs() []string { return []string{"--stream", "--interval-ms", "1000"} }

// exePath is a variable so tests can point "next to the client" at a temporary directory.
var exePath = os.Executable

// findADLX returns the helper path: next to the client executable first, then PATH. An empty result
// means the feature is unavailable, not that the GPU has no sensors.
func (s *Sampler) findADLX() string {
	if p, err := exePath(); err == nil && p != "" {
		cand := filepath.Join(filepath.Dir(p), adlxHelperName+".exe")
		if st, err := os.Stat(cand); err == nil && !st.IsDir() {
			return cand
		}
	}
	for _, name := range []string{adlxHelperName, adlxHelperName + ".exe"} {
		if p, err := s.cfg.Runner.LookPath(name); err == nil && strings.TrimSpace(p) != "" {
			return p
		}
	}
	return ""
}

func (s *Sampler) hasAMD() bool {
	for _, v := range s.cfg.GPUVendors {
		if v == "amd" {
			return true
		}
	}
	return false
}

// startADLX starts the helper stream on native Windows. It fails soft: a missing binary, a failed
// start or unparsable output leaves the ADLX fields unset and is reported by finalizeWindows.
func (s *Sampler) startADLX(ctx context.Context) {
	if !s.hasAMD() {
		return
	}
	s.adlxChecked = true
	exe := s.findADLX()
	if exe == "" {
		s.adlxNote = "adlx-telemetry.exe not found next to the client or on PATH"
		return
	}
	s.adlxFound = true
	rc, err := s.cfg.Stream.Stream(ctx, exe, adlxArgs()...)
	if err != nil {
		s.adlxNote = "adlx-telemetry.exe could not start"
		return
	}
	s.adlxStream = rc
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		readADLX(ctx, bufio.NewScanner(rc), &s.adlxLatest, s.adlxIndex, func() {
			s.mu.Lock()
			s.adlxSignal = true
			s.mu.Unlock()
		})
	}()
}

// readADLX parses helper lines and stores them by Hardware.GPUs index. A line whose GPU cannot be
// mapped is dropped: a reading is never attributed to a guessed adapter.
func readADLX(ctx context.Context, sc *bufio.Scanner, l *nvLatest, mapIndex func(int, string) (int, bool), seen func()) {
	for sc.Scan() {
		if ctx.Err() != nil {
			return
		}
		r, ok := parseADLXLine(sc.Text())
		if !ok {
			continue
		}
		idx, ok := mapIndex(r.GPU, r.Name)
		if !ok {
			continue
		}
		l.set(GPUSample{
			Index:       idx,
			TempC:       r.EdgeC,
			PowerW:      r.PowerW,
			HasPower:    r.PowerW > 0,
			SMClockMHz:  r.GfxMHz,
			MemClockMHz: r.MemMHz,
			VRAMUsedMB:  r.VRAMUsedMB,
		}, time.Now())
		seen()
	}
}

// adlxIndex maps the helper's AMD GPU ordinal/name onto Hardware.GPUs. The helper only enumerates
// AMD adapters, so the ordinal is the ordinal among AMD entries in GPUVendors. A name match wins
// when GPUNames was supplied (it is in normal runs), because a machine can expose an iGPU first.
func (s *Sampler) adlxIndex(ord int, name string) (int, bool) {
	if i, ok := adlxMatchName(s.cfg.GPUNames, s.cfg.GPUVendors, name); ok {
		return i, true
	}
	k := 0
	for i, v := range s.cfg.GPUVendors {
		if v != "amd" {
			continue
		}
		if k == ord {
			return i, true
		}
		k++
	}
	return 0, false
}

// adlxMatchName matches the helper's adapter name against detected AMD GPUs. Names are compared
// case-insensitively after dropping vendor marks such as "(TM)" and collapsing spaces.
func adlxMatchName(names, vendors []string, name string) (int, bool) {
	want := adlxNormName(name)
	if want == "" {
		return 0, false
	}
	for i, n := range names {
		if i >= len(vendors) || vendors[i] != "amd" {
			continue
		}
		if adlxNormName(n) == want {
			return i, true
		}
	}
	return 0, false
}

func adlxNormName(s string) string {
	r := strings.NewReplacer("(TM)", "", "(R)", "", "(C)", "", "\u2122", "", "\u00ae", "")
	s = r.Replace(s)
	s = strings.ToLower(s)
	return strings.Join(strings.Fields(s), " ")
}

// mergeGPUs fills fields the performance counters do not provide from ADLX, keeping one sample per
// GPU index. Counter utilization always wins; an ADLX-only GPU keeps its zero utilization, which
// is the honest value when no counter source exists.
func mergeGPUs(base, extra []GPUSample) []GPUSample {
	if len(extra) == 0 {
		return base
	}
	out := append([]GPUSample(nil), base...)
	at := make(map[int]int, len(out))
	for i, g := range out {
		at[g.Index] = i
	}
	for _, g := range extra {
		i, ok := at[g.Index]
		if !ok {
			at[g.Index] = len(out)
			out = append(out, g)
			continue
		}
		b := &out[i]
		if b.TempC == 0 {
			b.TempC = g.TempC
		}
		if !b.HasPower && g.HasPower {
			b.PowerW, b.HasPower = g.PowerW, true
		}
		if b.SMClockMHz == 0 {
			b.SMClockMHz = g.SMClockMHz
		}
		if b.MemClockMHz == 0 {
			b.MemClockMHz = g.MemClockMHz
		}
		if b.VRAMUsedMB == 0 {
			b.VRAMUsedMB = g.VRAMUsedMB
		}
	}
	return out
}

// finalizeWindows records why native Windows AMD temperature/power is absent. It runs after the
// helper stream has stopped. A working helper is silent; a missing one produces one clear warning
// so the site can say "not recorded" instead of showing an unexplained blank.
func (s *Sampler) finalizeWindows() {
	if !s.adlxChecked || s.adlxSignal {
		return
	}
	msg := "AMD telemetry: GPU temperature/power not recorded"
	switch {
	case !s.adlxFound:
		msg += " (" + s.adlxNote + "; build client/tools/adlx-telemetry and place adlx-telemetry.exe next to the client)"
	case s.adlxNote != "":
		msg += " (" + s.adlxNote + ")"
	default:
		msg += " (adlx-telemetry.exe produced no readable samples)"
	}
	s.mu.Lock()
	s.amdWarn = append(s.amdWarn, msg)
	s.mu.Unlock()
}
