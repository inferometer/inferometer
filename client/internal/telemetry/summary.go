package telemetry

import (
	"encoding/json"
	"io"
	"math"
	"slices"
	"sort"
	"time"

	"github.com/inferometer/inferometer/schema"
	"github.com/klauspost/compress/zstd"
)

// Throttle reason bits (nvidia clocks_throttle_reasons) that mean "power or temperature at its limit":
// SW power cap 0x4, HW slowdown 0x8, SW thermal 0x20, HW thermal 0x40, HW power brake 0x80.
const (
	powerTempMask     = 0x4 | 0x8 | 0x20 | 0x40 | 0x80
	throttleClockDrop = 0.15
)

func summarize(samples []Sample, segs []seg, tokens map[string]int, hz float64) schema.TelemetrySummary {
	out := schema.TelemetrySummary{SampleHz: hz, Phases: map[string]schema.PhaseTelemetry{}}
	// reference clock per GPU: the highest SM clock seen in the whole run
	maxClk := map[int]float64{}
	nGPU := 0
	for _, s := range samples {
		for _, g := range s.GPUs {
			if g.SMClockMHz > maxClk[g.Index] {
				maxClk[g.Index] = g.SMClockMHz
			}
			if g.Index+1 > nGPU {
				nGPU = g.Index + 1
			}
		}
	}
	dur := map[string]time.Duration{}
	for _, sg := range segs {
		if !sg.end.IsZero() {
			dur[sg.id] += sg.end.Sub(sg.start)
		}
	}
	byPhase := map[string][]Sample{}
	for _, s := range samples {
		if s.Phase != "" {
			byPhase[s.Phase] = append(byPhase[s.Phase], s)
		}
	}
	ids := map[string]bool{}
	for id := range byPhase {
		ids[id] = true
	}
	for id := range dur {
		ids[id] = true
	}
	for id := range ids {
		ss := byPhase[id]
		pt := schema.PhaseTelemetry{DurationS: dur[id].Seconds()}
		utils := make([][]float64, nGPU)
		powSum := make([]float64, nGPU)
		powN := make([]int, nGPU)
		vramPeak := make([]float64, nGPU)
		tempSum := make([]float64, nGPU)
		tempN := make([]int, nGPU)
		tempMax := make([]float64, nGPU)
		var cpuSum float64
		var ramSum float64
		var ramN int
		for _, s := range ss {
			cpuSum += s.CPUPct
			if s.RAMUsedGB > 0 {
				ramSum += s.RAMUsedGB
				ramN++
			}
			if g := s.RAMUsedGB; g > pt.RAMPeakGB {
				pt.RAMPeakGB = g
			}
			for _, g := range s.GPUs {
				i := g.Index
				utils[i] = append(utils[i], g.UtilPct)
				if g.VRAMUsedMB/1024 > vramPeak[i] {
					vramPeak[i] = g.VRAMUsedMB / 1024
				}
				if g.HasPower {
					powSum[i] += g.PowerW
					powN[i]++
				}
				// TempC == 0 means the sampler had no reading (the field is omitempty in the blob), so it
				// must not pull the average down or count as a maximum.
				if g.TempC > 0 {
					tempSum[i] += g.TempC
					tempN[i]++
					if g.TempC > tempMax[i] {
						tempMax[i] = g.TempC
					}
				}
				if g.ThrottleMask&powerTempMask != 0 && maxClk[i] > 0 && g.SMClockMHz < (1-throttleClockDrop)*maxClk[i] {
					pt.Throttled = true
				}
			}
		}
		if len(ss) > 0 {
			pt.CPUUtilAvg = cpuSum / float64(len(ss))
		}
		if ramN > 0 {
			pt.RAMAvgGB = ramSum / float64(ramN)
		}
		for i := 0; i < nGPU; i++ {
			pt.GPUUtilAvg = append(pt.GPUUtilAvg, mean(utils[i]))
			pt.GPUUtilP95 = append(pt.GPUUtilP95, percentile(utils[i], 95))
			pt.VRAMPeakGB = append(pt.VRAMPeakGB, vramPeak[i])
		}
		if slices.ContainsFunc(powN, func(n int) bool { return n > 0 }) { // no reading at all is unknown, not 0 W
			for i := 0; i < nGPU; i++ {
				pt.PowerAvgW = append(pt.PowerAvgW, powSum[i]/float64(max(1, powN[i])))
			}
		}
		haveTemp := false
		for _, n := range tempN {
			if n > 0 {
				haveTemp = true
				break
			}
		}
		if haveTemp {
			for i := 0; i < nGPU; i++ {
				avg, hi := 0.0, 0.0
				if tempN[i] > 0 {
					avg, hi = tempSum[i]/float64(tempN[i]), tempMax[i]
				}
				pt.TempAvgC = append(pt.TempAvgC, avg)
				pt.TempMaxC = append(pt.TempMaxC, hi)
			}
		}
		if e, ok := energy(ss); ok {
			pt.EnergyJ = &e
			if n := tokens[id]; n > 0 {
				j := e / float64(n)
				pt.JPerToken = &j
			}
		}
		out.Phases[id] = pt
	}
	return out
}

// energy integrates total GPU power over time (trapezoid rule) across consecutive samples of the phase.
func energy(ss []Sample) (float64, bool) {
	total := func(s Sample) (float64, bool) {
		sum, ok := 0.0, false
		for _, g := range s.GPUs {
			if g.HasPower {
				sum += g.PowerW
				ok = true
			}
		}
		return sum, ok
	}
	var e float64
	have := false
	for i := 1; i < len(ss); i++ {
		a, ok1 := total(ss[i-1])
		b, ok2 := total(ss[i])
		if !ok1 || !ok2 {
			continue
		}
		e += (a + b) / 2 * ss[i].T.Sub(ss[i-1].T).Seconds()
		have = true
	}
	return e, have
}

func mean(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	s := 0.0
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

// percentile uses the nearest-rank method.
func percentile(v []float64, p float64) float64 {
	if len(v) == 0 {
		return 0
	}
	c := append([]float64(nil), v...)
	sort.Float64s(c)
	r := int(math.Ceil(p / 100 * float64(len(c))))
	if r < 1 {
		r = 1
	}
	return c[r-1]
}

func sortGPUs(g []GPUSample) {
	sort.Slice(g, func(i, j int) bool { return g[i].Index < g[j].Index })
}

// WriteBlob writes samples as zstd-compressed JSON Lines (one Sample per line).
func WriteBlob(w io.Writer, samples []Sample) error {
	zw, err := zstd.NewWriter(w)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(zw)
	for i := range samples {
		if err := enc.Encode(&samples[i]); err != nil {
			zw.Close()
			return err
		}
	}
	return zw.Close()
}

// WriteBlob writes the samples collected so far; call after Stop.
func (s *Sampler) WriteBlob(w io.Writer) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return WriteBlob(w, s.samples)
}
