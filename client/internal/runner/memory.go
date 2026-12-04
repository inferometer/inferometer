package runner

import (
	"fmt"
	"strings"
)

// Memory preflight (suite 1.6, BENCHMARK_SPEC §6.3, §6.4).
//
// A home GPU can be OOM-killed by a deep prefill or by several concurrent streams. Both sweeps run
// last, but a crash still costs the remaining sweep data, so each level/depth is estimated first and
// skipped (reason "vram") when the conservative estimate cannot fit. The estimate is deliberately
// pessimistic when the model evidence is incomplete: an unknown weight size is assumed to be half the
// usable memory and an unknown KV geometry uses a large per-token default. c=1 and the base perf items
// are never gated on an estimate: the model is already running there.
const (
	memSafety            = 0.90
	defaultKVBytesPerTok = 256 << 10 // 256 KiB/token: a conservative 30B-class KV cache
	concurrencyScratchGB = 0.5       // per stream
	depthScratchGB       = 1.0
	unknownCtxTokens     = 8192
)

// fitVerdict is one memory preflight result.
type fitVerdict struct {
	Known    bool    // false: no VRAM/RAM facts, so no estimate was possible
	OK       bool    // fits within the safety margin
	NeedGB   float64 // estimate for the tightest resource
	BudgetGB float64 // usable amount of that resource
	Resource string  // "VRAM" or "RAM"
	Detail   string
}

type memoryModel struct {
	weightsGB       float64
	kvBytesPerToken float64
	gpuFrac         float64
	usableVRAMGB    float64
	usableRAMGB     float64
	haveVRAM        bool
	haveRAM         bool
	notes           []string
}

// memoryModelFor derives the estimate inputs from the run's model/hardware/engine evidence.
func memoryModelFor(e *Env) memoryModel {
	m := memoryModel{kvBytesPerToken: defaultKVBytesPerTok, gpuFrac: 1}
	hw := e.Run.Hardware
	g := e.Run.Model.Evidence.GGUF
	if g != nil {
		m.weightsGB = float64(g.WeightBytes) / 1e9
		if g.KVBytesPerToken > 0 {
			m.kvBytesPerToken = float64(g.KVBytesPerToken)
		} else {
			m.notes = append(m.notes, "KV geometry unknown; assumed 256 KiB/token")
		}
	}
	if m.weightsGB <= 0 && g != nil && g.ParamsTotal > 0 {
		// No tensor byte total (a truncated header, or a non-GGUF format): 2 bytes/param is the
		// bf16/f16 upper bound and is conservative for a quantized file.
		m.weightsGB = float64(g.ParamsTotal) * 2 / 1e9
		m.notes = append(m.notes, "weight bytes unknown; assumed 2 bytes/param")
	}
	for _, x := range hw.GPUs {
		if x.VRAMGB > 0 {
			m.usableVRAMGB += x.VRAMGB * memSafety
		}
	}
	m.haveVRAM = m.usableVRAMGB > 0
	m.usableRAMGB = hw.RAM.TotalGB * memSafety
	m.haveRAM = m.usableRAMGB > 0

	if e.Run.Engine.GPULayersFrac != nil {
		f := *e.Run.Engine.GPULayersFrac
		if f < 0 {
			f = 0
		}
		if f > 1 {
			f = 1
		}
		m.gpuFrac = f
	} else if e.Run.Engine.Backend == "cpu" || !m.haveVRAM {
		m.gpuFrac = 0
	}
	if m.weightsGB <= 0 {
		// Nothing states the weight size. Assume half of the usable memory so the remaining half is
		// left for KV/scratch; this skips levels that are obviously too large instead of crashing.
		switch {
		case m.haveVRAM && m.gpuFrac > 0:
			m.weightsGB = 0.5 * m.usableVRAMGB
			m.notes = append(m.notes, "weight size unknown; assumed 50% of usable VRAM")
		case m.haveRAM:
			m.weightsGB = 0.5 * m.usableRAMGB
			m.notes = append(m.notes, "weight size unknown; assumed 50% of usable RAM")
		}
	}
	return m
}

// estimate compares the GPU and RAM needs (split by the offload fraction) and returns the tightest
// resource. A CPU-only or partially offloaded engine is checked against RAM as well.
func (m memoryModel) estimate(kvGB, scratchGB float64) fitVerdict {
	gpuNeed := (m.weightsGB + kvGB + scratchGB) * m.gpuFrac
	ramNeed := (m.weightsGB + kvGB + scratchGB) * (1 - m.gpuFrac)
	type cand struct {
		name, resource string
		need, budget   float64
	}
	var cs []cand
	if m.haveVRAM {
		cs = append(cs, cand{"gpu", "VRAM", gpuNeed, m.usableVRAMGB})
	}
	if m.haveRAM {
		cs = append(cs, cand{"ram", "RAM", ramNeed, m.usableRAMGB})
	}
	if len(cs) == 0 {
		return fitVerdict{Known: false, OK: true, Detail: "memory estimate unavailable"}
	}
	worst := cs[0]
	ok := true
	for _, c := range cs {
		if c.need > c.budget {
			ok = false
		}
		if c.need/c.budget > worst.need/worst.budget {
			worst = c
		}
	}
	detail := fmt.Sprintf("%s estimate %.1f GB vs %.1f GB free", worst.resource, worst.need, worst.budget)
	if len(m.notes) > 0 {
		detail += "; " + strings.Join(m.notes, "; ")
	}
	return fitVerdict{Known: true, OK: ok, NeedGB: worst.need, BudgetGB: worst.budget,
		Resource: worst.resource, Detail: detail}
}

// fitsConcurrency estimates one concurrency level: weights + c x kv_per_token x ctx + c x scratch.
// ctx is the engine's configured context (each stream may fill it). c=1 is handled by the caller and
// never gated on this estimate.
func (e *Env) fitsConcurrency(c int) fitVerdict {
	if e.AllowOvercommit {
		return fitVerdict{Known: true, OK: true, Detail: "overcommit allowed: engine may spill to system RAM"}
	}
	m := memoryModelFor(e)
	ctx := e.NCtx
	if ctx <= 0 {
		ctx = e.ModelMax
	}
	if ctx <= 0 {
		ctx = unknownCtxTokens
		m.notes = append(m.notes, "served context unknown; assumed 8k")
	}
	kvGB := float64(c) * m.kvBytesPerToken * float64(ctx) / 1e9
	return m.estimate(kvGB, float64(c)*concurrencyScratchGB)
}

// fitsDepth estimates one deep-context level: weights + kv_per_token x (depth+gen) + scratch.
func (e *Env) fitsDepth(depth, gen int) fitVerdict {
	if e.AllowOvercommit {
		return fitVerdict{Known: true, OK: true, Detail: "overcommit allowed: engine may spill to system RAM"}
	}
	m := memoryModelFor(e)
	kvGB := m.kvBytesPerToken * float64(depth+gen) / 1e9
	return m.estimate(kvGB, depthScratchGB)
}

// depthLabel renders a depth as "4k"/"256k" (or the raw token count when not a whole KiB).
func depthLabel(d int) string {
	if d == 0 {
		return "0"
	}
	if d%1024 == 0 {
		return fmt.Sprintf("%dk", d/1024)
	}
	return fmt.Sprintf("%d", d)
}

// fitLine is the one-line explanation printed when a level/depth is skipped.
func fitLine(what string, v fitVerdict) string {
	if !v.Known {
		return fmt.Sprintf("%s: skipped (memory estimate unavailable)", what)
	}
	return fmt.Sprintf("%s: skipped (%s)", what, v.Detail)
}
