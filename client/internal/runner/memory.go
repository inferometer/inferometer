package runner

import (
	"fmt"
	"slices"
	"strings"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/gguf"
	"github.com/inferometer/inferometer/schema"
)

// Memory preflight (suite 1.6, BENCHMARK_SPEC §6.3, §6.4).
//
// The estimate is only for what the engine does not say. A served context is memory the engine already holds, so
// a depth inside it is never skipped on an estimate, and neither is a level within the engine's own slots
// (suite 2.0).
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
	slidingBatchTokens   = 512 // a sliding-window cache holds the window plus one micro-batch
)

// kvTypeFactor is the KV cache size relative to f16, from the launch flags. Keys and values are assumed to have
// equal width. Unknown types count as f16.
func kvTypeFactor(flags, extra map[string]any) float64 {
	bytes := func(v any) float64 {
		s := strings.ToLower(strings.TrimSpace(fmt.Sprint(v)))
		switch s {
		case "int8", "q8", "8", "fp8", "fp8_e4m3":
			return 1
		}
		return gguf.KVTypeBytes(s)
	}
	for _, m := range []map[string]any{flags, extra} {
		k, okK := m["kv_cache_type_k"]
		v, okV := m["kv_cache_type_v"]
		if okK || okV {
			bk, bv := 2.0, 2.0
			if okK {
				bk = bytes(k)
			}
			if okV {
				bv = bytes(v)
			}
			return (bk + bv) / 4
		}
		for _, key := range []string{"kv_cache_type", "kv_cache_dtype", "kv"} {
			if v, ok := m[key]; ok {
				return bytes(v) / 2
			}
		}
		if v, ok := m["kv_cache_quant"]; ok { // koboldcpp --quantkv: 0 f16, 1 q8, 2 q4
			switch fmt.Sprint(v) {
			case "1":
				return gguf.KVTypeBytes("q8_0") / 2
			case "2":
				return gguf.KVTypeBytes("q4_0") / 2
			}
		}
	}
	return 1
}

// preallocatesKV reports engines that reserve one KV pool for all streams at startup, so more streams never
// allocate more memory: they queue.
func preallocatesKV(engine string) bool {
	switch strings.ToLower(engine) {
	case "vllm", "merlin", "sglang":
		return true
	}
	return false
}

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
	kvBytesPerToken float64 // all layers with a KV cache, at the engine's KV type
	kvSliding       float64 // the part of it in sliding-window layers
	kvWindow        int     // where that part stops growing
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
	}
	if g != nil && g.KVBytesPerToken > 0 {
		f := kvTypeFactor(e.Run.Engine.Flags, e.Run.Engine.FlagsExtra)
		m.kvBytesPerToken = float64(g.KVBytesPerToken) * f
		m.kvSliding, m.kvWindow = float64(g.KVSlidingBytesPerToken)*f, g.KVSlidingWindow
	} else {
		m.notes = append(m.notes, "KV geometry unknown; assumed 256 KiB/token")
	}
	if m.weightsGB <= 0 && g != nil && g.ParamsTotal > 0 {
		// No tensor byte total (a truncated header, or a non-GGUF format): 2 bytes/param is the
		// bf16/f16 upper bound and is conservative for a quantized file.
		m.weightsGB = float64(g.ParamsTotal) * 2 / 1e9
		m.notes = append(m.notes, "weight bytes unknown; assumed 2 bytes/param")
	}
	for i, x := range hw.GPUs {
		// A card that --gpus leaves out has no memory for this engine.
		if used := e.Run.Engine.GPUsUsed; len(used) > 0 && !slices.Contains(used, i) {
			continue
		}
		if x.VRAMGB > 0 {
			m.usableVRAMGB += x.VRAMGB * memSafety
		}
	}
	m.haveVRAM = m.usableVRAMGB > 0
	m.usableRAMGB = hw.RAM.TotalGB * memSafety
	m.haveRAM = m.usableRAMGB > 0

	frac := e.Run.Engine.GPULayersFrac
	if frac == nil {
		frac = adapters.GPULayersFrac(e.Run.Engine.Name, e.Run.Engine.Backend, e.Run.Engine.Flags, e.Run.Engine.FlagsExtra, g)
	}
	if frac != nil {
		f := *frac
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

// kvGB is the KV cache of one context of n tokens.
func (m memoryModel) kvGB(n int) float64 {
	b := (m.kvBytesPerToken - m.kvSliding) * float64(n)
	if m.kvSliding > 0 {
		b += m.kvSliding * float64(min(n, m.kvWindow+slidingBatchTokens))
	}
	return b / 1e9
}

// LaunchFit estimates whether a GGUF model with a context of ctx tokens sits entirely in the VRAM of gpus:
// weights + f16 KV + compute buffers (which grow with the context) + the 1 GiB per card that llama.cpp's -fit
// keeps free. ok is false when the KV geometry, the weights or the VRAM are unknown.
func LaunchFit(g *schema.GGUFInfo, weightBytes int64, gpus []schema.GPU, ctx int) (needGB, budgetGB float64, ok bool) {
	n := 0
	for _, x := range gpus {
		if x.VRAMGB > 0 {
			budgetGB += x.VRAMGB * memSafety
			n++
		}
	}
	if g == nil || g.KVBytesPerToken <= 0 || weightBytes <= 0 || n == 0 {
		return 0, budgetGB, false
	}
	m := memoryModel{kvBytesPerToken: float64(g.KVBytesPerToken), kvSliding: float64(g.KVSlidingBytesPerToken), kvWindow: g.KVSlidingWindow}
	const fitMarginGB, maskBytesPerToken = 1.1, 512 * 4 // attention mask: one f32 per context token and micro-batch row
	needGB = float64(weightBytes)/1e9 + m.kvGB(ctx) + depthScratchGB + float64(ctx)*maskBytesPerToken/1e9 + float64(n)*fitMarginGB
	return needGB, budgetGB, needGB <= budgetGB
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
	detail := fmt.Sprintf("%s estimate %.1f GB vs %.1f GB usable", worst.resource, worst.need, worst.budget)
	if len(m.notes) > 0 {
		detail += "; " + strings.Join(m.notes, "; ")
	}
	return fitVerdict{Known: true, OK: ok, NeedGB: worst.need, BudgetGB: worst.budget,
		Resource: worst.resource, Detail: detail}
}

// fitsConcurrency estimates one concurrency level: weights + c x kv_per_token x ctx + c x scratch.
// ctx is the engine's configured context (each stream may fill it). The caller uses it only when the engine does
// not report its slots; c=1 is never gated on it.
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
	return m.estimate(float64(c)*m.kvGB(ctx), float64(c)*concurrencyScratchGB)
}

// fitsDepth estimates one deep-context level: weights + kv_per_token x (depth+gen) + scratch.
func (e *Env) fitsDepth(depth, gen int) fitVerdict {
	if e.AllowOvercommit {
		return fitVerdict{Known: true, OK: true, Detail: "overcommit allowed: engine may spill to system RAM"}
	}
	m := memoryModelFor(e)
	return m.estimate(m.kvGB(depth+gen), depthScratchGB)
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
