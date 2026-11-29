package runner

import (
	"math"
	"sort"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/stats"
	"github.com/inferometer/inferometer/schema"
)

// Stats computes median/min/max/sample-stdev (BENCHMARK_SPEC §6.3). Returns nil for no values.
func Stats(vals []float64) *schema.Stat {
	n := len(vals)
	if n == 0 {
		return nil
	}
	s := append([]float64(nil), vals...)
	sort.Float64s(s)
	var sum float64
	for _, v := range s {
		sum += v
	}
	mean := sum / float64(n)
	var ss float64
	for _, v := range s {
		ss += (v - mean) * (v - mean)
	}
	sd := 0.0
	if n > 1 {
		sd = math.Sqrt(ss / float64(n-1))
	}
	return &schema.Stat{Median: Percentile(s, 0.5), Min: s[0], Max: s[n-1], Stdev: sd, N: n}
}

// Percentile of an ascending-sorted slice with linear interpolation.
func Percentile(sorted []float64, q float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return sorted[0]
	}
	pos := q * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	return sorted[lo] + (sorted[hi]-sorted[lo])*(pos-float64(lo))
}

func ms(d float64) float64 { return d * 1000 }

// MeasureOpts adjusts the per-request math.
type MeasureOpts struct {
	PromptFallback int // used when the engine reports no usage.prompt_tokens
	// For @depth tests without native timings: pp = PPNewTokens / (TTFT - PPBaselineMs).
	PPNewTokens  int
	PPBaselineMs float64
}

// completionTokens prefers usage, falls back to summed chunk tokens.
func completionTokens(r adapters.GenResult) int {
	if r.CompletionTokens > 0 {
		return r.CompletionTokens
	}
	n := 0
	for _, c := range r.Chunks {
		n += c.Tokens
	}
	return n
}

// ITL returns inter-token latencies in ms from chunk gaps. The first chunk is excluded (it is TTFT);
// a chunk carrying k tokens contributes k gaps of gap/k.
func ITL(chunks []adapters.ChunkMark) []float64 {
	var out []float64
	for i := 1; i < len(chunks); i++ {
		gap := chunks[i].At.Sub(chunks[i-1].At).Seconds() * 1000
		k := chunks[i].Tokens
		if k < 1 {
			k = 1
		}
		for j := 0; j < k; j++ {
			out = append(out, gap/float64(k))
		}
	}
	return out
}

// ChunkGaps returns the plain inter-chunk gaps in ms (what a user sees; BENCHMARK_SPEC §6.1, suite 1.3).
// A chunk carrying several tokens is still one gap here, unlike ITL.
func ChunkGaps(chunks []adapters.ChunkMark) []float64 {
	var out []float64
	for i := 1; i < len(chunks); i++ {
		out = append(out, chunks[i].At.Sub(chunks[i-1].At).Seconds()*1000)
	}
	return out
}

// Samples are the raw per-request gap samples behind a Rep. Percentiles over several requests are pooled from
// them and bootstrapped with one block per request (BENCHMARK_SPEC §6.6); they are not uploaded.
type Samples struct {
	ITL      []float64 // per-token gaps (ms)
	ChunkITL []float64 // inter-chunk gaps (ms)
}

// Measure derives one Rep from a GenResult (BENCHMARK_SPEC §6.1).
func Measure(r adapters.GenResult, o MeasureOpts) schema.Rep {
	rep, _ := MeasureSamples(r, o)
	return rep
}

// MeasureSamples is Measure plus the raw gap samples.
func MeasureSamples(r adapters.GenResult, o MeasureOpts) (schema.Rep, Samples) {
	nPrompt := r.PromptTokens
	if nPrompt <= 0 {
		nPrompt = o.PromptFallback
	}
	nGen := completionTokens(r)
	rep := schema.Rep{PromptTokens: nPrompt, GenTokens: nGen}
	if r.TFirst.IsZero() { // no content/reasoning delta (e.g. max_tokens 1): fall back to the final chunk
		r.TFirst = r.TLast
	}
	if r.TFirst.IsZero() || r.TFirst.Before(r.T0) {
		r.TFirst = r.T0
	}
	ttft := r.TFirst.Sub(r.T0).Seconds()
	rep.TTFTms = ms(ttft)
	last := r.TLast
	if last.IsZero() || last.Before(r.TFirst) {
		last = r.TFirst
	}
	rep.E2Ems = ms(last.Sub(r.T0).Seconds())
	if ttft > 0 {
		rep.PPClient = float64(nPrompt) / ttft
		if o.PPNewTokens > 0 {
			if eff := ttft - o.PPBaselineMs/1000; eff > 0.1*ttft {
				rep.PPClient = float64(o.PPNewTokens) / eff
			}
		}
	}
	if dt := last.Sub(r.TFirst).Seconds(); nGen > 1 && dt > 0 {
		rep.TGClient = float64(nGen-1) / dt
	}
	var smp Samples
	if gaps := ITL(r.Chunks); len(gaps) > 0 {
		smp.ITL = append([]float64(nil), gaps...)
		sort.Float64s(gaps)
		rep.ITLp50ms = Percentile(gaps, 0.5)
		rep.ITLp99ms = Percentile(gaps, 0.99)
	}
	if cg := ChunkGaps(r.Chunks); len(cg) > 0 {
		smp.ChunkITL = append([]float64(nil), cg...)
		sort.Float64s(cg)
		p50, p99 := Percentile(cg, 0.5), Percentile(cg, 0.99)
		rep.ITLChunkP50ms, rep.ITLChunkP99ms = &p50, &p99
	}
	if r.CachedTokens != nil {
		c := *r.CachedTokens
		rep.CachedTokens = &c
	}
	if n := r.Native; n != nil {
		pp, tg := n.PPTokPerSec, n.TGTokPerSec
		if pp <= 0 && n.PromptMs > 0 && n.PromptTokens > 0 {
			pp = float64(n.PromptTokens) / n.PromptMs * 1000
		}
		if tg <= 0 && n.GenMs > 0 && n.GenTokens > 0 {
			tg = float64(n.GenTokens) / n.GenMs * 1000
		}
		if pp > 0 {
			rep.PPNative = &pp
		}
		if tg > 0 {
			rep.TGNative = &tg
		}
	}
	return rep, smp
}

// Reported returns the reported pp and tg of a rep: native when available, else client.
func Reported(r schema.Rep) (pp, tg float64) {
	pp, tg = r.PPClient, r.TGClient
	if r.PPNative != nil {
		pp = *r.PPNative
	}
	if r.TGNative != nil {
		tg = *r.TGNative
	}
	return
}

// Aggregate builds a PerfResult from reps. wantPP/wantTG select which stats are populated.
func Aggregate(test string, depth, conc int, reps []schema.Rep, wantPP, wantTG bool) schema.PerfResult {
	return AggregateSamples(test, depth, conc, reps, nil, wantPP, wantTG)
}

// bootstrapSeed derives the per-metric bootstrap seed so repeated aggregation of the same data is reproducible.
func bootstrapSeed(test string, salt uint64) uint64 {
	h := uint64(stats.DefaultSeed) ^ salt
	for _, c := range []byte(test) {
		h = h*1099511628211 + uint64(c)
	}
	return h
}

// pctl converts a bootstrap estimate to the schema form.
func pctl(e stats.Estimate) *schema.Pctl {
	p := &schema.Pctl{Value: e.Value, Valid: e.Valid, N: e.N}
	if e.HasCI {
		lo, hi := e.Lo, e.Hi
		p.CILo, p.CIHi = &lo, &hi
	}
	return p
}

// AggregateSamples is Aggregate plus the suite 1.3 validity fields: pooled ITL percentiles with block-bootstrap
// CIs (one block per request; samples[i] belongs to reps[i], nil or short = no ITL percentiles), the cache-hit
// verdict, and the repeatability verdict of the test's primary rate. ignore_eos_honored needs the requested
// token count and is set by the caller (annotateRequested).
func AggregateSamples(test string, depth, conc int, reps []schema.Rep, samples []Samples, wantPP, wantTG bool) schema.PerfResult {
	pr := schema.PerfResult{Test: test, Depth: depth, Concurrency: conc, Reps: reps, TimingSource: "client"}
	if reps == nil {
		pr.Reps = []schema.Rep{}
	}
	var pps, tgs, ttfts, p50s, p99s []float64
	allNativePP, allNativeTG := len(reps) > 0, len(reps) > 0
	for _, r := range reps {
		pp, tg := Reported(r)
		pps = append(pps, pp)
		tgs = append(tgs, tg)
		ttfts = append(ttfts, r.TTFTms)
		if r.ITLp50ms > 0 {
			p50s = append(p50s, r.ITLp50ms)
			p99s = append(p99s, r.ITLp99ms)
		}
		allNativePP = allNativePP && r.PPNative != nil
		allNativeTG = allNativeTG && r.TGNative != nil
		pr.PromptTokens, pr.GenTokens = r.PromptTokens, r.GenTokens
	}
	pr.TTFTms = Stats(ttfts)
	if wantPP {
		pr.PP = Stats(pps)
		if allNativePP {
			pr.TimingSource = "native"
		}
	}
	if wantTG {
		pr.TG = Stats(tgs)
		if wantPP {
			if !allNativeTG {
				pr.TimingSource = "client"
			}
		} else if allNativeTG {
			pr.TimingSource = "native"
		}
		if len(p50s) > 0 {
			sort.Float64s(p50s)
			sort.Float64s(p99s)
			a, b := Percentile(p50s, 0.5), Percentile(p99s, 0.5)
			pr.ITLp50ms, pr.ITLp99ms = &a, &b
		}
		if len(samples) == len(reps) && len(samples) > 0 {
			var itl, chunk [][]float64
			for _, s := range samples {
				itl, chunk = append(itl, s.ITL), append(chunk, s.ChunkITL)
			}
			if e := stats.BlockBootstrap(itl, 0.5, 0, bootstrapSeed(test, 1)); e.N > 0 {
				pr.ITLp50 = pctl(e)
				pr.ITLp99 = pctl(stats.BlockBootstrap(itl, 0.99, 0, bootstrapSeed(test, 2)))
			}
			if e := stats.BlockBootstrap(chunk, 0.5, 0, bootstrapSeed(test, 3)); e.N > 0 {
				pr.ITLChunkP50 = pctl(e)
				pr.ITLChunkP99 = pctl(stats.BlockBootstrap(chunk, 0.99, 0, bootstrapSeed(test, 4)))
			}
		}
	}
	annotateCache(&pr, reps)
	primary := pps
	if !wantPP {
		primary = tgs
	}
	if _, cv, ok := stats.CV(primary); ok {
		pr.CV, pr.Repeatability = &cv, stats.Verdict(cv)
	}
	return pr
}

// cacheHitFraction is the share of the prompt that may come from a cache before the test is a cache hit.
const cacheHitFraction = 0.05

// annotateCache sets cached_tokens / cache_hit from the reps that reported cached tokens (BENCHMARK_SPEC §5).
// Engines that report nothing leave both absent ("unverified").
func annotateCache(pr *schema.PerfResult, reps []schema.Rep) {
	var cached, prompts []float64
	for _, r := range reps {
		if r.CachedTokens != nil {
			cached = append(cached, float64(*r.CachedTokens))
			prompts = append(prompts, float64(r.PromptTokens))
		}
	}
	if len(cached) == 0 {
		return
	}
	sort.Float64s(cached)
	sort.Float64s(prompts)
	mc, mp := Percentile(cached, 0.5), Percentile(prompts, 0.5)
	n := int(math.Round(mc))
	hit := mp > 0 && mc > cacheHitFraction*mp
	pr.CachedTokens, pr.CacheHit = &n, &hit
}

// annotateRequested sets ignore_eos_honored: the fraction of reps that generated at least the requested number
// of tokens (BENCHMARK_SPEC §5). Skipped when nothing was requested or there are no reps.
func annotateRequested(pr *schema.PerfResult, reps []schema.Rep, requested int) {
	if requested < 1 || len(reps) == 0 {
		return
	}
	n := 0
	for _, r := range reps {
		if r.GenTokens >= requested {
			n++
		}
	}
	f := float64(n) / float64(len(reps))
	pr.IgnoreEOSHonored = &f
}
