// Package stats holds the small pure statistics of BENCHMARK_SPEC §6.6 (suite 1.3): percentile validity,
// seeded block-bootstrap confidence intervals, and the coefficient-of-variation repeatability verdict.
// Standard library only; every function is deterministic for a given input and seed.
package stats

import (
	"math"
	"math/rand/v2"
	"sort"
)

// MinBeyond is the number of samples that must lie beyond a percentile for it to be a point value.
const MinBeyond = 10

// Bootstrap defaults.
const (
	DefaultIters = 1000
	DefaultSeed  = 0x1f3c5a7e9b2d4c68
)

// Quantile returns the q-quantile (0..1) of an ascending-sorted slice with linear interpolation.
// It returns 0 for an empty slice.
func Quantile(sorted []float64, q float64) float64 {
	n := len(sorted)
	switch n {
	case 0:
		return 0
	case 1:
		return sorted[0]
	}
	q = math.Min(math.Max(q, 0), 1)
	pos := q * float64(n-1)
	lo, hi := int(math.Floor(pos)), int(math.Ceil(pos))
	return sorted[lo] + (sorted[hi]-sorted[lo])*(pos-float64(lo))
}

// Valid reports whether at least MinBeyond of n samples lie beyond the q-quantile, on the thinner side
// (p50 needs n >= 20, p99 needs n >= 1000).
func Valid(n int, q float64) bool {
	thin := math.Min(q, 1-q)
	return float64(n)*thin >= MinBeyond-1e-9
}

// Estimate is a percentile with its validity and optional 95% bootstrap interval.
type Estimate struct {
	Value  float64
	Valid  bool
	N      int
	Lo, Hi float64
	HasCI  bool // false when fewer than 2 blocks were available to resample
}

// Pooled flattens blocks (one block per request) into one sorted sample.
func pooled(blocks [][]float64) []float64 {
	n := 0
	for _, b := range blocks {
		n += len(b)
	}
	out := make([]float64, 0, n)
	for _, b := range blocks {
		out = append(out, b...)
	}
	sort.Float64s(out)
	return out
}

// BlockBootstrap estimates the q-quantile of the pooled samples with a 95% percentile-bootstrap interval that
// resamples whole blocks (requests) with replacement, because samples inside one block are correlated.
// Empty blocks are ignored. iters <= 0 uses DefaultIters. The same (blocks, q, iters, seed) always gives the same result.
func BlockBootstrap(blocks [][]float64, q float64, iters int, seed uint64) Estimate {
	var bl [][]float64
	for _, b := range blocks {
		if len(b) > 0 {
			bl = append(bl, b)
		}
	}
	all := pooled(bl)
	e := Estimate{Value: Quantile(all, q), N: len(all)}
	e.Valid = Valid(e.N, q)
	if len(bl) < 2 {
		return e
	}
	if iters <= 0 {
		iters = DefaultIters
	}
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	est := make([]float64, iters)
	var buf []float64
	for i := range est {
		buf = buf[:0]
		for range bl {
			buf = append(buf, bl[rng.IntN(len(bl))]...)
		}
		sort.Float64s(buf)
		est[i] = Quantile(buf, q)
	}
	sort.Float64s(est)
	e.Lo, e.Hi, e.HasCI = Quantile(est, 0.025), Quantile(est, 0.975), true
	return e
}

// Bootstrap is BlockBootstrap with every sample its own block (independent samples).
func Bootstrap(samples []float64, q float64, iters int, seed uint64) Estimate {
	blocks := make([][]float64, len(samples))
	for i := range samples {
		blocks[i] = samples[i : i+1]
	}
	return BlockBootstrap(blocks, q, iters, seed)
}

// Repeatability verdicts (BENCHMARK_SPEC §6.6).
const (
	Stable   = "stable"
	Noisy    = "noisy"
	Unstable = "unstable"
)

// Verdict maps a coefficient of variation to its band: <= 5% stable, <= 10% noisy, above unstable.
func Verdict(cv float64) string {
	switch {
	case cv <= 0.05:
		return Stable
	case cv <= 0.10:
		return Noisy
	}
	return Unstable
}

// CV returns the sample standard deviation and the coefficient of variation (stdev/mean) of vals.
// ok is false with fewer than 2 values or a non-positive mean: a single rep has no spread, never 0.
func CV(vals []float64) (stdev, cv float64, ok bool) {
	n := len(vals)
	if n < 2 {
		return 0, 0, false
	}
	var sum float64
	for _, v := range vals {
		sum += v
	}
	mean := sum / float64(n)
	var ss float64
	for _, v := range vals {
		ss += (v - mean) * (v - mean)
	}
	stdev = math.Sqrt(ss / float64(n-1))
	if mean <= 0 {
		return stdev, 0, false
	}
	return stdev, stdev / mean, true
}
