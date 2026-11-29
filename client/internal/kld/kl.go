package kld

import (
	"math"
	"sort"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

const eps = 1e-12

// NormTok normalizes a token string for cross-engine comparison. The only rewrite is SentencePiece's
// "▁" (U+2581) to a space; everything else must match byte for byte.
func NormTok(s string) string { return strings.ReplaceAll(s, "▁", " ") }

// toProbs converts a logprob list into a token->probability map (duplicates after normalization are
// summed), the total mass, and the minimum probability. Mass above 1 (rounding) is rescaled to 1.
func toProbs(d []schema.TokenLogprob) (m map[string]float64, minP float64) {
	m = make(map[string]float64, len(d))
	for _, e := range d {
		m[NormTok(e.T)] += math.Exp(e.LP)
	}
	sum := 0.0
	minP = math.Inf(1)
	for _, p := range m {
		sum += p
	}
	if sum > 1 {
		for k, p := range m {
			m[k] = p / sum
		}
	}
	for _, p := range m {
		minP = math.Min(minP, p)
	}
	return m, minP
}

func mass(m map[string]float64) float64 {
	s := 0.0
	for _, p := range m {
		s += p
	}
	return s
}

// TruncKL is the truncated KL(ref || test) in nats over the union of the two top-k token sets plus
// one remainder bucket.
//
// Each side is a partial distribution: listed tokens with their probabilities and an unlisted
// remainder r = max(0, 1 - sum listed). Let U = union of both token sets. A token in U that one side
// does not list has unknown probability there, so it is given a share of that side's remainder:
//
//	floor = min(smallest listed prob on that side, r / m)    (m = number of U tokens that side lacks)
//
// and the side's leftover bucket is rest = r - m*floor (>= 0). Then
//
//	KL = sum_{i in U} p_i ln(p_i / q_i)  +  p_rest ln(p_rest / q_rest)
//
// with every q clamped to >= 1e-12 so nothing is log(0); terms with p = 0 contribute 0. Both sides
// sum to 1 over U + bucket, so the result is a true KL of the coarsened distributions (>= 0). It
// lower-bounds the full-vocabulary KL and shrinks as k grows. Result is clamped at 0.
func TruncKL(ref, test []schema.TokenLogprob) float64 {
	p, pMin := toProbs(ref)
	q, qMin := toProbs(test)
	remP := math.Max(0, 1-mass(p))
	remQ := math.Max(0, 1-mass(q))

	union := make(map[string]struct{}, len(p)+len(q))
	for k := range p {
		union[k] = struct{}{}
	}
	for k := range q {
		union[k] = struct{}{}
	}
	missP, missQ := 0, 0
	for k := range union {
		if _, ok := p[k]; !ok {
			missP++
		}
		if _, ok := q[k]; !ok {
			missQ++
		}
	}
	floorP, floorQ := 0.0, 0.0
	if missP > 0 {
		floorP = math.Min(pMin, remP/float64(missP))
	}
	if missQ > 0 {
		floorQ = math.Min(qMin, remQ/float64(missQ))
	}
	restP := math.Max(0, remP-float64(missP)*floorP)
	restQ := math.Max(0, remQ-float64(missQ)*floorQ)

	kl := 0.0
	term := func(pi, qi float64) {
		if pi <= 0 {
			return
		}
		kl += pi * math.Log(pi/math.Max(qi, eps))
	}
	for k := range union {
		pi, ok := p[k]
		if !ok {
			pi = floorP
		}
		qi, ok := q[k]
		if !ok {
			qi = floorQ
		}
		term(pi, qi)
	}
	term(restP, restQ)
	if kl < 0 || math.IsNaN(kl) {
		return 0
	}
	return kl
}

// sortedDesc returns a copy of d sorted by logprob descending (stable on ties).
func sortedDesc(d []schema.TokenLogprob) []schema.TokenLogprob {
	out := append([]schema.TokenLogprob(nil), d...)
	sort.SliceStable(out, func(i, j int) bool { return out[i].LP > out[j].LP })
	return out
}

// PositionScore is the per-position comparison of the test distribution with the reference.
type PositionScore struct {
	KLD       float64
	Top1      bool // test argmax == reference greedy token
	RefInTop5 bool // reference greedy token is within the test's 5 most likely tokens
}

// ScorePosition compares one position. refTok is the reference greedy token (pack piece/top-1).
func ScorePosition(refTop []TopEntry, refTok string, test []schema.TokenLogprob) PositionScore {
	ref := make([]schema.TokenLogprob, len(refTop))
	for i, e := range refTop {
		ref[i] = schema.TokenLogprob{T: e.T, LP: e.LP}
	}
	t := sortedDesc(test)
	ps := PositionScore{KLD: TruncKL(ref, t)}
	want := NormTok(refTok)
	for i, e := range t {
		if i >= 5 {
			break
		}
		if NormTok(e.T) == want {
			ps.RefInTop5 = true
			if i == 0 {
				ps.Top1 = true
			}
		}
	}
	return ps
}

// Percentile returns the nearest-rank percentile (0<q<=1) of xs.
func Percentile(xs []float64, q float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	i := int(math.Ceil(q*float64(len(s)))) - 1
	return s[max(0, min(len(s)-1, i))]
}
