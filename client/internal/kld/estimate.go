package kld

import (
	"math"
	"math/rand/v2"
	"sort"
)

// Text-only estimate of KLD from greedy-probe flips (BENCHMARK_SPEC §7.2b).
//
// Noise model: the engine's logits equal the reference logits plus iid N(0, sigma^2) noise on each of the
// reference's top-20 tokens and on one lumped "remainder" token (logit = ln remainder mass). A probe at
// position i "flips" when the noisy argmax is not the reference greedy token. For one sigma, per position:
//
//	P_i(sigma)  = P(noisy argmax != ref argmax)             (Monte Carlo, common random numbers)
//	K_i(sigma)  = E[ KL(softmax(z) || softmax(z + sigma*eps)) ]
//	            = E[ lse(z + sigma*eps) - sigma * sum_k p_k eps_k ]      (z are log-probs, so sum p_k z_k cancels)
//
// sigma is fit by maximum likelihood on the observed flips (Bernoulli with P_i(sigma)), refined by a parabola
// through the log-likelihood on a log-spaced grid; the estimate is the mean of K_i at the fitted sigma. The CI is
// a bootstrap over prompts (positions of one prompt are correlated) that refits sigma on every resample. All
// randomness is seeded, so results are reproducible. This is an ESTIMATE under a Gaussian-noise assumption
// (see the validation note in estimate_test.go); it is labelled as such everywhere it is reported.

const (
	gridN      = 40
	gridMin    = 0.005
	gridMax    = 3.0
	mcDraws    = 96
	bootstraps = 200
)

// ProbeObs is one greedy probe: the reference top-k at the position and whether the engine's greedy token flipped.
type ProbeObs struct {
	Prompt int // prompt index, for the bootstrap
	Top    []TopEntry
	Flip   bool
}

// Estimate is the fitted result.
type Estimate struct {
	Sigma    float64
	KLD      float64
	CI       [2]float64
	P99      float64 // p99 over positions of the expected KL at the fitted sigma
	Flips, N int
	FlipRate float64
}

func gridSigma(g int) float64 {
	return gridMin * math.Pow(gridMax/gridMin, float64(g)/float64(gridN-1))
}

// tables computes P[i][g] and K[i][g] for one position.
func positionTables(top []TopEntry, rng *rand.Rand) (P, K [gridN]float64) {
	z := make([]float64, 0, len(top)+1)
	sum := 0.0
	for _, e := range top {
		z = append(z, e.LP)
		sum += math.Exp(e.LP)
	}
	if rem := 1 - sum; rem > 1e-4 {
		z = append(z, math.Log(rem))
	}
	n := len(z)
	p := make([]float64, n)
	arg := 0
	for k := range z {
		p[k] = math.Exp(z[k])
		if z[k] > z[arg] {
			arg = k
		}
	}
	eps := make([]float64, mcDraws*n)
	for i := range eps {
		eps[i] = rng.NormFloat64()
	}
	x := make([]float64, n)
	for g := 0; g < gridN; g++ {
		s := gridSigma(g)
		flips := 0
		kl := 0.0
		for d := 0; d < mcDraws; d++ {
			e := eps[d*n : (d+1)*n]
			mx, am := math.Inf(-1), 0
			dot := 0.0
			for k := range z {
				x[k] = z[k] + s*e[k]
				dot += p[k] * e[k]
				if x[k] > mx {
					mx, am = x[k], k
				}
			}
			if am != arg {
				flips++
			}
			se := 0.0
			for k := range x {
				se += math.Exp(x[k] - mx)
			}
			kl += mx + math.Log(se) - s*dot
		}
		P[g] = float64(flips) / mcDraws
		K[g] = math.Max(kl/mcDraws, 1e-12)
	}
	return
}

type group struct {
	ll  [gridN]float64 // summed log-likelihood
	kl  [gridN]float64 // summed K
	n   int
	flp int
}

// fit picks sigma by ML over the summed groups and returns (sigma, mean KLD, grid index).
func fit(gs []*group) (sigma, kld float64, g0 int) {
	var ll, kl [gridN]float64
	n := 0
	for _, g := range gs {
		n += g.n
		for i := 0; i < gridN; i++ {
			ll[i] += g.ll[i]
			kl[i] += g.kl[i]
		}
	}
	if n == 0 {
		return 0, 0, 0
	}
	best := 0
	for i := 1; i < gridN; i++ {
		if ll[i] > ll[best] {
			best = i
		}
	}
	delta := 0.0
	if best > 0 && best < gridN-1 {
		a, b, c := ll[best-1], ll[best], ll[best+1]
		if den := a - 2*b + c; den < 0 {
			delta = math.Max(-0.5, math.Min(0.5, 0.5*(a-c)/den))
		}
	}
	ratio := math.Pow(gridMax/gridMin, 1/float64(gridN-1))
	sigma = gridSigma(best) * math.Pow(ratio, delta)
	nb := best
	if delta > 0 && best < gridN-1 {
		nb = best + 1
	} else if delta < 0 && best > 0 {
		nb = best - 1
	}
	lk0, lk1 := math.Log(kl[best]/float64(n)), math.Log(kl[nb]/float64(n))
	kld = math.Exp(lk0 + (lk1-lk0)*math.Abs(delta))
	return sigma, kld, best
}

// EstimateKLD fits the noise model to the probe outcomes.
func EstimateKLD(obs []ProbeObs, seed uint64) Estimate {
	est := Estimate{N: len(obs)}
	if len(obs) == 0 {
		return est
	}
	byPrompt := map[int]*group{}
	var order []int
	perPos := make([][gridN]float64, len(obs))
	for i, o := range obs {
		rng := rand.New(rand.NewPCG(seed, uint64(i)+1))
		P, K := positionTables(o.Top, rng)
		perPos[i] = K
		g := byPrompt[o.Prompt]
		if g == nil {
			g = &group{}
			byPrompt[o.Prompt] = g
			order = append(order, o.Prompt)
		}
		g.n++
		for j := 0; j < gridN; j++ {
			pj := math.Min(math.Max(P[j], 1e-4), 1-1e-4)
			if o.Flip {
				g.ll[j] += math.Log(pj)
			} else {
				g.ll[j] += math.Log(1 - pj)
			}
			g.kl[j] += K[j]
		}
		if o.Flip {
			g.flp++
			est.Flips++
		}
	}
	sort.Ints(order)
	all := make([]*group, len(order))
	for i, id := range order {
		all[i] = byPrompt[id]
	}
	var best int
	est.Sigma, est.KLD, best = fit(all)
	est.FlipRate = float64(est.Flips) / float64(est.N)
	col := make([]float64, len(obs))
	for i := range obs {
		col[i] = perPos[i][best]
	}
	est.P99 = Percentile(col, 0.99)

	rng := rand.New(rand.NewPCG(seed^0x9e3779b97f4a7c15, 7))
	bs := make([]float64, 0, bootstraps)
	for b := 0; b < bootstraps; b++ {
		pick := make([]*group, len(all))
		for i := range pick {
			pick[i] = all[rng.IntN(len(all))]
		}
		_, k, _ := fit(pick)
		bs = append(bs, k)
	}
	sort.Float64s(bs)
	lo, hi := bs[int(0.025*float64(len(bs)))], bs[int(0.975*float64(len(bs)))-1]
	lo, hi = clampCIToMean(lo, hi, est.KLD)
	est.CI = [2]float64{lo, hi}
	return est
}

// clampCIToMean widens a bootstrap interval to include the point estimate. A percentile interval can,
// very rarely, exclude its own full-sample mean because each resample refits sigma; the schema requires
// 0 <= lo <= mean <= hi and a tiny exclusion is not a reason to discard an otherwise valid run.
func clampCIToMean(lo, hi, mean float64) (float64, float64) {
	if lo > mean {
		lo = mean
	}
	if hi < mean {
		hi = mean
	}
	if lo < 0 {
		lo = 0
	}
	if hi < 0 {
		hi = 0
	}
	return lo, hi
}
