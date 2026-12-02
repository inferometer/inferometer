package kld

import (
	"context"
	"fmt"
	"hash/fnv"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

// probePack builds a synthetic pack: 12 prompts x 100 positions, 20 listed tokens + a remainder bucket,
// with small top-1/top-2 margins (uniform 0..0.3 nats) so that flips are observable at small sigma.
func probePack() *Pack {
	rng := rand.New(rand.NewPCG(5, 6))
	p := &Pack{FormatVersion: 1, Pack: "probe@1"}
	for pi := 1; pi <= 12; pi++ {
		pp := PackPrompt{ID: fmt.Sprintf("o%02d", pi)}
		for i := 0; i < 100; i++ {
			piece := fmt.Sprintf("w%d_", i)
			logits := make([]float64, 21)
			logits[0] = 0
			logits[1] = -0.3 * rng.Float64()
			for k := 2; k < 20; k++ {
				logits[k] = -1 - 4*rng.Float64()
			}
			logits[20] = -3 - 2*rng.Float64() // remainder bucket
			lse := 0.0
			for _, l := range logits {
				lse += math.Exp(l)
			}
			lse = math.Log(lse)
			top := make([]TopEntry, 20)
			for k := 0; k < 20; k++ {
				name := fmt.Sprintf("t%d", k)
				if k == 0 {
					name = piece
				}
				top[k] = TopEntry{name, logits[k] - lse}
			}
			pp.Text += piece
			pp.Positions = append(pp.Positions, PackPos{ID: i, T: piece, Top: top})
		}
		p.Prompts = append(p.Prompts, pp)
	}
	return p
}

// noisyEngine answers max_tokens=1 greedy probes from the pack distribution perturbed by N(0, sigma^2)
// logit noise on the 20 listed tokens and the remainder bucket (fresh noise per probe), and records the
// true KL(ref || test) of each perturbed distribution (via TruncKL, an independent code path).
type noisyEngine struct {
	fake
	sigma  float64
	trueKL []float64
}

func (n *noisyEngine) Complete(_ context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	h := fnv.New64a()
	h.Write([]byte(req.Prompt))
	rng := rand.New(rand.NewPCG(h.Sum64(), 99))
	for pi := range n.pack.Prompts {
		pp := &n.pack.Prompts[pi]
		op, _ := oracleRaw(pp.ID)
		if !strings.HasPrefix(req.Prompt, op) {
			continue
		}
		rest := req.Prompt[len(op):]
		acc := ""
		for i := range pp.Positions {
			if acc == rest {
				return n.answer(pp.Positions[i].Top, rng), nil
			}
			acc += pp.Positions[i].T
		}
	}
	return adapters.GenResult{}, nil
}

func (n *noisyEngine) answer(top []TopEntry, rng *rand.Rand) adapters.GenResult {
	z := make([]float64, 0, 21)
	sum := 0.0
	for _, e := range top {
		z = append(z, e.LP)
		sum += math.Exp(e.LP)
	}
	z = append(z, math.Log(1-sum))
	x := make([]float64, len(z))
	lse, best := 0.0, 0
	for k := range z {
		x[k] = z[k] + n.sigma*rng.NormFloat64()
		lse += math.Exp(x[k])
		if x[k] > x[best] {
			best = k
		}
	}
	lse = math.Log(lse)
	ref := make([]schema.TokenLogprob, 20)
	tst := make([]schema.TokenLogprob, 20)
	for k := 0; k < 20; k++ {
		ref[k] = schema.TokenLogprob{T: top[k].T, LP: top[k].LP}
		tst[k] = schema.TokenLogprob{T: top[k].T, LP: x[k] - lse}
	}
	n.trueKL = append(n.trueKL, TruncKL(ref, tst))
	tok := "<rest>"
	if best < 20 {
		tok = top[best].T
	}
	return adapters.GenResult{Text: tok}
}

// Validation of the estimator against known noise (synthetic pack above, 1200 probes per run):
//
//	sigma  true KLD   estimated  95% CI               top-1    rel.err
//	 0.05  0.00102    0.00092    [0.00070, 0.00106]   0.909    9.5%
//	 0.20  0.01626    0.01673    [0.01382, 0.02417]   0.694    2.9%
//	 0.50  0.10087    0.10362    [0.08675, 0.12438]   0.568    2.7%
//
// Run with -v to print the table. The noise model used to generate the engine's answers is the same
// family the estimator assumes, so this validates the fit, the flip->sigma->KLD mapping and the
// bootstrap, not the realism of Gaussian logit noise (calibration against engines that expose logprobs
// is future work, SPEC §7.2b).
func TestGreedyProbeEstimateTracksTrueKLD(t *testing.T) {
	for _, sigma := range []float64{0.05, 0.2, 0.5} {
		pack := probePack()
		eng := &noisyEngine{fake: fake{pack: pack, caps: adapters.Caps{RawCompletions: true}}, sigma: sigma}
		r, err := Score(context.Background(), eng, pack, Options{ProbeSteps: 100})
		if err != nil || r.Unsupported != "" {
			t.Fatal(err, r.Unsupported)
		}
		ref := r.Ref
		if !ref.Estimated || ref.Method != MethodGreedyProbe || ref.PositionsScored != 1200 {
			t.Fatalf("%+v", ref)
		}
		trueKLD := 0.0
		for _, k := range eng.trueKL {
			trueKLD += k
		}
		trueKLD /= float64(len(eng.trueKL))
		rel := math.Abs(ref.KLDMean-trueKLD) / trueKLD
		t.Logf("sigma=%.2f true=%.5f est=%.5f ci=[%.5f,%.5f] top1=%.3f rel.err=%.1f%%", sigma, trueKLD, ref.KLDMean, ref.KLDCI[0], ref.KLDCI[1], ref.Top1Agree, 100*rel)
		if rel > 0.30 {
			t.Errorf("sigma %.2f: estimate %.5f vs true %.5f (%.0f%% off)", sigma, ref.KLDMean, trueKLD, 100*rel)
		}
		if !(ref.KLDCI[0] <= ref.KLDMean && ref.KLDMean <= ref.KLDCI[1]) {
			t.Errorf("CI %v does not bracket the point estimate %.5f", ref.KLDCI, ref.KLDMean)
		}
		if !(ref.KLDCI[0] <= ref.KLDMean*1.2 && ref.KLDCI[1] >= ref.KLDMean*0.8) {
			t.Errorf("CI %v is too narrow around %.5f", ref.KLDCI, ref.KLDMean)
		}
	}
}

// A percentile bootstrap can in principle exclude its own point estimate; the client clamps it instead
// of letting schema validation reject the whole run.
func TestClampCIToMean(t *testing.T) {
	cases := []struct{ lo, hi, mean, wantLo, wantHi float64 }{
		{0.04, 0.06, 0.05, 0.04, 0.06},
		{0.06, 0.08, 0.05, 0.05, 0.08}, // entire interval above the mean
		{0.01, 0.04, 0.05, 0.01, 0.05}, // entire interval below the mean
		{-0.01, 0.02, 0.01, 0, 0.02},   // clamp the lower bound non-negative too
	}
	for _, c := range cases {
		lo, hi := clampCIToMean(c.lo, c.hi, c.mean)
		if lo != c.wantLo || hi != c.wantHi {
			t.Errorf("clampCIToMean(%v,%v,%v) = [%v,%v], want [%v,%v]", c.lo, c.hi, c.mean, lo, hi, c.wantLo, c.wantHi)
		}
	}
}

func TestGreedyProbeNoFlipsIsTiny(t *testing.T) {
	pack := probePack()
	eng := &noisyEngine{fake: fake{pack: pack, caps: adapters.Caps{RawCompletions: true}}, sigma: 0}
	r, err := Score(context.Background(), eng, pack, Options{ProbeSteps: 20})
	if err != nil || r.Ref.Top1Agree != 1 || r.Ref.KLDMean > 1e-3 {
		t.Fatalf("%v %+v", err, r.Ref)
	}
}

func TestCompareProbe(t *testing.T) {
	for _, c := range []struct {
		got, ref      string
		agree, scored bool
	}{
		{" the", " the", true, true}, {"▁the", " the", true, true}, {" a", " the", false, true},
		{" th", " the", false, false}, {"", " the", false, false}, {" them", " the", false, false},
	} {
		a, ok := compareProbe(c.got, c.ref)
		if a != c.agree || ok != c.scored {
			t.Errorf("%q vs %q: %v %v", c.got, c.ref, a, ok)
		}
	}
}

func TestProbePrefillPathAndUnsupported(t *testing.T) {
	pack := probePack()
	var seen adapters.GenRequest
	eng := &prefillEngine{noisyEngine: noisyEngine{fake: fake{pack: pack, caps: adapters.Caps{AssistantPrefill: true}}}, seen: &seen}
	r, err := Score(context.Background(), eng, pack, Options{ProbeSteps: 3})
	if err != nil || r.Ref.Method != MethodGreedyProbePrefill || seen.AssistantPrefix == "" || seen.Raw {
		t.Fatalf("%v %+v %+v", err, r, seen)
	}
	// No logprobs, no raw, no prefill (Strata): unsupported with a reason.
	r, _ = Score(context.Background(), &fake{pack: pack, caps: adapters.Caps{}}, pack, Options{})
	if r.Unsupported == "" {
		t.Fatal("expected unsupported")
	}
}

// prefillEngine maps a prefill request onto the raw-prompt engine.
type prefillEngine struct {
	noisyEngine
	seen *adapters.GenRequest
}

func (p *prefillEngine) Complete(ctx context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	*p.seen = req
	req.Prompt = req.AssistantPrefix
	return p.noisyEngine.Complete(ctx, req)
}
