package kld

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/oracle"
)

// Scoring methods (schema.ReferenceKLD.Method).
const (
	MethodPromptLogprobs = "prompt_logprobs"
	MethodEcho           = "echo"
	MethodStepwise       = "stepwise"
)

const (
	topK         = 20
	DefaultSteps = 32 // sampled positions per prompt for the stepwise fallback (SPEC §7.2)
)

// Options tunes a scoring run.
type Options struct {
	// Stop is polled between requests; when it returns true scoring ends early and the result is
	// built from what was scored so far (Result.Stopped = true).
	Stop func() bool
	// StepsPerPrompt is the stepwise sample size per prompt (default 32).
	StepsPerPrompt int
	// Progress is called after each request with (done, total).
	Progress func(done, total int)
	// Method forces a method ("" = best supported).
	Method string
	// ProbeSteps is the greedy-probe sample size per prompt (default 64).
	ProbeSteps int
}

// Result is the outcome of Score. If Unsupported != "" no KLD was computed and Ref is zero.
type Result struct {
	Ref         schema.ReferenceKLD
	Unsupported string
	Stopped     bool // ended early (budget/cancel); Ref covers only the scored positions
	Errors      int  // failed requests
}

type acc struct {
	klds            []float64
	top1, in5       int
	attempted, used int
}

func (a *acc) add(ps PositionScore) {
	a.used++
	a.klds = append(a.klds, ps.KLD)
	if ps.Top1 {
		a.top1++
	}
	if ps.RefInTop5 {
		a.in5++
	}
}

func (a *acc) result(pack, method string) schema.ReferenceKLD {
	r := schema.ReferenceKLD{Pack: pack, Method: method, PositionsScored: a.used}
	if a.attempted > 0 {
		r.Coverage = float64(a.used) / float64(a.attempted)
	}
	if a.used > 0 {
		sum := 0.0
		for _, k := range a.klds {
			sum += k
		}
		n := float64(a.used)
		r.KLDMean, r.KLDP99 = sum/n, Percentile(a.klds, 0.99)
		r.Top1Agree, r.RefInTop5 = float64(a.top1)/n, float64(a.in5)/n
	}
	return r
}

// Unsupported reasons.
func unsupportedReason(c adapters.Caps) string {
	switch {
	case !c.Logprobs:
		return "engine exposes no logprobs"
	case !c.RawCompletions:
		return "engine has no raw completions endpoint"
	case c.LogprobSemantics == "post_sampling":
		return "engine logprobs are post-sampling (not raw model distribution)"
	}
	return ""
}

type work struct {
	pp     *PackPrompt
	raw    string
	pieces []string
}

// Score teacher-forces the pack's reference continuations through ad and compares distributions.
func Score(ctx context.Context, ad adapters.Adapter, pack *Pack, opt Options) (*Result, error) {
	caps := ad.Capabilities()
	if opt.StepsPerPrompt <= 0 {
		opt.StepsPerPrompt = DefaultSteps
	}
	var ws []work
	for i := range pack.Prompts {
		pp := &pack.Prompts[i]
		op, ok := oracle.ByID(pp.ID)
		if !ok {
			continue
		}
		sum := sha256.Sum256([]byte(op.Raw))
		if pp.PromptSHA256 != "" && pp.PromptSHA256 != hex.EncodeToString(sum[:]) {
			continue // suite drifted from the pack for this prompt
		}
		w := work{pp: pp, raw: op.Raw}
		for _, ps := range pp.Positions {
			w.pieces = append(w.pieces, ps.T)
		}
		ws = append(ws, w)
	}
	if len(ws) == 0 {
		return &Result{Unsupported: "pack matches no oracle prompt"}, nil
	}

	why := unsupportedReason(caps)
	probe := func(cause string) (*Result, error) {
		prefill := !caps.RawCompletions
		if prefill && !caps.AssistantPrefill {
			return &Result{Unsupported: cause + "; no raw completions or assistant prefill for greedy probes"}, nil
		}
		res := &Result{}
		if err := scoreProbes(ctx, ad, ws, opt, pack.Pack, prefill, res); err != nil {
			return nil, fmt.Errorf("greedy probes failed: %w", err)
		}
		return res, nil
	}
	if opt.Method == MethodGreedyProbe {
		return probe("forced")
	}
	if why != "" {
		return probe(why)
	}
	methods := []string{}
	if caps.PromptLogprobs {
		methods = append(methods, MethodPromptLogprobs)
	}
	if caps.Echo {
		methods = append(methods, MethodEcho)
	}
	methods = append(methods, MethodStepwise)
	if opt.Method != "" {
		methods = []string{opt.Method}
	}
	var lastErr error
	for _, m := range methods {
		a := &acc{}
		res := &Result{}
		var err error
		switch m {
		case MethodStepwise:
			err = scoreStepwise(ctx, ad, ws, opt, a, res)
		default:
			err = scoreFull(ctx, ad, m, ws, opt, a, res)
		}
		if err != nil && a.used == 0 {
			lastErr = err
			continue // method unusable on this engine: try the next one
		}
		res.Ref = a.result(pack.Pack, m)
		return res, nil
	}
	if r, err := probe(fmt.Sprintf("logprob scoring failed: %v", lastErr)); err == nil && r.Unsupported == "" {
		return r, nil
	}
	return nil, fmt.Errorf("reference scoring failed: %w", lastErr)
}

func stopped(ctx context.Context, opt Options) bool {
	return ctx.Err() != nil || (opt.Stop != nil && opt.Stop())
}

func refTok(p PackPos) string {
	if len(p.Top) > 0 {
		return p.Top[0].T
	}
	return p.T
}

// scoreFull handles prompt_logprobs and echo: one request per prompt, scoring prompt + reference text.
func scoreFull(ctx context.Context, ad adapters.Adapter, method string, ws []work, opt Options, a *acc, res *Result) error {
	var firstErr error
	for i, w := range ws {
		if stopped(ctx, opt) {
			res.Stopped = true
			return nil
		}
		req := adapters.GenRequest{Raw: true, Prompt: w.raw + w.pp.Text, MaxTokens: 1, Temperature: 0, TopK: 1}
		if method == MethodPromptLogprobs {
			req.PromptLogprobs = topK
			req.Logprobs, req.TopLogprobs = true, 1
		} else {
			req.Echo, req.Logprobs, req.TopLogprobs = true, true, topK
		}
		r, err := ad.Complete(ctx, req)
		if opt.Progress != nil {
			opt.Progress(i+1, len(ws))
		}
		if err != nil {
			res.Errors++
			if firstErr == nil {
				firstErr = err
			}
			continue
		}
		toks := r.PromptLogprobs
		if method == MethodEcho {
			toks = r.Logprobs
			if len(toks) > 0 { // drop the one generated token after the echoed prompt
				toks = toks[:len(toks)-1]
			}
		}
		if len(toks) == 0 {
			res.Errors++
			if firstErr == nil {
				firstErr = fmt.Errorf("%s returned no prompt logprobs", method)
			}
			continue
		}
		scoreSeq(w, toks, a)
	}
	if a.used == 0 && firstErr != nil {
		return firstErr
	}
	if a.used == 0 {
		return fmt.Errorf("%s produced no aligned positions", method)
	}
	return nil
}

// scoreSeq aligns the engine's per-token list against the reference and accumulates scores.
func scoreSeq(w work, toks []adapters.TokenTop, a *acc) {
	strs := make([]string, len(toks))
	total := 0
	for i, t := range toks {
		strs[i] = t.Token
		total += len(t.Token)
	}
	pb := len(w.raw)
	if diff := total - (len(w.raw) + len(w.pp.Text)); diff > 0 && diff <= 32 {
		pb += diff // leading special tokens (BOS) rendered as text
	}
	idx := AlignContinuation(strs, pb, w.pieces)
	for j, k := range idx {
		a.attempted++
		if k < 0 || len(toks[k].Top) == 0 {
			continue
		}
		a.add(ScorePosition(w.pp.Positions[j].Top, refTok(w.pp.Positions[j]), toks[k].Top))
	}
}

// samplePositions picks n deterministic, evenly spread positions among those with a usable piece.
func samplePositions(pp *PackPrompt, n int) []int {
	var elig []int
	for i, p := range pp.Positions {
		if p.T != "" && !strings.ContainsRune(p.T, '�') && len(p.Top) > 0 {
			elig = append(elig, i)
		}
	}
	if len(elig) <= n {
		return elig
	}
	out := make([]int, n)
	for k := 0; k < n; k++ {
		out[k] = elig[(2*k+1)*len(elig)/(2*n)]
	}
	return out
}

// scoreStepwise requests prompt+ref[:i] with max_tokens 1 and compares the next-token top-20.
// Prefix caching stays on (NoCache false). Requests are ordered rank-major across prompts so an early
// stop still covers every prompt evenly.
func scoreStepwise(ctx context.Context, ad adapters.Adapter, ws []work, opt Options, a *acc, res *Result) error {
	samples := make([][]int, len(ws))
	total := 0
	for i, w := range ws {
		samples[i] = samplePositions(w.pp, opt.StepsPerPrompt)
		total += len(samples[i])
	}
	done := 0
	var firstErr error
	for rank := 0; rank < opt.StepsPerPrompt; rank++ {
		for wi, w := range ws {
			if rank >= len(samples[wi]) {
				continue
			}
			if stopped(ctx, opt) {
				res.Stopped = true
				return nil
			}
			i := samples[wi][rank]
			req := adapters.GenRequest{Raw: true, Prompt: w.raw + strings.Join(w.pieces[:i], ""),
				MaxTokens: 1, Temperature: 0, TopK: 1, Logprobs: true, TopLogprobs: topK}
			r, err := ad.Complete(ctx, req)
			done++
			if opt.Progress != nil {
				opt.Progress(done, total)
			}
			a.attempted++
			if err != nil || len(r.Logprobs) == 0 || len(r.Logprobs[0].Top) == 0 {
				res.Errors++
				if firstErr == nil {
					firstErr = fmt.Errorf("stepwise request failed: %v", err)
				}
				continue
			}
			a.add(ScorePosition(w.pp.Positions[i].Top, refTok(w.pp.Positions[i]), r.Logprobs[0].Top))
		}
	}
	if a.used == 0 && firstErr != nil {
		return firstErr
	}
	return nil
}

// ---------- greedy probes (text-only estimate, SPEC §7.2b) ----------

// Methods for the text-only estimate (schema.ReferenceKLD.Method; Estimated is true).
const (
	MethodGreedyProbe        = "greedy_probe_est"         // raw completions, prompt + ref[:i]
	MethodGreedyProbePrefill = "greedy_probe_prefill_est" // chat assistant prefill, prefix = prompt + ref[:i]
	DefaultProbeSteps        = 64
	prefillUserTurn          = "Continue the text exactly where it stops."
)

// scoreProbes sends greedy single-token probes at sampled positions and fits the noise model.
func scoreProbes(ctx context.Context, ad adapters.Adapter, ws []work, opt Options, packID string, prefill bool, res *Result) error {
	steps := opt.ProbeSteps
	if steps <= 0 {
		steps = DefaultProbeSteps
	}
	samples := make([][]int, len(ws))
	total := 0
	for i, w := range ws {
		samples[i] = samplePositions(w.pp, steps)
		total += len(samples[i])
	}
	var obs []ProbeObs
	attempted, done := 0, 0
	var firstErr error
outer:
	for rank := 0; rank < steps; rank++ {
		for wi, w := range ws {
			if rank >= len(samples[wi]) {
				continue
			}
			if stopped(ctx, opt) {
				res.Stopped = true
				break outer
			}
			i := samples[wi][rank]
			prefix := w.raw + strings.Join(w.pieces[:i], "")
			req := adapters.GenRequest{MaxTokens: 1, Temperature: 0, TopK: 1, DisableThinking: true}
			if prefill {
				req.Messages = []adapters.Message{{Role: "user", Content: prefillUserTurn}}
				req.AssistantPrefix = prefix
			} else {
				req.Raw, req.Prompt = true, prefix
			}
			r, err := ad.Complete(ctx, req)
			done++
			attempted++
			if opt.Progress != nil {
				opt.Progress(done, total)
			}
			if err != nil {
				res.Errors++
				if firstErr == nil {
					firstErr = err
				}
				continue
			}
			agree, ok := compareProbe(r.Text, w.pieces[i])
			if !ok {
				continue // no text, or tokenization granularity differs: not scored
			}
			obs = append(obs, ProbeObs{Prompt: wi, Top: w.pp.Positions[i].Top, Flip: !agree})
		}
	}
	if len(obs) == 0 {
		if firstErr != nil {
			return firstErr
		}
		if res.Stopped {
			return nil
		}
		return fmt.Errorf("greedy probes produced no scorable positions")
	}
	e := EstimateKLD(obs, 1234)
	r := schema.ReferenceKLD{Pack: packID, Method: MethodGreedyProbe, Estimated: true,
		KLDMean: e.KLD, KLDP99: e.P99, KLDCI: []float64{e.CI[0], e.CI[1]},
		Top1Agree: 1 - e.FlipRate, PositionsScored: len(obs)}
	if prefill {
		r.Method = MethodGreedyProbePrefill
	}
	if attempted > 0 {
		r.Coverage = float64(len(obs)) / float64(attempted)
	}
	res.Ref = r
	return nil
}

// compareProbe compares the engine's generated token text with the reference piece. agree=true on a
// string match (after NormTok); ok=false when the position cannot be scored: empty output, or one string is
// a proper prefix of the other (the engine's tokenization is finer or coarser here).
func compareProbe(got, ref string) (agree, ok bool) {
	g, r := NormTok(got), NormTok(ref)
	if g == "" || r == "" {
		return false, false
	}
	if g == r {
		return true, true
	}
	if strings.HasPrefix(g, r) || strings.HasPrefix(r, g) {
		return false, false
	}
	return false, true
}
