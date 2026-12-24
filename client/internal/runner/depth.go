package runner

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

// Deep-context sweep (P3b, BENCHMARK_SPEC §6.3). The sweep goes as deep as the server's context allows and runs on
// its own time. Prefill speed ends it early; the ceiling only catches hangs.
const (
	depthGenTokens = 128
	// MinPrefillPace is the prefill rate (tok/s) below which the sweep stops.
	MinPrefillPace = 100.0
	// DepthCeiling ends a sweep that hangs. The slowest sweep the pace rule allows, all levels at 100 tok/s,
	// prefills for about 90 minutes.
	DepthCeiling = 2 * time.Hour
	// depthOverheadTokens is room for what the engine adds around the prompt: BOS, chat template, nonce.
	depthOverheadTokens = 96
	// minDepthShare is the smallest prompt, relative to the nominal depth, that is still sent as that depth.
	minDepthShare = 0.93
	// minReachedShare is the smallest share of the sent prompt the engine must report as processed.
	minReachedShare = 0.95
)

// DepthPerfItems are the deep-context tests. They run after P5/P6/P7 so a depth OOM cannot lose the
// accuracy data. Depths are ascending; the phase runs them as a staircase. One request per rep yields both
// results: the whole-prompt prefill (with its TTFT) and the decode that follows it.
func DepthPerfItems(def ProfileDef) []Item {
	var items []Item
	for i, d := range def.Depths {
		req := false
		for _, rd := range def.RequiredDepths {
			req = req || rd == d
		}
		pri := i + 1
		if !req {
			pri++
		}
		items = append(items, Item{
			ID: fmt.Sprintf("d%d", d), Kind: "pair", Depth: d,
			Tests:        []string{fmt.Sprintf("pp@d%d", d), fmt.Sprintf("tg128@d%d", d)},
			PromptTokens: d, GenTokens: depthGenTokens, Reps: def.repsForDepth(d), Required: req, Priority: pri,
		})
	}
	return items
}

// depthItems applies --depths to the profile's depth list. An explicit list may add a depth the
// profile does not contain; 0 is the base marker and is ignored here. --max-context is
// applied by DepthPhase so an excluded depth is still explained as skipped: ctx.
func (e *Env) depthItems() []Item {
	def := e.Profile
	if len(e.Depths) > 0 {
		var depths []int
		seen := map[int]bool{}
		for _, d := range e.Depths {
			if d > 0 && !seen[d] {
				seen[d] = true
				depths = append(depths, d)
			}
		}
		sort.Ints(depths)
		def.Depths = depths
	}
	return DepthPerfItems(def)
}

// contextLimit is the longest prompt+generation one request may use; 0 = unknown. The served context is per
// request, not the total over slots: llama.cpp and RustingStrata report the slot's context, vLLM and SGLang the
// per-request maximum.
func (e *Env) contextLimit() int {
	limit := e.NCtx
	if e.ModelMax > 0 && (limit == 0 || e.ModelMax < limit) {
		limit = e.ModelMax
	}
	return limit
}

// depthPrompt sizes the prompt for a nominal depth so that prompt plus generation fits in limit. ok is false
// when what fits is too short to stand for that depth. There is no extra level between the nominal ones.
func (e *Env) depthPrompt(depth, limit int) (tokens int, ok bool) {
	if limit <= 0 {
		return depth, true
	}
	slack := depth / 200 // Build hits its target within 0.5% with the engine's tokenizer
	if !e.Adapter.Capabilities().Tokenize {
		slack = depth / 100
	}
	fits := limit - depthGenTokens - depthOverheadTokens - slack
	if fits >= depth {
		return depth, true
	}
	return fits, float64(fits) >= minDepthShare*float64(depth)
}

// completeProbe asks the engine again after warmup when the first probe could not tell its context: Ollama only
// reports it (and the VRAM share and size of the model) once the model is loaded.
func (e *Env) completeProbe(ctx context.Context) {
	if e.NCtx > 0 {
		return
	}
	ei, mi, err := e.Adapter.Probe(ctx)
	if err != nil || ei.NCtx <= 0 {
		return
	}
	run := e.Run
	e.NCtx, run.Engine.NCtx = ei.NCtx, ei.NCtx
	if e.Slots == 0 && ei.Slots > 0 {
		e.Slots, run.Engine.Slots = ei.Slots, ei.Slots
	}
	if run.Engine.GPULayersFrac == nil {
		run.Engine.GPULayersFrac = ei.GPULayersFrac
	}
	if g, n := run.Model.Evidence.GGUF, mi.Evidence.GGUF; g != nil && n != nil && g.WeightBytes == 0 {
		g.WeightBytes = n.WeightBytes
	}
}

// contextToSet returns the per-request context the server would need for the deepest level this run could measure,
// and the levels it cannot reach with the one it has. 0 = the server's context is not what limits the run.
func (e *Env) contextToSet() (want int, missing []string) {
	if e.NCtx <= 0 {
		return 0, nil
	}
	for _, it := range e.depthItems() {
		if e.MaxContext > 0 && it.Depth > e.MaxContext {
			continue
		}
		if _, ok := e.depthPrompt(it.Depth, e.ModelMax); !ok {
			continue
		}
		if _, ok := e.depthPrompt(it.Depth, e.NCtx); !ok {
			missing, want = append(missing, depthLabel(it.Depth)), it.Depth
		}
	}
	return want, missing
}

// hintContext prints one line, early enough to restart the server, when its context is what keeps the run from
// the deeper levels.
func (e *Env) hintContext() {
	if !e.Profile.enabled(P3b) {
		return
	}
	want, missing := e.contextToSet()
	if want == 0 {
		return
	}
	msg := fmt.Sprintf("this server's context is %d tokens per request, so depth %s cannot be tested; it needs a context of %d",
		e.NCtx, strings.Join(missing, ", "), want)
	if e.ContextHint != nil {
		if h := e.ContextHint(e.NCtx, e.Slots, want); h != "" {
			msg += " (" + h + ")"
		}
	}
	e.Emit("item", "context", msg, 0, 0)
}

// ---------- pacing ----------

// promptTime is how long one prompt length took to process: the client's TTFT, and the engine's own prefill
// time when it reports one.
type promptTime struct {
	tokens         int
	client, native float64 // seconds; native 0 = not reported
}

// prefillPace predicts prefill times from the whole-prompt times measured so far, shortest first.
type prefillPace struct{ pts []promptTime }

func promptTimeOf(pr schema.PerfResult) (promptTime, bool) {
	if pr.Skipped != nil || pr.PP == nil || pr.PP.Median <= 0 || pr.TTFTms == nil || pr.TTFTms.Median <= 0 ||
		pr.PromptTokens <= 0 || (pr.CacheHit != nil && *pr.CacheHit) || pr.Contaminated {
		return promptTime{}, false
	}
	p := promptTime{tokens: pr.PromptTokens, client: pr.TTFTms.Median / 1000}
	if pr.TimingSource == "native" {
		p.native = float64(pr.PromptTokens) / pr.PP.Median
	}
	return p, true
}

// add records a result and returns the interval between the previous prompt length and this one. There is none
// when the two are too close, or the times too noisy, for the difference to mean anything.
func (p *prefillPace) add(pr schema.PerfResult) *schema.PrefillInterval {
	pt, ok := promptTimeOf(pr)
	if !ok || (len(p.pts) > 0 && pt.tokens <= p.pts[len(p.pts)-1].tokens) {
		return nil
	}
	p.pts = append(p.pts, pt)
	n := len(p.pts)
	if n < 2 {
		return nil
	}
	return interval(p.pts[n-2], pt)
}

func interval(a, b promptTime) *schema.PrefillInterval {
	dt, whole := b.client-a.client, b.client
	if a.native > 0 && b.native > 0 {
		dt, whole = b.native-a.native, b.native
	}
	dn := b.tokens - a.tokens
	if dn*4 < b.tokens || dt < 0.1*whole {
		return nil
	}
	return &schema.PrefillInterval{FromTokens: a.tokens, ToTokens: b.tokens, Seconds: dt, PP: float64(dn) / dt}
}

// rate is the prefill rate the next tokens are expected to run at: the last interval's, else the last whole
// prompt's. 0 = nothing measured.
func (p *prefillPace) rate() float64 {
	n := len(p.pts)
	if n == 0 {
		return 0
	}
	if n > 1 {
		if iv := interval(p.pts[n-2], p.pts[n-1]); iv != nil {
			return iv.PP
		}
	}
	return float64(p.pts[n-1].tokens) / p.pts[n-1].client
}

// predict is the expected time to process a prompt of n tokens; 0 = nothing measured. It continues at the last
// interval's rate or, when the last two depths show time per token growing with length, along that growth,
// whichever is slower: a wrong guess at 256k costs up to 44 minutes before the pace deadline cancels it. The short
// base prompts are too noisy to read a trend from.
func (p *prefillPace) predict(n int) time.Duration {
	r := p.rate()
	if r <= 0 {
		return 0
	}
	last := p.pts[len(p.pts)-1]
	s := last.client + float64(n-last.tokens)/r
	if s <= 0 {
		s = float64(n) / r
	}
	if k := len(p.pts); k > 1 && float64(p.pts[k-2].tokens) >= schema.MinDepthReached*float64(DeepLevels[0]) {
		a, b := p.pts[k-2], last
		perA, perB := a.client/float64(a.tokens), b.client/float64(b.tokens)
		if slope := (perB - perA) / float64(b.tokens-a.tokens); slope > 0 {
			s = math.Max(s, float64(n)*(perB+slope*float64(n-b.tokens)))
		}
	}
	return time.Duration(s * float64(time.Second))
}

// ---------- requests ----------

// errSlowPrefill means a prefill was cancelled because it could no longer average MinPrefillPace.
var errSlowPrefill = fmt.Errorf("prefill slower than %.0f tok/s", MinPrefillPace)

// errDecodeStalled means the reply after a deep prompt took more than four times its predicted time plus a minute.
var errDecodeStalled = fmt.Errorf("the reply did not finish in time: %w", errCeiling)

// plannedStop reports errors that end the sweep by rule rather than by an engine failure.
func plannedStop(err error) bool {
	return errors.Is(err, errCeiling) || errors.Is(err, errSlowPrefill)
}

// notReachedError reports a finished request whose prompt the engine did not process in full.
type notReachedError struct{ got, sent int }

func (n notReachedError) Error() string {
	if n.got <= 0 {
		return "the engine did not report how many prompt tokens it processed"
	}
	return fmt.Sprintf("the engine processed %d of about %d prompt tokens", n.got, n.sent)
}

func checkReached(it Item, sent int, res adapters.GenResult) error {
	got := float64(res.PromptTokens)
	if got < minReachedShare*float64(sent) || got < schema.MinDepthReached*float64(it.Depth) {
		return notReachedError{got: res.PromptTokens, sent: sent}
	}
	return nil
}

type firstTokenKey struct{}

// sendDeep is Send with a prefill deadline: the time the prompt takes at MinPrefillPace. That rule decides when a
// long prompt is abandoned, not a fixed request timeout.
func (e *Env) sendDeep(ctx context.Context, text string, est, gen int) (adapters.GenResult, int, error) {
	prefill, cause := time.Duration(float64(est)/MinPrefillPace*float64(time.Second)), errSlowPrefill
	if left := e.Planner.WorkRemaining(); left < prefill {
		prefill, cause = left, errCeiling
	}
	decode := time.Minute + 4*time.Duration(float64(gen)/e.Planner.TGRate(est)*float64(time.Second))
	return e.sendWithin(ctx, text, est, gen, prefill, decode, cause)
}

// sendWithin cancels the request with cause when no token has arrived after prefill, and with errDecodeStalled when
// the reply is still running `decode` later.
func (e *Env) sendWithin(ctx context.Context, text string, est, gen int, prefill, decode time.Duration, cause error) (adapters.GenResult, int, error) {
	rctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	watch := time.AfterFunc(prefill, func() { cancel(cause) })
	defer watch.Stop()
	// The overall deadline also covers an engine that sends an early chunk before it has a token.
	rctx, stop := context.WithTimeoutCause(rctx, prefill+decode, errDecodeStalled)
	defer stop()
	res, n, err := e.Send(context.WithValue(rctx, firstTokenKey{}, func() { watch.Stop() }), text, est, gen)
	if err != nil && ctx.Err() == nil && rctx.Err() != nil {
		return res, n, context.Cause(rctx)
	}
	return res, n, err
}

// settle waits until the engine answers a tiny request again after a cancelled prefill. Not every engine stops
// working when the client disconnects, and the next phase must not measure the leftovers.
func (e *Env) settle(ctx context.Context) {
	sctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	if _, _, err := e.Generate(sctx, 32, 1); err != nil && ctx.Err() == nil {
		e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
			"depth: the engine did not answer within a minute after a cancelled prefill; later measurements may be affected")
	}
}

// ---------- phase ----------

// DepthPhase (P3b) runs the deep-context tests after the accuracy phases. It is an ascending
// staircase: the first failing depth is marked failed and every deeper depth is engine_limit; the
// phase itself succeeds so the run keeps P0-P3/P5-P7 (BENCHMARK_SPEC §6.3).
type DepthPhase struct{}

func (DepthPhase) ID() string { return P3b }
func (DepthPhase) Run(ctx context.Context, e *Env) error {
	items := e.depthItems()
	if len(items) == 0 {
		return nil
	}
	skip := func(it Item, plan schema.DepthPlan) {
		e.SkipTests("perf", it, plan.Reason)
		plan.Depth, plan.Decision = it.Depth, schema.PlanSkip
		e.Run.DepthPlan = append(e.Run.DepthPlan, plan)
		e.Emit("item", it.ID, fmt.Sprintf("depth %s: skipped (%s)", depthLabel(it.Depth), plan.Detail), 0, len(items))
	}
	// stopped records why the sweep ended: the reason of the shallowest level that was not measured.
	stopped := func(at Item, reason, detail string) {
		if s := e.Run.DepthStop; s != nil && s.Depth <= at.Depth {
			return
		}
		e.Run.DepthStop = &schema.DepthStop{Reason: reason, Depth: at.Depth, Detail: detail}
		if reason == schema.StopServerContext {
			e.Run.DepthStop.SetContext, _ = e.contextToSet()
		}
	}

	var runnable []Item
	for _, it := range items {
		if e.MaxContext > 0 && it.Depth > e.MaxContext {
			detail := "context limit " + depthLabel(e.MaxContext) + " (--max-context)"
			skip(it, schema.DepthPlan{Reason: schema.SkipCtx, Detail: detail})
			stopped(it, schema.StopRestricted, detail)
			continue
		}
		n, ok := e.depthPrompt(it.Depth, e.contextLimit())
		if !ok {
			detail, why := fmt.Sprintf("context limit %s (server)", depthLabel(e.NCtx)), schema.StopServerContext
			if _, fits := e.depthPrompt(it.Depth, e.ModelMax); !fits {
				detail, why = fmt.Sprintf("context limit %s (model)", depthLabel(e.ModelMax)), schema.StopModelContext
			}
			skip(it, schema.DepthPlan{Reason: schema.SkipCtx, Detail: detail})
			stopped(it, why, detail)
			continue
		}
		it.PromptTokens = n
		if e.NCtx <= 0 { // the served context is unknown, so whether it is allocated is too
			if fit := e.fitsDepth(n, it.GenTokens); fit.Known && !fit.OK {
				skip(it, schema.DepthPlan{Reason: schema.SkipVRAM, EstGB: fit.NeedGB, Detail: fit.Detail, PromptTokens: n})
				stopped(it, schema.StopMemory, fit.Detail)
				continue
			}
		}
		runnable = append(runnable, it)
	}
	if len(runnable) == 0 {
		return nil
	}

	pace := &prefillPace{}
	for _, test := range []string{"pp512", "pp2048"} {
		for _, pr := range e.Run.Perf {
			if pr.Test == test {
				pace.add(pr)
			}
		}
	}
	predict := func(it Item) time.Duration {
		if t := pace.predict(it.PromptTokens); t > 0 {
			return t + time.Duration(float64(it.GenTokens)/e.Planner.TGRate(it.PromptTokens)*float64(time.Second))
		}
		return e.Planner.ReqCost(it.PromptTokens, it.GenTokens)
	}
	// tooSlow applies the 100 tok/s rule to the next level: the rate the last tokens ran at, and the rate the
	// whole prompt would then average.
	tooSlow := func(it Item) (string, bool) {
		r := pace.rate()
		if r <= 0 {
			return "", false
		}
		if t := pace.predict(it.PromptTokens).Seconds(); t > 0 {
			r = math.Min(r, float64(it.PromptTokens)/t)
		}
		return fmt.Sprintf("prefill predicted at %.0f tok/s, below %.0f", r, MinPrefillPace), r < MinPrefillPace
	}
	// stop skips every remaining depth: they are longer, so what rules out the first rules them all out.
	stop := func(rest []Item, reason, why, detail string) {
		for _, it := range rest {
			skip(it, schema.DepthPlan{Reason: reason, Detail: detail, PromptTokens: it.PromptTokens, PredictedS: predict(it).Seconds()})
		}
		if len(rest) > 0 {
			stopped(rest[0], why, detail)
		}
	}

	if _, slow := tooSlow(runnable[0]); !slow {
		var total time.Duration
		for _, it := range runnable {
			total += time.Duration(max(1, it.Reps)) * predict(it)
		}
		e.Emit("item", "depth", fmt.Sprintf("testing up to %s: about %s on top of the %s limit at the prefill speed measured so far (longer if it slows with depth)",
			depthLabel(runnable[len(runnable)-1].Depth), total.Round(time.Second), e.Profile.Cap), 0, len(runnable))
	}
	e.Planner.BeginExtra(DepthCeiling)
	defer e.Planner.EndExtra()

	for i, it := range runnable {
		if err := ctx.Err(); err != nil {
			return err
		}
		if detail, slow := tooSlow(it); slow {
			stop(runnable[i:], schema.SkipSlowPrefill, schema.StopSlowPrefill, detail)
			break
		}
		it.Cost = predict(it)
		reps := max(1, it.Reps)
		e.Emit("item", it.ID, fmt.Sprintf("depth %s x%d", depthLabel(it.Depth), reps), i+1, len(runnable))
		start := len(e.Run.Perf)
		err := e.runPerfItem(ctx, it, reps)
		if err == nil {
			e.Run.DepthPlan = append(e.Run.DepthPlan, schema.DepthPlan{Depth: it.Depth, Decision: schema.PlanRun,
				PromptTokens: it.PromptTokens, PredictedS: it.Cost.Seconds()})
			for k := start; k < len(e.Run.Perf); k++ {
				if e.Run.Perf[k].Test == it.Tests[0] {
					e.Run.Perf[k].PrefillInterval = pace.add(e.Run.Perf[k])
				}
			}
			continue
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		var short notReachedError
		switch {
		case errors.Is(err, errSlowPrefill):
			stop(runnable[i:], schema.SkipSlowPrefill, schema.StopSlowPrefill, fmt.Sprintf("cancelled at depth %s: %v", depthLabel(it.Depth), err))
			e.settle(ctx)
		case errors.Is(err, errCeiling):
			stop(runnable[i:], schema.SkipBudget, schema.StopSafetyCeiling, fmt.Sprintf("stopped at depth %s: %v (%s)", depthLabel(it.Depth), err, DepthCeiling))
			e.settle(ctx)
		case errors.As(err, &short):
			skip(it, schema.DepthPlan{Reason: schema.SkipDepthNotReached, Detail: short.Error(), PromptTokens: it.PromptTokens})
			stopped(it, schema.StopNotReached, short.Error())
			stop(runnable[i+1:], schema.SkipDepthNotReached, schema.StopNotReached, fmt.Sprintf("depth %s was not reached", depthLabel(it.Depth)))
			e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
				fmt.Sprintf("depth %s: not published: %v", depthLabel(it.Depth), short))
		default:
			e.failDepth(it, runnable[i+1:], err, i+1, len(runnable))
			stopped(it, schema.StopError, err.Error())
			return nil
		}
		break
	}
	e.recheckDepthZero(ctx)
	return nil
}

// failDepth records a depth the engine failed at. Deeper depths are the engine's limit, not a harness failure.
func (e *Env) failDepth(it Item, deeper []Item, err error, done, total int) {
	e.markPerfFailed(it, err)
	e.Run.DepthPlan = append(e.Run.DepthPlan, schema.DepthPlan{Depth: it.Depth, Decision: schema.PlanFailed,
		Reason: schema.SkipError, Detail: err.Error(), PromptTokens: it.PromptTokens})
	for _, rest := range deeper {
		e.SkipTests("perf", rest, schema.SkipEngineLimit)
		e.Run.DepthPlan = append(e.Run.DepthPlan, schema.DepthPlan{Depth: rest.Depth, Decision: schema.PlanSkip,
			Reason: schema.SkipEngineLimit, Detail: fmt.Sprintf("after depth %s failed", depthLabel(it.Depth))})
	}
	e.Run.Complete = false
	msg := fmt.Sprintf("depth %s: failed (%v); deeper depths skipped (engine_limit)", depthLabel(it.Depth), err)
	e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings, msg)
	e.Emit("item", it.ID, msg, done, total)
}
