package runner

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/stats"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/passages"
)

// DetectPhase (P0) probes the engine/model and calibrates prompt sizing.
type DetectPhase struct{}

func (DetectPhase) ID() string { return P0 }
func (DetectPhase) Run(ctx context.Context, e *Env) error {
	e.Emit("item", "probe", "engine probe", 0, 1)
	eng, mod, err := e.Adapter.Probe(ctx)
	if err != nil {
		return wrap("probe", err)
	}
	// Keep fields the caller may have pre-filled (flags, launch cmd, user confirmation).
	pre := e.Run.Engine
	e.Run.Engine = eng
	if e.Run.Engine.LaunchCmdRaw == "" {
		e.Run.Engine.LaunchCmdRaw = pre.LaunchCmdRaw
	}
	if e.Run.Engine.Flags == nil {
		e.Run.Engine.Flags, e.Run.Engine.FlagsExtra = pre.Flags, pre.FlagsExtra
	}
	if e.Run.Engine.Slots == 0 {
		e.Run.Engine.Slots = pre.Slots // launch flags may state the configured limit
	}
	if len(pre.GPUsUsed) > 0 {
		e.Run.Engine.GPUsUsed = pre.GPUsUsed // --gpus, for the memory estimate
	}
	if e.Run.Engine.WrapperChain == nil {
		e.Run.Engine.WrapperChain = []schema.WrapperLink{}
	}
	if mod.UserConfirmed == nil {
		mod.UserConfirmed = e.Run.Model.UserConfirmed
	}
	// The pack description comes from the pre-probe (/metrics or --quant-detail), not from the
	// adapter, so keep it across the fresh Probe result.
	if mod.QuantDetail == nil {
		mod.QuantDetail = e.Run.Model.QuantDetail
	}
	e.Run.Model = mod
	caps := e.Adapter.Capabilities()
	if e.Run.Engine.Slots == 0 {
		e.Run.Engine.Slots = caps.MaxSlots
	}
	if e.Run.Engine.LogprobSemantics == "" {
		e.Run.Engine.LogprobSemantics = caps.LogprobSemantics
	}
	e.NCtx, e.Slots = e.Run.Engine.NCtx, e.Run.Engine.Slots
	e.checkCachePolicy()
	if g := mod.Evidence.GGUF; g != nil {
		e.ModelMax = g.ContextLength
	}
	// token calibration (no-op cost for tokenize-capable engines: one tokenize loop)
	e.Emit("item", "calibrate", "token calibration", 1, 1)
	if _, _, err := e.BuildPrompt(ctx, 512, "prose"); err != nil {
		return wrap("calibration", err)
	}
	return nil
}

// Steady-state warmup (suite 1.5). One short request only proves that the model is loaded; clocks,
// power management and expert caches can still be ramping, which understates the depth-0 decode rate
// and makes a deeper context look faster than d0. P2 therefore keeps generating until three consecutive
// ~1-second windows agree within 3%, bounded by 10 s.
const (
	warmupMin           = 2 * time.Second // never accept "stable" before the clocks have had time to ramp
	warmupMax           = 10 * time.Second
	warmupMaxWindows    = 16
	warmupStableWindows = 3
	warmupTolerance     = 0.03
)

// WarmupPhase (P2): a 512/32 request (streaming/usage check) followed by steady-state generation.
type WarmupPhase struct{}

func (WarmupPhase) ID() string { return P2 }
func (WarmupPhase) Run(ctx context.Context, e *Env) error {
	res, est, err := e.Generate(ctx, 512, 32)
	if err != nil {
		return wrap("warmup (streaming/usage check)", err)
	}
	rep := Measure(res, MeasureOpts{PromptFallback: est})
	if rep.GenTokens == 0 {
		return fmt.Errorf("warmup: engine returned no tokens")
	}
	pp, tg := Reported(rep)
	if rep.TGClient > 0 {
		tg = rep.TGClient // the clock-ramp signal we need is the client's own decode rate
	}
	e.Planner.SetBaseline(pp, tg)
	e.Emit("item", "warmup", fmt.Sprintf("pp~%.0f tok/s tg~%.1f tok/s", pp, tg), 1, 1)

	steady, windows, err := e.steadyStateWarmup(ctx, tg)
	if err != nil {
		return wrap("warmup (steady state)", err)
	}
	e.completeProbe(ctx)
	e.hintContext()
	if steady > 0 {
		e.Planner.SetBaseline(0, steady)
		e.Emit("item", "warmup steady", fmt.Sprintf("steady tg~%.1f tok/s after %d windows", steady, windows), 1, 1)
	}
	return nil
}

// steadyStateWarmup generates ~1-second requests until the last three rates agree within warmupTolerance,
// or the warmup budget runs out. It returns the stable rate (median of the last window group) and the
// number of windows measured. A warm engine needs three windows; a cold one keeps going until it settles.
func (e *Env) steadyStateWarmup(ctx context.Context, tg float64) (float64, int, error) {
	gen := int(math.Round(tg))
	if gen < 16 {
		gen = 16
	}
	if gen > 4096 {
		gen = 4096 // ~1 s of decode on the fastest plausible single accelerator
	}
	start := e.Clock.Now()
	var rates []float64
	for len(rates) < warmupMaxWindows && e.Clock.Now().Sub(start) < warmupMax {
		res, est, err := e.Generate(ctx, 32, gen)
		if err != nil {
			return 0, len(rates), err
		}
		rep := Measure(res, MeasureOpts{PromptFallback: est})
		rate := rep.TGClient
		if rate <= 0 {
			_, rate = Reported(rep)
		}
		if rate <= 0 {
			continue
		}
		rates = append(rates, rate)
		if len(rates) >= warmupStableWindows && e.Clock.Now().Sub(start) >= warmupMin &&
			withinTolerance(rates[len(rates)-warmupStableWindows:], warmupTolerance) {
			return medianOf(rates[len(rates)-warmupStableWindows:]), len(rates), nil
		}
	}
	if len(rates) == 0 {
		return 0, 0, nil
	}
	// The cap was reached without a stable window: use the latest rate (the engine is at least as warm
	// as it was) and let the measurement proceed; the run is not failed for a slow clock ramp.
	return rates[len(rates)-1], len(rates), nil
}

// withinTolerance reports whether max/min over vals is at most 1+tol (all values positive).
func withinTolerance(vals []float64, tol float64) bool {
	if len(vals) == 0 {
		return false
	}
	lo, hi := vals[0], vals[0]
	for _, v := range vals[1:] {
		if v <= 0 {
			return false
		}
		if v < lo {
			lo = v
		}
		if v > hi {
			hi = v
		}
	}
	return lo > 0 && hi/lo <= 1+tol
}

func medianOf(vals []float64) float64 {
	s := append([]float64(nil), vals...)
	sort.Float64s(s)
	return Percentile(s, 0.5)
}

// PerfItems builds the full perf item list (base + depth) for a profile. The runner splits it:
// base items stay in P3, depth items move to P3b (BENCHMARK_SPEC §6.3, suite 1.6).
func PerfItems(def ProfileDef) []Item {
	return append(BasePerfItems(def), DepthPerfItems(def)...)
}

// BasePrefillItem is the headline prefill test: a 2048-token prompt at depth 0. Every profile, including quick,
// measures it as a Required priority-0 item; no profile treats 2048-token context as optional.
func BasePrefillItem(base int) Item {
	return Item{ID: "pp2048", Tests: []string{"pp2048"}, Kind: "pp", PromptTokens: 2048, GenTokens: 1, Reps: base, Required: true, Priority: 0}
}

// BasePerfItems are the required, cheap perf tests that stay early in the run: the headline prefill (pp2048),
// the secondary 512-token prefill (pp512) and the headline decode (tg128).
func BasePerfItems(def ProfileDef) []Item {
	base := def.Reps["base"]
	return []Item{
		{ID: "pp512", Tests: []string{"pp512"}, Kind: "pp", PromptTokens: 512, GenTokens: 1, Reps: base, Required: true, Priority: 0},
		{ID: "tg128", Tests: []string{"tg128"}, Kind: "tg", PromptTokens: decodePromptTokens, GenTokens: 128, Reps: base, Required: true, Priority: 0},
		BasePrefillItem(base),
	}
}

const (
	// decodePromptTokens is the rough length of a passage, for time estimates.
	decodePromptTokens = 500
	// draftingReps is how many different passages a drafting engine continues. Its speed follows the text, so three are too few.
	draftingReps = 6
	// draftingDepthReps is the same at the depths that take little time to read.
	draftingDepthReps, draftingDepthMax = 3, 16384
)

// firstPassage is where a depth starts in the list of passages. The decode test with an empty context has the first six, 4k and 16k have
// three each and the deeper ones one each: no text is continued twice in a run, because a drafter that remembers its replies would copy.
func firstPassage(depth int) int {
	if i := slices.Index(DeepLevels, depth); i >= 0 {
		return draftingReps + []int{0, 3, 6, 7, 8, 9}[i]
	}
	return draftingReps // a depth of --depths that the profiles do not have
}

// forDrafting adapts an item to an engine that drafts: its decode speed differs from text to text, so those differences are
// not disturbances, and it continues more texts.
func (e *Env) forDrafting(it Item) Item {
	if !e.Drafting().On() {
		return it
	}
	it.TextVaries = true
	switch {
	case it.ID == "tg128":
		it.Reps = max(it.Reps, draftingReps)
	case it.Kind == "pair" && it.Depth <= draftingDepthMax:
		it.Reps = max(it.Reps, draftingDepthReps)
	}
	return it
}

// perfPrompt builds the prompt of rep n of a speed test. Whatever the length of the context, the model continues a passage, so that
// decode is measured on the same kind of text everywhere.
func (e *Env) perfPrompt(ctx context.Context, it Item, n int) (string, int, error) {
	switch it.Kind {
	case "tg":
		// No nonce: it would change the reply from run to run, and a cached prompt doesn't change how fast the reply is written.
		return passages.Text(n), decodePromptTokens, nil
	case "pair":
		return e.BuildDecodePrompt(ctx, it.PromptTokens, firstPassage(it.Depth)+n)
	}
	return e.BuildPrompt(ctx, it.PromptTokens, "prose")
}

// errNoUsablePerf marks a perf sweep that ran but produced no publishable rate. It uses the runner's
// existing fail-soft path: complete=false, a skip for each unusable test, and a warning with the reason.
var errNoUsablePerf = errors.New("perf: no usable measurement in any test")

// PerfPhase (P3).
type PerfPhase struct{}

func (PerfPhase) ID() string { return P3 }
func (PerfPhase) Run(ctx context.Context, e *Env) error {
	var runnable []Item
	for _, it := range BasePerfItems(e.Profile) {
		it = e.forDrafting(it)
		limit := e.NCtx
		if limit > 0 && e.ModelMax > 0 && e.ModelMax < limit {
			limit = e.ModelMax
		}
		if limit > 0 && it.PromptTokens+it.GenTokens > limit {
			e.SkipTests("perf", it, schema.SkipCtx)
			continue
		}
		runnable = append(runnable, it)
	}
	done := 0
	started := e.itemsLeft(runnable)
	start := len(e.Run.Perf)
	err := e.Planner.Schedule(ctx, runnable,
		func(it Item, reps int) error {
			done++
			started(it)
			e.Emit("item", it.ID, fmt.Sprintf("%s x%d", it.ID, reps), done, len(runnable))
			return e.runPerfItem(ctx, it, reps)
		},
		func(it Item, reason string) { e.SkipTests("perf", it, reason) })
	if err != nil {
		return err
	}
	// A skipped/errored Required headline test means the run did not measure the comparison's backbone.
	// Keep it uploadable with complete=false (and a warning), but never let an all-pp-failed run look complete.
	for _, it := range runnable {
		if !it.Required {
			continue
		}
		for _, test := range it.Tests {
			if requiredPerfFailed(e.Run.Perf[start:], test) {
				e.Run.Complete = false
				msg := fmt.Sprintf("perf: required test %s did not produce a measurement", test)
				e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings, msg)
				slog.Info(msg)
			}
		}
	}
	if noUsablePerf(e.Run.Perf[start:]) {
		return errNoUsablePerf
	}
	return nil
}

// requiredPerfFailed reports a Required test whose only record is an "error" skip. A context/budget skip
// is a planned omission (and the cap path already marks the run incomplete), not an engine failure.
func requiredPerfFailed(results []schema.PerfResult, test string) bool {
	for _, p := range results {
		if p.Test != test {
			continue
		}
		if p.Skipped == nil {
			return false
		}
		// Unstable measurements keep their reps for audit and are a publishable skip, not a
		// hard failure; only an error skip with no reps means the Required test never measured.
		if *p.Skipped == schema.SkipError && len(p.Reps) == 0 {
			return true
		}
	}
	return false
}

// markPerfFailed turns the item's already-recorded results (or new placeholders) into explicit
// "error" skips, so a failed depth is visible instead of looking like a measurement.
func (e *Env) markPerfFailed(it Item, cause error) {
	want := map[string]bool{}
	for _, t := range it.Tests {
		want[t] = true
	}
	found := map[string]bool{}
	reason := schema.SkipError
	for i := range e.Run.Perf {
		pr := &e.Run.Perf[i]
		if !want[pr.Test] {
			continue
		}
		found[pr.Test] = true
		pr.Skipped = &reason
		pr.PP, pr.TG = nil, nil
	}
	for _, t := range it.Tests {
		if found[t] {
			e.Run.Skips = append(e.Run.Skips, schema.Skip{Test: t, Reason: reason})
			continue
		}
		e.Run.Perf = append(e.Run.Perf, schema.PerfResult{Test: t, Depth: it.Depth, Reps: []schema.Rep{},
			TimingSource: "client", Skipped: &reason})
		e.Run.Skips = append(e.Run.Skips, schema.Skip{Test: t, Reason: reason})
	}
	e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
		fmt.Sprintf("perf %s: %v", it.ID, cause))
}

// depthDecayBand decides when a d0 measurement may still be cold: a deeper context decoded over 15% faster.
const depthDecayBand = 1.15

// recheckDepthZero catches a cold d0: after the depth sweep, if tg128 is below a deeper tg128 by more than the
// noise band, d0 is measured again now that the engine is warm. If the gap stays, the new result is kept and the
// run says so: three repeats of a real speed are worth more than an empty headline. Drafting is exempt, because its
// speed follows how predictable the text is, not how deep the context is.
func (e *Env) recheckDepthZero(ctx context.Context) {
	if e.drafting() {
		return
	}
	oldIdx, d0 := -1, schema.PerfResult{}
	for i := range e.Run.Perf {
		if e.Run.Perf[i].Test == "tg128" {
			oldIdx, d0 = i, e.Run.Perf[i]
			break
		}
	}
	if oldIdx < 0 || d0.Skipped != nil || d0.TG == nil || d0.TG.Median <= 0 {
		return
	}
	maxDeep := 0.0
	for _, pr := range e.Run.Perf {
		if pr.Depth > 0 && pr.Skipped == nil && pr.TG != nil && strings.HasPrefix(pr.Test, "tg128@") && pr.TG.Median > maxDeep {
			maxDeep = pr.TG.Median
		}
	}
	if maxDeep <= d0.TG.Median*depthDecayBand {
		return
	}
	var it Item
	found := false
	for _, cand := range PerfItems(e.Profile) {
		if cand.ID == "tg128" {
			it, found = cand, true
			break
		}
	}
	if !found {
		return
	}
	reps := e.forDrafting(it).Reps
	if reps < 3 {
		reps = 3
	}
	start := len(e.Run.Perf)
	err := e.runPerfItem(ctx, it, reps)
	if len(e.Run.Perf) > start {
		e.Run.Perf = append(e.Run.Perf[:oldIdx], e.Run.Perf[oldIdx+1:]...)
		newIdx := len(e.Run.Perf) - 1
		pr := &e.Run.Perf[newIdx]
		if pr.Test == "tg128" && pr.Skipped == nil && pr.TG != nil && pr.TG.Median > 0 &&
			maxDeep > pr.TG.Median*depthDecayBand {
			noteSlowDepthZero(e, pr.TG.Median, maxDeep, "measured twice")
		}
		return
	}
	if err != nil {
		noteSlowDepthZero(e, d0.TG.Median, maxDeep, fmt.Sprintf("could not be measured again: %v", err))
	}
}

// drafting reports whether the engine drafts tokens, by its own report or by its launch command.
func (e *Env) drafting() bool {
	on, _ := e.Run.Engine.Flags["spec_decoding"].(bool)
	return on || e.Run.Engine.SpecDecoding
}

// noteSlowDepthZero records that an empty context decoded slower than a deeper one. The result stays.
func noteSlowDepthZero(e *Env, d0, deep float64, how string) {
	e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
		fmt.Sprintf("perf tg128: decode was slower with an empty context (%.1f tok/s) than with a deeper one (%.1f tok/s), which is unusual; %s and kept", d0, deep, how))
}

// noUsablePerf reports whether the sweep attempted a measurement but none produced a publishable rate.
// Tests skipped before running (ctx, slots, budget) have no reps and are not counted as attempts.
func noUsablePerf(perf []schema.PerfResult) bool {
	attempted := false
	for _, pr := range perf {
		switch {
		case len(pr.Reps) > 0:
			attempted = true
		case pr.Skipped != nil && *pr.Skipped == schema.SkipError:
			// The item ran and failed (not skipped before running); it is an unusable attempt.
			attempted = true
		default:
			continue
		}
		if pr.Skipped == nil && ((pr.PP != nil && pr.PP.Median > 0) || (pr.TG != nil && pr.TG.Median > 0)) {
			return false
		}
	}
	return attempted
}

func (e *Env) runPerfItem(ctx context.Context, it Item, reps int) error {
	var out []schema.Rep
	var smp []Samples
	var unstable map[string]string
	run := func() error {
		var err error
		out, smp, unstable, err = e.measureReps(ctx, it, reps)
		return err
	}
	afford := func() bool {
		if it.Kind == "pair" && time.Duration(reps)*it.Cost > LongDepth {
			return false // a long depth is flagged, not silently measured twice
		}
		return e.Planner.Elapsed()+time.Duration(reps)*e.Planner.RepCost(it)+idleMaxWait/10 <= e.Planner.cap()
	}
	check, contaminated, err := e.guarded(ctx, it.ID, afford, run)
	e.recordPerf(it, out, smp, unstable, check, contaminated)
	return err
}

// Retry rules for noisy perf measurements (suite 1.5). A stalled rep (a scheduler hiccup, a cache flush,
// a brief clock drop) must not become the median of a two-rep test: when the spread is high, take up to
// two more reps, then discard one extreme outlier (keeping at least two samples).
const (
	perfExtraReps    = 2
	perfSpreadCV     = 0.25 // stdev/mean above this triggers extra reps
	perfOutlierRatio = 2.0  // a rep more than this far from the median is an outlier
	perfD0ColdBelow  = 0.95 // first depth-0 rep this much below the second is a cold-start sample
)

// measureReps runs the reps of one perf item and returns what was measured, plus any metric that is
// still too wild to publish. A pre-rep cap hit after some reps returns the partial reps with
// errCapPartial; a failed request or context cancellation is returned as itself so the scheduler can
// classify it instead of mistaking it for the hard cap. An ordinary request failure is an item-level
// error (the scheduler records skipped: error) and does not mark the whole run incomplete; only a cap
// truncation does, because that is a real budget decision.
func (e *Env) measureReps(ctx context.Context, it Item, reps int) ([]schema.Rep, []Samples, map[string]string, error) {
	var out []schema.Rep
	var smp []Samples
	it = e.forDrafting(it)
	asked := 0
	measure := func() error {
		// Cancellation wins over the cap: a stopped run is a timeout/interrupt, not "budget reached".
		if err := ctx.Err(); err != nil {
			return context.Cause(ctx)
		}
		if e.Planner.Elapsed()+e.Planner.RepCost(it) > e.Planner.cap() {
			return ErrCap
		}
		if e.repStart != nil {
			e.repStart(len(out))
		}
		text, est, err := e.perfPrompt(ctx, it, asked)
		if err != nil {
			return err
		}
		asked++
		opts := MeasureOpts{PromptFallback: est, Kind: it.Kind, Requested: it.GenTokens}
		send := e.Send
		if it.Kind == "pair" {
			send = e.sendDeep
		}
		res, _, err := send(ctx, text, est, it.GenTokens)
		if err != nil {
			return err
		}
		if it.Kind == "pair" {
			err := checkReached(it, est, res)
			if err != nil && e.shortEstimate(est, res) {
				// Without a tokenizer the prompt itself may have been too short. Ask once more with the length corrected. An engine that
				// cuts prompts processes no more than before.
				e.Prompts.Observe(e.Adapter, "prose", len(text), res.PromptTokens)
				if text, est, err = e.perfPrompt(ctx, it, asked-1); err != nil {
					return err
				}
				if res, _, err = send(ctx, text, est, it.GenTokens); err != nil {
					return err
				}
				opts.PromptFallback = est
				err = checkReached(it, est, res)
			}
			if err != nil {
				return err
			}
			e.Prompts.Observe(e.Adapter, "prose", len(text), res.PromptTokens)
		}
		rep, s := MeasureSamples(res, opts)
		out, smp = append(out, rep), append(smp, s)
		pp, tg := Reported(rep)
		if it.Kind == "tg" || it.Kind == "pair" {
			e.Planner.ObserveTG(rep.PromptTokens+rep.GenTokens/2, tg)
		}
		if it.Kind == "pp" {
			e.Planner.ObservePP(rep.PromptTokens/2, pp)
		} else if it.Kind == "pair" && rep.PPClient > 0 {
			// whole-prompt rate at mid-depth is what the planner models
			if rep.TTFTms > 0 {
				e.Planner.ObservePP(rep.PromptTokens/2, float64(rep.PromptTokens)/(rep.TTFTms/1000))
			}
		}
		return nil
	}
	run := func(n int) error {
		for i := 0; i < n; i++ {
			if err := measure(); err != nil {
				if plannedStop(err) {
					e.sweepEnd = err
					if len(out) > 0 {
						return nil // the reps taken stand; the sweep ends after this depth
					}
					return err
				}
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
				if errors.Is(err, ErrCap) {
					if len(out) == 0 {
						return err
					}
					e.Run.Complete = false
					return errCapPartial
				}
				// An ordinary request failure is recorded by Planner.Schedule as skipped: error and
				// the run stays complete. Only the cap/context/engine-dead paths may fail the run.
				return err
			}
		}
		return nil
	}
	if err := run(reps); err != nil {
		if ctx.Err() == nil && !errors.Is(err, ErrCap) {
			out, smp = nil, nil // a failed request is not a measurement; do not publish partial reps
		}
		return out, smp, nil, err
	}

	// A reply that ended too early is not a decode sample. Another prompt may get a longer one.
	for i := 0; i < perfExtraReps && e.sweepEnd == nil && wantsMoreDecode(out, it, reps); i++ {
		if e.Planner.Elapsed()+e.Planner.RepCost(it) > e.Planner.cap() || run(1) != nil {
			if ctx.Err() != nil {
				return out, smp, nil, ctx.Err()
			}
			break // what was measured stands
		}
	}

	// Depth-0 cold-start rule: the first rep is measured before the engine has fully settled even after
	// P2. If it is more than ~5% below the second, drop it and take one more. If the cap leaves no room
	// for the replacement, do not publish the cold sample.
	if it.Depth == 0 && len(out) >= 2 && firstRepCold(out, it) {
		if e.Planner.Elapsed()+e.Planner.RepCost(it) <= e.Planner.cap() {
			out, smp = out[1:], smp[1:]
			if err := run(1); err != nil {
				switch {
				case ctx.Err() != nil:
					return out, smp, nil, err
				case errors.Is(err, ErrCap):
					return out, smp, coldReasons(out, it), nil
				default:
					return nil, nil, nil, err // a failed replacement is not a measurement
				}
			}
		} else {
			return out, smp, coldReasons(out, it), nil
		}
	}

	// High-spread retry: stalled reps are not a property of the engine.
	extra := 0
	for spreadHigh(out, it) && extra < perfExtraReps && e.sweepEnd == nil {
		if e.Planner.Elapsed()+e.Planner.RepCost(it) > e.Planner.cap() {
			return out, smp, wildReasons(out, it, "time cap reached before an extra rep"), nil
		}
		if err := run(1); err != nil {
			if ctx.Err() != nil { // interrupted: let the runner classify the run
				return out, smp, nil, err
			}
			// The reps already taken are valid; a failed extra rep only leaves the spread unexplained.
			return out, smp, wildReasons(out, it, "request failed before an extra rep"), nil
		}
		extra++
	}
	out, smp = dropOneOutlier(out, smp, it)
	return out, smp, wildReasons(out, it, ""), nil
}

// wantsMoreDecode reports whether an item still lacks usable decode rates. A deep prompt is read again only when it
// gave none at all, because each read can take minutes.
func wantsMoreDecode(out []schema.Rep, it Item, reps int) bool {
	n := len(positiveRates(out, "tg"))
	return it.Kind == "tg" && n < reps || it.Kind == "pair" && n == 0
}

// steadyMetrics lists the rates of an item that should come out the same in every rep.
func steadyMetrics(it Item) []string {
	switch {
	case it.Kind == "pp", it.Kind == "pair" && it.TextVaries:
		return []string{"pp"}
	case it.Kind == "tg" && !it.TextVaries:
		return []string{"tg"}
	case it.Kind == "pair":
		return []string{"pp", "tg"}
	}
	return nil
}

func metricRate(r schema.Rep, metric string) float64 {
	pp, tg := Reported(r)
	if metric == "pp" {
		return pp
	}
	return tg
}

func positiveRates(reps []schema.Rep, metric string) []float64 {
	var vals []float64
	for _, r := range reps {
		if v := metricRate(r, metric); v > 0 {
			vals = append(vals, v)
		}
	}
	return vals
}

// spreadHigh reports whether any published rate has a high CV or a rep more than 2x away from the median.
func spreadHigh(reps []schema.Rep, it Item) bool {
	for _, m := range steadyMetrics(it) {
		vals := positiveRates(reps, m)
		if len(vals) < 2 {
			continue
		}
		if _, cv, ok := stats.CV(vals); ok && cv > perfSpreadCV {
			return true
		}
		med := medianOf(vals)
		for _, v := range vals {
			if med > 0 && (v > perfOutlierRatio*med || v < med/perfOutlierRatio) {
				return true
			}
		}
	}
	return false
}

// wildReasons returns a reason for every published metric whose spread is still too high.
func wildReasons(reps []schema.Rep, it Item, extra string) map[string]string {
	out := map[string]string{}
	for _, m := range steadyMetrics(it) {
		vals := positiveRates(reps, m)
		if len(vals) < 2 {
			continue
		}
		_, cv, ok := stats.CV(vals)
		if !ok {
			continue
		}
		med := medianOf(vals)
		wild := false
		for _, v := range vals {
			if med > 0 && (v > perfOutlierRatio*med || v < med/perfOutlierRatio) {
				wild = true
			}
		}
		if cv > perfSpreadCV || wild {
			reason := fmt.Sprintf("spread %.0f%% over %d reps (median %.1f tok/s)", cv*100, len(vals), med)
			if extra != "" {
				reason += "; " + extra
			}
			out[m] = reason
		}
	}
	return out
}

// firstRepCold reports whether the first depth-0 rep is materially below the second for any metric.
func firstRepCold(reps []schema.Rep, it Item) bool {
	return len(coldReasons(reps, it)) > 0
}

// coldReasons describes every depth-0 metric whose first rep is materially below the second.
func coldReasons(reps []schema.Rep, it Item) map[string]string {
	out := map[string]string{}
	if len(reps) < 2 {
		return out
	}
	for _, m := range steadyMetrics(it) {
		a, b := metricRate(reps[0], m), metricRate(reps[1], m)
		if a > 0 && b > 0 && a < perfD0ColdBelow*b {
			out[m] = fmt.Sprintf("first d0 rep %.1f tok/s is %.0f%% below the second; time cap reached before a replacement",
				a, (1-a/b)*100)
		}
	}
	return out
}

// dropOneOutlier removes the single rep furthest from the median when it is beyond perfOutlierRatio and
// at least two reps would remain. Samples stay aligned with their reps.
func dropOneOutlier(reps []schema.Rep, smp []Samples, it Item) ([]schema.Rep, []Samples) {
	if len(reps) < 3 {
		return reps, smp
	}
	worst, worstIdx := 1.0, -1
	for i, r := range reps {
		for _, m := range steadyMetrics(it) {
			v := metricRate(r, m)
			vals := positiveRates(reps, m)
			if v <= 0 || len(vals) < 2 {
				continue
			}
			med := medianOf(vals)
			if med <= 0 {
				continue
			}
			dev := math.Max(v/med, med/v)
			if dev > worst {
				worst, worstIdx = dev, i
			}
		}
	}
	if worstIdx < 0 || worst <= perfOutlierRatio {
		return reps, smp
	}
	out := append([]schema.Rep{}, reps[:worstIdx]...)
	out = append(out, reps[worstIdx+1:]...)
	if len(smp) == len(reps) {
		s := append([]Samples{}, smp[:worstIdx]...)
		s = append(s, smp[worstIdx+1:]...)
		return out, s
	}
	return out, smp
}

func (e *Env) recordPerf(it Item, reps []schema.Rep, smp []Samples, unstable map[string]string, check string, contaminated bool) {
	if len(reps) == 0 {
		return
	}
	// Native rejections are a property of the request, not of one derived test: record them once with
	// the item id (and the detail the schema has no field for) before aggregating.
	if issues := nativeIssues(smp, ""); len(issues) > 0 {
		e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
			fmt.Sprintf("perf %s: %s", it.ID, strings.Join(issues, "; ")))
	}
	add := func(pr schema.PerfResult, wantPP, wantTG bool) {
		annotateRequested(&pr, reps, it.GenTokens)
		if h := pr.IgnoreEOSHonored; wantTG && pr.TG != nil && h != nil && *h < 1 {
			e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
				fmt.Sprintf("perf %s: replies ended early (%s of %d tokens); the speed is from fewer tokens", pr.Test, genCounts(reps), it.GenTokens))
		}
		if it.Depth > 0 {
			pr.DepthActual = pr.PromptTokens
		}
		pr.ContaminationCheck, pr.Contaminated = check, contaminated
		metric := "pp"
		if wantTG {
			metric = "tg"
		}
		if why, bad := unstable[metric]; bad {
			// The spread survived the extra reps and the single-outlier discard: publishing the median
			// would report a stalled rep as the engine's rate. Keep the reps for audit, skip the test.
			reason := schema.SkipError
			if strings.Contains(why, "time cap") {
				reason = schema.SkipBudget
			}
			pr.Skipped = &reason
			pr.Repeatability = schema.RepUnstable
			if wantPP {
				pr.PP = nil
			} else {
				pr.TG = nil
			}
			e.Run.Skips = append(e.Run.Skips, schema.Skip{Test: pr.Test, Reason: reason})
			e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
				fmt.Sprintf("perf %s: unstable measurement after %d reps (%s); test skipped", pr.Test, len(reps), why))
			e.Run.Perf = append(e.Run.Perf, pr)
			return
		}
		if pr.CacheHit != nil && *pr.CacheHit {
			// The harness asked for a miss (cache_prompt:false / cache_salt / launch flag / nonce). If the
			// engine still served the prompt from a cache, the prevention failed: say so loudly rather than
			// letting the run look like a bad submission.
			cached := 0
			if pr.CachedTokens != nil {
				cached = *pr.CachedTokens
			}
			msg := fmt.Sprintf("perf %s: cache_hit: %d cached prompt tokens despite cache prevention; "+
				"this is a harness/engine-control bug, not a bad submission", pr.Test, cached)
			e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings, msg)
			e.Emit("item", "cache-check", msg, 0, 0)
		}
		if !usableRate(pr, wantPP, wantTG) {
			// No rep produced a positive rate: do not publish a 0 tok/s measurement. Reuse the
			// existing skip mechanism (reason "error") and put the detail in detection_warnings.
			reason := schema.SkipError
			pr.Skipped = &reason
			e.Run.Skips = append(e.Run.Skips, schema.Skip{Test: pr.Test, Reason: reason})
			e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
				fmt.Sprintf("perf %s: no usable %s rate; test skipped", pr.Test, metric))
		}
		e.Run.Perf = append(e.Run.Perf, pr)
	}
	switch it.Kind {
	case "pp":
		add(AggregateSamples(it.Tests[0], it.Depth, 1, reps, smp, true, false), true, false)
	case "tg":
		add(AggregateSamples(it.Tests[0], it.Depth, 1, reps, smp, false, true), false, true)
	case "pair":
		add(AggregateSamples(it.Tests[0], it.Depth, 1, reps, smp, true, false), true, false)
		add(AggregateSamples(it.Tests[1], it.Depth, 1, reps, smp, false, true), false, true)
	}
}

func genCounts(reps []schema.Rep) string {
	n := make([]int, len(reps))
	for i, r := range reps {
		n[i] = r.GenTokens
	}
	return joinInts(n)
}

// ConcItems builds P4 items (BENCHMARK_SPEC §6.4).
func ConcItems(def ProfileDef) []Item {
	var items []Item
	for i, c := range def.ConcLevels {
		items = append(items, Item{
			ID: fmt.Sprintf("conc_c%d", c), Tests: []string{fmt.Sprintf("conc_c%d", c)}, Kind: "conc",
			Conc: c, PromptTokens: 512, GenTokens: 256, Reps: 1, Required: c == 1, Priority: i,
		})
	}
	return items
}

// ConcPhase (P4).
type ConcPhase struct{}

func (ConcPhase) ID() string { return P4 }
func (ConcPhase) Run(ctx context.Context, e *Env) error {
	items := e.concItems()
	if len(items) == 0 {
		return nil
	}
	// Respect the engine's configured concurrency first. An engine set up for one request is not a
	// broken c=8 engine: running c=8 would measure its queue, not its concurrency, so report the
	// configuration limit and skip the rest (BENCHMARK_SPEC §6.4, suite 1.6).
	var slotSkipped []int
	if e.Slots > 0 {
		for _, it := range items {
			if it.Conc > e.Slots {
				slotSkipped = append(slotSkipped, it.Conc)
			}
		}
	}
	if len(slotSkipped) > 0 {
		line := fmt.Sprintf("concurrency: engine limit %d; c=%s skipped", e.Slots, joinInts(slotSkipped))
		e.Emit("item", "concurrency-limit", line, 0, len(items))
		e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
			"concurrency: limited by engine configuration (slots="+itoa(e.Slots)+"); c="+joinInts(slotSkipped)+" skipped")
	}
	handled := map[int]bool{}
	done := 0
	next := 0
	e.SetLeft(func() time.Duration {
		var d time.Duration
		for i, it := range items {
			if i >= next && !handled[i] && (e.Slots <= 0 || it.Conc <= e.Slots) && (e.MaxConcurrency <= 0 || it.Conc <= e.MaxConcurrency) {
				d += e.concCost(it.Conc)
			}
		}
		return d
	})
	for i, it := range items {
		if err := ctx.Err(); err != nil {
			return err
		}
		next = i
		it.Cost = e.concCost(it.Conc)
		if e.Slots > 0 && it.Conc > e.Slots {
			e.SkipTests("conc", it, schema.SkipSlots)
			e.Run.ConcurrencyPlan = append(e.Run.ConcurrencyPlan, schema.ConcurrencyPlan{C: it.Conc,
				Decision: schema.PlanSkip, Reason: schema.SkipSlots, Detail: fmt.Sprintf("engine limit %d", e.Slots)})
			handled[i] = true
			continue
		}
		if e.MaxConcurrency > 0 && it.Conc > e.MaxConcurrency {
			e.SkipTests("conc", it, schema.SkipRestricted)
			e.Run.ConcurrencyPlan = append(e.Run.ConcurrencyPlan, schema.ConcurrencyPlan{C: it.Conc,
				Decision: schema.PlanSkip, Reason: schema.SkipRestricted, Detail: fmt.Sprintf("--max-concurrency %d", e.MaxConcurrency)})
			e.Emit("item", it.ID, fmt.Sprintf("concurrency %d: skipped (--max-concurrency %d)", it.Conc, e.MaxConcurrency), done, len(items))
			handled[i] = true
			continue
		}
		// c=1 is never gated on an estimate: the model is already loaded and serving. Neither is a level within
		// the engine's own slots, or an engine whose KV pool is reserved up front: that memory is allocated.
		// Only an engine that does not say how many streams it holds gets the conservative preflight.
		if it.Conc >= 2 && e.Slots == 0 && !preallocatesKV(e.Run.Engine.Name) {
			if fit := e.fitsConcurrency(it.Conc); fit.Known && !fit.OK {
				e.SkipTests("conc", it, schema.SkipVRAM)
				e.Run.ConcurrencyPlan = append(e.Run.ConcurrencyPlan, schema.ConcurrencyPlan{C: it.Conc, EstGB: fit.NeedGB,
					Decision: schema.PlanSkip, Reason: schema.SkipVRAM, Detail: fit.Detail})
				e.Emit("item", it.ID, fitLine(fmt.Sprintf("concurrency %d", it.Conc), fit), done, len(items))
				handled[i] = true
				continue
			}
		}
		d := e.Planner.Plan(it, 0)
		if !d.Run {
			e.SkipTests("conc", it, d.Reason)
			e.Run.ConcurrencyPlan = append(e.Run.ConcurrencyPlan, schema.ConcurrencyPlan{C: it.Conc,
				Decision: schema.PlanSkip, Reason: d.Reason})
			handled[i] = true
			continue
		}
		done++
		e.Emit("item", it.ID, fmt.Sprintf("c=%d", it.Conc), done, len(items))
		err := e.runConc(ctx, it.Conc)
		if errors.Is(err, errNoDecode) { // the engine served the level, but its replies cannot be timed
			e.SkipTests("conc", it, schema.SkipError)
			e.Run.ConcurrencyPlan = append(e.Run.ConcurrencyPlan, schema.ConcurrencyPlan{C: it.Conc,
				Decision: schema.PlanFailed, Reason: schema.SkipError, Detail: err.Error()})
			e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings, fmt.Sprintf("concurrency %d: %v; not published", it.Conc, err))
			continue
		}
		if err == nil {
			e.Run.ConcurrencyPlan = append(e.Run.ConcurrencyPlan, schema.ConcurrencyPlan{C: it.Conc, Decision: schema.PlanRun})
			continue
		}
		if errors.Is(err, ErrCap) {
			return ErrCap
		}
		e.SkipTests("conc", it, schema.SkipError)
		e.Run.ConcurrencyPlan = append(e.Run.ConcurrencyPlan, schema.ConcurrencyPlan{C: it.Conc,
			Decision: schema.PlanFailed, Reason: schema.SkipError, Detail: err.Error()})
		for j := i + 1; j < len(items); j++ {
			if handled[j] {
				continue
			}
			e.SkipTests("conc", items[j], schema.SkipEngineLimit)
			e.Run.ConcurrencyPlan = append(e.Run.ConcurrencyPlan, schema.ConcurrencyPlan{C: items[j].Conc,
				Decision: schema.PlanSkip, Reason: schema.SkipEngineLimit, Detail: fmt.Sprintf("after c=%d failed", it.Conc)})
			handled[j] = true
		}
		e.Run.Complete = false
		msg := fmt.Sprintf("concurrency %d: failed (%v); higher levels skipped (engine_limit)", it.Conc, err)
		e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings, msg)
		e.Emit("item", it.ID, msg, done, len(items))
		return nil
	}
	return nil
}

// concCost predicts one level: prefill is serial; decode is assumed to degrade as c^0.7 until measured.
func (e *Env) concCost(c int) time.Duration {
	return e.Planner.ReqCost(512*c, 0) + time.Duration(256*pow07(float64(c))/e.Planner.TGRate(512)*float64(time.Second))
}

// concItems applies --concurrency (explicit levels) and returns ascending items.
func (e *Env) concItems() []Item {
	levels := e.Profile.ConcLevels
	if len(e.Concurrency) > 0 {
		levels = e.Concurrency
	}
	seen := map[int]bool{}
	var out []Item
	for _, c := range levels {
		if c <= 0 || seen[c] {
			continue
		}
		seen[c] = true
		out = append(out, Item{
			ID: fmt.Sprintf("conc_c%d", c), Tests: []string{fmt.Sprintf("conc_c%d", c)}, Kind: "conc",
			Conc: c, PromptTokens: 512, GenTokens: 256, Reps: 1, Required: c == 1,
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Conc < out[j].Conc })
	for i := range out {
		out[i].Priority = i
	}
	return out
}

func joinInts(xs []int) string {
	parts := make([]string, len(xs))
	for i, x := range xs {
		parts[i] = itoa(x)
	}
	return strings.Join(parts, ",")
}

func pow07(c float64) float64 {
	if c <= 1 {
		return 1
	}
	return math.Pow(c, 0.7)
}

func (e *Env) runConc(ctx context.Context, c int) error {
	var res schema.ConcurrencyResult
	run := func() error {
		var err error
		res, err = e.measureConc(ctx, c)
		return err
	}
	afford := func() bool {
		return e.Planner.Elapsed()+e.Planner.ReqCost(512*c, 0)+time.Duration(256/e.Planner.TGRate(512)*float64(time.Second))+idleMaxWait/10 <= e.Planner.cap()
	}
	check, contaminated, err := e.guarded(ctx, "conc", afford, run)
	if err != nil {
		return err
	}
	res.ContaminationCheck, res.Contaminated = check, contaminated
	if res.ConcurrencyNotReached {
		peak := 0
		if res.PeakInFlight != nil {
			peak = *res.PeakInFlight
		}
		msg := fmt.Sprintf("concurrency c=%d: engine served peak %d of %d; not published as a c=%d result",
			c, peak, c, c)
		e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings, msg)
	}
	e.Run.Concurrency = append(e.Run.Concurrency, res)
	return nil
}

// errNoDecode marks a concurrency level whose replies were too short, or miscounted, to give a decode speed.
var errNoDecode = errors.New("most replies give no decode speed")

// measureConc runs one concurrency level: c simultaneous streams, released together, each with its own
// 512-token prompt generating 256 tokens.
func (e *Env) measureConc(ctx context.Context, c int) (schema.ConcurrencyResult, error) {
	res := schema.ConcurrencyResult{C: c}
	texts := make([]string, c)
	ests := make([]int, c)
	for i := range texts {
		t, est, err := e.BuildDecodePrompt(ctx, 512, i)
		if err != nil {
			return res, err
		}
		texts[i], ests[i] = t, est
	}
	gctx := withSim(ctx, e.Clock.Now(), c)
	type out struct {
		rep   schema.Rep
		t0    time.Time
		tlast time.Time
		err   error
	}
	outs := make([]out, c)
	var peak peakTracker
	gauge := e.startGaugeSampler(ctx)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := 0; i < c; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-start // "launches are staggered by 0": all streams leave together
			// Counted in flight by Send from the first byte received until the last (§6.4).
			r, _, err := e.Send(withPeak(gctx, &peak), texts[i], ests[i], 256)
			if err != nil {
				outs[i].err = err
				return
			}
			outs[i].rep = Measure(r, MeasureOpts{PromptFallback: ests[i], Kind: "tg", Requested: 256})
			outs[i].t0, outs[i].tlast = r.T0, r.TLast
			if outs[i].tlast.IsZero() {
				outs[i].tlast = r.TFirst
			}
		}(i)
	}
	close(start)
	wg.Wait()
	enginePeak, haveGauge := gauge.Stop()
	var first, last time.Time
	var total int
	var decodeTokens int
	var decStart, decEnd time.Time
	var tgs, ttfts []float64
	for i, o := range outs {
		if o.err != nil {
			return res, o.err
		}
		if i == 0 || o.t0.Before(first) {
			first = o.t0
		}
		if o.tlast.After(last) {
			last = o.tlast
		}
		total += o.rep.GenTokens
		// The decode window of this request: first token to last, excluding prefill.  TGClient counts the gaps
		// between tokens (n-1), so the aggregate counts the same way and the two series agree at c=1.
		if n := o.rep.GenTokens - 1; n > 0 {
			decodeTokens += n
			firstTok := o.t0.Add(time.Duration(o.rep.TTFTms) * time.Millisecond)
			if decStart.IsZero() || firstTok.Before(decStart) {
				decStart = firstTok
			}
			if o.tlast.After(decEnd) {
				decEnd = o.tlast
			}
		}
		if _, tg := Reported(o.rep); tg > 0 {
			tgs = append(tgs, tg)
		}
		ttfts = append(ttfts, o.rep.TTFTms)
	}
	if len(tgs)*2 < c {
		return res, fmt.Errorf("%w (%d of %d usable)", errNoDecode, len(tgs), c)
	}
	wall := last.Sub(first).Seconds()
	// Aggregate throughput over the decode window, not the burst wall: the wall includes prefill, so at one
	// stream this figure came out *below* the per-stream p50 the same chart plots (80.6 vs 43.1 on the RTX 3070
	// run), which reads as a contradiction rather than as prefill.  At c=1 the two now agree by construction.
	if span := decEnd.Sub(decStart).Seconds(); decodeTokens > 0 && span > 0 {
		res.AggTG = float64(decodeTokens) / span
	} else if wall > 0 {
		res.AggTG = float64(total) / wall
	}
	pk := peak.Peak()
	res.PeakInFlight = &pk
	res.ConcurrencyNotReached = notReached(pk, c, enginePeak, haveGauge)
	if haveGauge {
		res.EnginePeakRunning = &enginePeak
	}
	res.TTFTP50, res.TTFTP99 = pctl(stats.Bootstrap(ttfts, 0.5, 0, bootstrapSeed("conc_ttft", uint64(c)))),
		pctl(stats.Bootstrap(ttfts, 0.99, 0, bootstrapSeed("conc_ttft99", uint64(c))))
	sort.Float64s(tgs)
	sort.Float64s(ttfts)
	res.StreamTGP50 = Percentile(tgs, 0.5)
	res.TTFTP50ms, res.TTFTP99ms = Percentile(ttfts, 0.5), Percentile(ttfts, 0.99)
	return res, nil
}
