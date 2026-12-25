package runner

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/drafting"
	"github.com/inferometer/inferometer/suite/textspeed"
)

// Decode speed by kind of text (BENCHMARK_SPEC §6.7). A drafting engine guesses the next tokens, so its speed depends on
// how predictable the text is: one decode number does not describe it.

const (
	// minTimedChunks is the fewest stream chunks a timed reply may arrive in. An engine or proxy that holds text back and
	// sends it in a few pieces does not show when the tokens were written. It is low because a drafter that is right for
	// dozens of tokens in a row also needs only a few.
	minTimedChunks = 4
	// maxThinkingShare is the most reasoning a reply may contain and still count as its kind of text.
	maxThinkingShare = 0.05
	// textPromptTokens is the rough length of a text-speed prompt with its chat template, for time estimates.
	textPromptTokens = 130
)

// TimeReply returns how fast a reply was written, or nil when that can't be told: the engine did not count the tokens,
// the reply is short, it contains reasoning, or it did not arrive as a stream. inFlight is the most requests the client
// had open while the reply was written.
func TimeReply(r adapters.GenResult, inFlight int) *schema.ReplyTiming {
	n, d := r.CompletionTokens, r.TLast.Sub(r.TFirst)
	if n < schema.MinTimedTokens || d <= 0 || len(r.Chunks) < minTimedChunks || thinks(r) {
		return nil
	}
	rate := float64(n-1) / d.Seconds()
	if rate > MaxNativeTG || (r.Native != nil && nativeRateIssue("tg", r.Native.TGTokPerSec, rate, float64(n-1)) != "") {
		return nil // the arrival times contradict the engine's own timer: something in between held the text back
	}
	return &schema.ReplyTiming{GenTokens: n, DecodeMs: ms(d.Seconds()), InFlight: max(1, inFlight), Draft: r.Draft}
}

// thinks reports whether a noticeable part of a reply is reasoning, in its own field or in the text.
func thinks(r adapters.GenResult) bool {
	return float64(r.ReasoningTokens) > maxThinkingShare*float64(completionTokens(r)) ||
		strings.HasPrefix(strings.TrimSpace(r.Text), "<think")
}

// Drafting is what is known about drafting so far, by the rule the server uses too.
func (e *Env) Drafting() drafting.Answer {
	ev := drafting.OfEngine(&e.Run.Engine)
	if e.busy != nil {
		if c := e.busy.Drafts(); c != nil {
			ev.Counts = c
		}
	}
	return drafting.Decide(ev)
}

// settleDrafting writes the answer and its evidence into the run. With ask it first asks the engine again: a server that
// only counts drafted tokens has nothing to say when it has just started.
func (e *Env) settleDrafting(ctx context.Context, ask bool) {
	eng := &e.Run.Engine
	d := eng.Drafting
	if d == nil {
		d = &schema.Drafting{}
	}
	if r, ok := e.engine.(adapters.DraftingReporter); ok && ask && ctx.Err() == nil {
		// A yes is never taken back: the engine drafted at some point of this run.
		if v := r.ReportsDrafting(ctx); v != nil && (d.Reported == nil || *v) {
			d.Reported = v
		}
	}
	if e.busy != nil {
		if c := e.busy.Drafts(); c != nil {
			d.Counts = c
		}
	}
	eng.Drafting = d
	drafting.Settle(eng)
}

// TextSpeedPhase (P3c) times one fixed reply per kind of text, one at a time: always in the full profile, in the others
// only when the engine drafts, because without drafting every kind of text decodes at the same speed.
type TextSpeedPhase struct{}

func (TextSpeedPhase) ID() string { return P3c }

func textSpeedWanted(e *Env) bool { return e.Profile.Name == schema.ProfileFull || e.Drafting().On() }

// Estimate implements Estimator.
func (TextSpeedPhase) Estimate(e *Env) (PhaseEstimate, bool) {
	est := PhaseEstimate{OwnTime: true}
	if textSpeedWanted(e) {
		est.Time = time.Duration(len(textspeed.Prompts())) * e.Planner.ReqCost(textPromptTokens, textspeed.GenTokens)
	}
	return est, true
}

func (TextSpeedPhase) Run(ctx context.Context, e *Env) error {
	if !textSpeedWanted(e) {
		return nil
	}
	return e.measureTexts(ctx)
}

// SuspectPhase (P7b) looks at the task answers of an engine that is not known to draft. When some kinds of text were clearly
// faster than others, it runs the fixed test, unless P3c did, and records a suspicion if that agrees. The run is never
// counted as drafting because of its speed.
type SuspectPhase struct{}

func (SuspectPhase) ID() string { return P7b }

// Estimate implements Estimator. The test runs in few runs, so it is not announced.
func (SuspectPhase) Estimate(*Env) (PhaseEstimate, bool) { return PhaseEstimate{OwnTime: true}, true }

func (SuspectPhase) Run(ctx context.Context, e *Env) error {
	if a := e.Drafting(); a.On() || a.By == schema.DraftingByEngine || a.By == schema.DraftingByCounts {
		return nil // settled by the engine itself; a command can leave out a config file or an environment variable
	}
	tasks, ok := textspeed.TaskGap(textspeed.Summary(e.Run))
	if !ok {
		return nil
	}
	if len(e.Run.TextSpeed) == 0 {
		if err := e.measureTexts(ctx); err != nil {
			return err
		}
	}
	if e.Drafting().On() { // the test itself brought the proof
		return nil
	}
	if texts, ok := textspeed.TestGap(textspeed.Summary(e.Run)); ok {
		if e.Run.Engine.Drafting == nil {
			e.Run.Engine.Drafting = &schema.Drafting{State: schema.DraftingUnknown}
		}
		e.Run.Engine.Drafting.Suspected = &schema.DraftingSuspicion{Tasks: tasks, Texts: texts}
	}
	return nil
}

// measureTexts runs the fixed test.
func (e *Env) measureTexts(ctx context.Context) error {
	e.Planner.BeginExtra() // on its own time: no other measurement is dropped to make room for it
	defer e.Planner.EndExtra()
	prompts := textspeed.Prompts()
	next := 0
	e.SetLeft(func() time.Duration {
		return time.Duration(len(prompts)-next) * e.Planner.ReqCost(textPromptTokens, textspeed.GenTokens)
	})
	for i, p := range prompts {
		if err := ctx.Err(); err != nil {
			return err
		}
		next = i
		e.Emit("item", p.Kind, "speed of "+p.Kind+" text", i+1, len(prompts))
		res := e.measureText(ctx, p)
		if err := ctx.Err(); err != nil {
			return err
		}
		e.Run.TextSpeed = append(e.Run.TextSpeed, res)
	}
	return nil
}

// measureText times the reply to one prompt. It is asked once: a drafter that learns from earlier text would draft a
// second, identical reply far better than the first.
func (e *Env) measureText(ctx context.Context, p textspeed.Prompt) schema.TextSpeed {
	out := schema.TextSpeed{Kind: p.Kind, Reps: []schema.Rep{}, TimingSource: "client"}
	skip := func(reason, why string) schema.TextSpeed {
		test := "text_speed:" + p.Kind
		out.Skipped, out.TG = &reason, nil
		e.Run.Skips = append(e.Run.Skips, schema.Skip{Test: test, Reason: reason})
		if why != "" {
			e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings, test+" skipped: "+why)
		}
		return out
	}
	if e.NCtx > 0 && textPromptTokens+textspeed.GenTokens > e.NCtx {
		return skip(schema.SkipCtx, "")
	}
	seed := 1234
	var r adapters.GenResult
	check, contaminated, err := e.guarded(ctx, "text_speed:"+p.Kind, func() bool { return true }, func() (err error) {
		// No ignore_eos: text written past the natural end is repetitive, which is exactly what this test must not measure.
		r, err = e.sendUncached(ctx, adapters.GenRequest{
			Messages: []adapters.Message{{Role: "user", Content: p.Text}}, MaxTokens: textspeed.GenTokens, TopK: 1, Seed: &seed})
		return err
	})
	if err != nil {
		return skip(schema.SkipError, err.Error())
	}
	rep, smp := MeasureSamples(r, MeasureOpts{Kind: "tg"})
	agg := AggregateSamples("text_speed:"+p.Kind, 0, 1, []schema.Rep{rep}, []Samples{smp}, false, true)
	out.PromptTokens, out.GenTokens, out.Reps, out.TG, out.TimingSource = agg.PromptTokens, agg.GenTokens, agg.Reps, agg.TG, agg.TimingSource
	out.CachedTokens, out.CacheHit, out.Draft = agg.CachedTokens, agg.CacheHit, r.Draft
	out.Contaminated, out.ContaminationCheck = contaminated, check
	switch {
	case r.CompletionTokens <= 0:
		return skip(schema.SkipUnsupported, "the engine does not report how many tokens it wrote")
	case thinks(r):
		return skip(schema.SkipThinking, "the model wrote reasoning first although thinking was turned off")
	case r.CompletionTokens < schema.MinTimedTokens:
		return skip(schema.SkipTooShort, fmt.Sprintf("the model stopped after %d tokens", r.CompletionTokens))
	case TimeReply(r, 1) == nil || agg.TG == nil:
		return skip(schema.SkipUnsupported, "the reply did not arrive as a steady stream")
	}
	return out
}
