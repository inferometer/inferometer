package runner

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/prompt"
	"github.com/inferometer/inferometer/schema"
)

// ScenarioPhase (P5, BENCHMARK_SPEC §6.5). agent_tools is recorded as unsupported until
// GenResult exposes tool calls (gap, see package notes).
type ScenarioPhase struct{}

func (ScenarioPhase) ID() string { return P5 }

func scenarioItems(e *Env) []Item {
	p := e.Planner
	items := []Item{
		{ID: "chat_multiturn", Kind: "scenario", Priority: 0, Required: true, Reps: 1, Cost: 6 * p.ReqCost(1200, 150)},
		{ID: "rag_long", Kind: "scenario", Priority: 1, Reps: 1, PromptTokens: 8192, GenTokens: 64},
		{ID: "summarize", Kind: "scenario", Priority: 2, Reps: 1, PromptTokens: 4096, GenTokens: 256},
		{ID: "json_constrained", Kind: "scenario", Priority: 3, Reps: 1, Cost: 2 * p.ReqCost(120, 128)},
		{ID: "agent_tools", Kind: "scenario", Priority: 4, Reps: 1},
	}
	if e.Profile.Name == schema.ProfileQuick {
		items = items[:1]
	}
	return items
}

func (ScenarioPhase) Run(ctx context.Context, e *Env) error {
	var runnable []Item
	caps := e.Adapter.Capabilities()
	for _, it := range scenarioItems(e) {
		switch {
		case it.ID == "agent_tools", it.ID == "json_constrained" && !caps.JSONSchema:
			e.SkipTests("scenario", it, schema.SkipUnsupported)
			continue
		case it.PromptTokens > 0 && e.NCtx > 0 && it.PromptTokens+it.GenTokens > e.NCtx:
			e.SkipTests("scenario", it, schema.SkipCtx)
			continue
		}
		runnable = append(runnable, it)
	}
	done := 0
	return e.Planner.Schedule(ctx, runnable,
		func(it Item, _ int) error {
			done++
			e.Emit("item", it.ID, it.ID, done, len(runnable))
			res, err := e.runScenario(ctx, it)
			if err != nil {
				return err
			}
			e.Run.Scenarios = append(e.Run.Scenarios, res)
			return nil
		},
		func(it Item, reason string) { e.SkipTests("scenario", it, reason) })
}

func (e *Env) chat(ctx context.Context, msgs []adapters.Message, gen int, extra func(*adapters.GenRequest)) (adapters.GenResult, error) {
	req := adapters.GenRequest{Messages: msgs, MaxTokens: gen, MinTokens: gen, IgnoreEOS: true, Temperature: 0, TopK: 1}
	if extra != nil {
		extra(&req)
	}
	res, err := e.Adapter.Complete(ctx, req)
	if err == nil && e.Tele != nil {
		e.Tele.SetTokens(e.phase, completionTokens(res))
	}
	return res, err
}

func (e *Env) runScenario(ctx context.Context, it Item) (schema.ScenarioResult, error) {
	out := schema.ScenarioResult{ID: it.ID, Metrics: map[string]float64{}}
	switch it.ID {
	case "chat_multiturn":
		msgs := []adapters.Message{{Role: "system", Content: prompt.SystemPrompt}}
		var ttfts, tgs []float64
		for turn := 0; turn < 6; turn++ {
			text, _, err := e.BuildPrompt(ctx, 100, "prose")
			if err != nil {
				return out, err
			}
			if turn > 0 { // nonce only on the first turn so the prefix is reused
				text = text[indexAfterNonce(text):]
			}
			msgs = append(msgs, adapters.Message{Role: "user", Content: text})
			res, err := e.chat(ctx, msgs, 150, nil)
			if err != nil {
				return out, err
			}
			rep := Measure(res, MeasureOpts{})
			ttfts = append(ttfts, rep.TTFTms)
			_, tg := Reported(rep)
			tgs = append(tgs, tg)
			reply := res.Text
			if reply == "" {
				reply = "Understood."
			}
			msgs = append(msgs, adapters.Message{Role: "assistant", Content: reply})
		}
		out.Series = map[string][]float64{"ttft_ms_by_turn": ttfts}
		out.Metrics["ttft_first_ms"] = ttfts[0]
		out.Metrics["ttft_last_ms"] = ttfts[len(ttfts)-1]
		sort.Float64s(tgs)
		out.Metrics["tg_median"] = Percentile(tgs, 0.5)
	case "rag_long", "summarize":
		res, est, err := e.chatPrompt(ctx, it)
		if err != nil {
			return out, err
		}
		rep := Measure(res, MeasureOpts{PromptFallback: est})
		_, tg := Reported(rep)
		out.Metrics["ttft_ms"], out.Metrics["e2e_ms"], out.Metrics["tg"] = rep.TTFTms, rep.E2Ems, tg
		out.Metrics["prompt_tokens"] = float64(rep.PromptTokens)
	case "json_constrained":
		ask := []adapters.Message{{Role: "user", Content: e.NextNonce() + "\nReturn a JSON object with a string field name and an integer field n describing any fictional person."}}
		schemaJSON := json.RawMessage(`{"type":"json_schema","json_schema":{"name":"p","schema":{"type":"object","properties":{"name":{"type":"string"},"n":{"type":"integer"}},"required":["name","n"],"additionalProperties":false},"strict":true}}`)
		plain, err := e.chat(ctx, ask, 128, nil)
		if err != nil {
			return out, err
		}
		gram, err := e.chat(ctx, ask, 128, func(r *adapters.GenRequest) {
			r.ResponseFormat = schemaJSON
			r.MinTokens, r.IgnoreEOS = 0, false
		})
		if err != nil {
			return out, err
		}
		_, tp := Reported(Measure(plain, MeasureOpts{}))
		_, tgm := Reported(Measure(gram, MeasureOpts{}))
		out.Metrics["tg_plain"] = tp
		// A grammar-constrained reply that reports no tokens is not a rate of 0 tok/s: publishing 0
		// would rank as an infinitely slow engine. Omit the metric and record why.
		if tgm > 0 {
			out.Metrics["tg_grammar"] = tgm
		} else {
			e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
				"scenario json_constrained: grammar decode rate unavailable (engine reported no tokens); tg_grammar omitted")
		}
		v := 0.0
		if json.Valid([]byte(gram.Text)) {
			v = 1
		}
		out.Metrics["valid"] = v
	default:
		return out, fmt.Errorf("unknown scenario %q", it.ID)
	}
	return out, nil
}

func indexAfterNonce(s string) int {
	for i := 0; i < len(s); i++ {
		if s[i] == '\n' {
			return i + 1
		}
	}
	return 0
}

func (e *Env) chatPrompt(ctx context.Context, it Item) (adapters.GenResult, int, error) {
	text, est, err := e.BuildPrompt(ctx, it.PromptTokens, "prose")
	if err != nil {
		return adapters.GenResult{}, 0, err
	}
	if it.ID == "rag_long" {
		text += "\n\nQuestion: Who is mentioned most often in the text above?"
	} else {
		text = "Summarize the following document.\n\n" + text
	}
	res, err := e.chat(ctx, []adapters.Message{{Role: "user", Content: text}}, it.GenTokens, nil)
	return res, est, err
}
