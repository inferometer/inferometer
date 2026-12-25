package runner

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/prompt"
	"github.com/inferometer/inferometer/schema"
)

// ScenarioPhase (P5, BENCHMARK_SPEC §6.5). agent_tools needs the engine profile to declare tool support
// (Caps.Tools) and GenResult.ToolCalls (adapters parse message.tool_calls and its streamed deltas).
type ScenarioPhase struct{}

func (ScenarioPhase) ID() string { return P5 }

func scenarioItems(e *Env) []Item {
	p := e.Planner
	items := []Item{
		{ID: "chat_multiturn", Kind: "scenario", Priority: 0, Required: true, Reps: 1, Cost: 6 * p.ReqCost(1200, 150)},
		{ID: "rag_long", Kind: "scenario", Priority: 1, Reps: 1, PromptTokens: 8192, GenTokens: 64},
		{ID: "summarize", Kind: "scenario", Priority: 2, Reps: 1, PromptTokens: 4096, GenTokens: 256},
		{ID: "json_constrained", Kind: "scenario", Priority: 3, Reps: 1, Cost: 2 * p.ReqCost(120, 128)},
		{ID: "agent_tools", Kind: "scenario", Priority: 4, Reps: 1, Cost: 5 * p.ReqCost(3200, 128)},
	}
	if e.Profile.Name == schema.ProfileQuick {
		items = items[:1]
	}
	return items
}

// scenarioSplit separates the scenarios this engine can run from those it cannot, with the skip reason by id.
func scenarioSplit(e *Env) (runnable []Item, skipped map[string]string) {
	skipped = map[string]string{}
	caps := e.Adapter.Capabilities()
	for _, it := range scenarioItems(e) {
		switch {
		case it.ID == "agent_tools" && !caps.Tools, it.ID == "json_constrained" && !caps.JSONSchema:
			skipped[it.ID] = schema.SkipUnsupported
			continue
		case it.PromptTokens > 0 && e.NCtx > 0 && it.PromptTokens+it.GenTokens > e.NCtx:
			skipped[it.ID] = schema.SkipCtx
			continue
		}
		runnable = append(runnable, it)
	}
	return runnable, skipped
}

func (ScenarioPhase) Run(ctx context.Context, e *Env) error {
	runnable, skipped := scenarioSplit(e)
	for _, it := range scenarioItems(e) {
		if reason, ok := skipped[it.ID]; ok {
			e.SkipTests("scenario", it, reason)
		}
	}
	started := e.itemsLeft(runnable)
	done := 0
	return e.Planner.Schedule(ctx, runnable,
		func(it Item, _ int) error {
			done++
			started(it)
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
			if _, tg := Reported(rep); tg > 0 {
				tgs = append(tgs, tg)
			}
			reply := res.Text
			if reply == "" {
				reply = "Understood."
			}
			msgs = append(msgs, adapters.Message{Role: "assistant", Content: reply})
		}
		out.Series = map[string][]float64{"ttft_ms_by_turn": ttfts}
		out.Metrics["ttft_first_ms"] = ttfts[0]
		out.Metrics["ttft_last_ms"] = ttfts[len(ttfts)-1]
		if len(tgs) > 0 {
			sort.Float64s(tgs)
			out.Metrics["tg_median"] = Percentile(tgs, 0.5)
		}
	case "rag_long", "summarize":
		res, est, err := e.chatPrompt(ctx, it)
		if err != nil {
			return out, err
		}
		rep := Measure(res, MeasureOpts{PromptFallback: est})
		_, tg := Reported(rep)
		out.Metrics["ttft_ms"], out.Metrics["e2e_ms"] = rep.TTFTms, rep.E2Ems
		if tg > 0 {
			out.Metrics["tg"] = tg
		}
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
	case "agent_tools":
		// BENCHMARK_SPEC §6.5: a 3k-token system prompt plus a tool schema, then 5 sequential tool-call
		// rounds. A round counts as valid when the engine returns a tool call whose arguments parse as
		// JSON and carry the required string field. The long system prompt is tool-focused (repeated
		// usage rules): an unrelated-prose filler let the model answer in text or continue the prose on
		// some seeds, which measured distraction instead of tool calling.
		var sb strings.Builder
		sb.WriteString("You are a weather assistant. Always answer by calling the get_weather tool.")
		for k := 1; sb.Len() < 11500; k++ {
			fmt.Fprintf(&sb, "\n\nRule %d: The weather assistant answers only by calling the get_weather tool, "+
				"passing the city name and optionally the unit (c or f). It never invents forecasts, never replies "+
				"with prose and never writes code; when the user names a city, call get_weather with that city.", k)
		}
		sb.WriteString("\n\nYou are a weather assistant. Always answer by calling the get_weather tool.")
		sys := e.NextNonce() + "\n" + sb.String()
		tools := []any{map[string]any{
			"type": "function",
			"function": map[string]any{
				"name":        "get_weather",
				"description": "Get the current weather for a city.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"city": map[string]any{"type": "string", "description": "City name"},
						"unit": map[string]any{"type": "string", "enum": []string{"c", "f"}},
					},
					"required":             []string{"city"},
					"additionalProperties": false,
				},
			},
		}}
		msgs := []adapters.Message{
			{Role: "system", Content: sys},
			{Role: "user", Content: "What is the weather in Kyoto, Japan? Call the get_weather tool."},
		}
		cities := []string{"Kyoto, Japan", "Reykjavik, Iceland", "Nairobi, Kenya", "Valparaiso, Chile", "Hobart, Australia"}
		var e2es []float64
		valid, rounds := 0, 0
		for i, city := range cities {
			if i > 0 {
				msgs = append(msgs, adapters.Message{Role: "user", Content: "Now the weather in " + city + "? Call the get_weather tool."})
			}
			res, err := e.chat(ctx, msgs, 128, func(r *adapters.GenRequest) { r.Tools = tools })
			if err != nil {
				return out, err
			}
			e2es = append(e2es, Measure(res, MeasureOpts{}).E2Ems)
			rounds++
			if len(res.ToolCalls) == 0 {
				break // no assistant turn to continue from; the rate records the failure
			}
			call := res.ToolCalls[0]
			var args struct {
				City string `json:"city"`
				Unit string `json:"unit"`
			}
			if json.Unmarshal([]byte(call.Function.Arguments), &args) == nil && args.City != "" {
				valid++
			}
			if call.ID == "" || call.Function.Name == "" {
				break
			}
			msgs = append(msgs, adapters.Message{Role: "assistant", Content: res.Text, ToolCalls: []adapters.ToolCall{call}})
			msgs = append(msgs, adapters.Message{
				Role: "tool", ToolCallID: call.ID,
				Content: `{"temp_c": 18, "conditions": "clear", "city": "` + city + `"}`,
			})
		}
		out.Series = map[string][]float64{"e2e_ms_by_round": e2es}
		out.Metrics["rounds"] = float64(rounds)
		out.Metrics["tool_call_rate"] = float64(valid) / float64(len(cities))
		if len(e2es) > 0 {
			sum := 0.0
			for _, v := range e2es {
				sum += v
			}
			out.Metrics["e2e_ms"] = sum / float64(len(e2es))
		}
		if valid < len(cities) {
			e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings,
				fmt.Sprintf("scenario agent_tools: %d of %d rounds returned a valid tool call", valid, len(cities)))
		}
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
