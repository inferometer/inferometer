package runner

import (
	"context"
	"errors"
	"fmt"
	"net"
	"slices"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/checks"
)

// ScenarioPhase (P5, BENCHMARK_SPEC §6.5) runs the graded engine checks of suite/checks: a chat of several turns, which also gives
// the time to the first token per turn, tool calls and JSON of a fixed form. The quick profile runs one chat only.
type ScenarioPhase struct{}

func (ScenarioPhase) ID() string { return P5 }

const (
	chatScenario = "chat_multiturn" // the scenario entry with the times of the chat; its replies are the dialog check
	checkSuite   = 2                // the suite major whose cases this client runs

	// Rough sizes for time estimates. The turns of a chat are planned as if the engine read the whole conversation every time.
	turnPromptTokens, turnGenTokens = 750, 12
	toolPromptTokens, toolGenTokens = 450, 45
	jsonPromptTokens, jsonGenTokens = 450, 130

	chatContext = 1500 // tokens of the longest conversation with its last reply
)

func scenarioItems(e *Env) []Item {
	p := e.Planner
	chat := Item{ID: chatScenario, Kind: "scenario", Priority: 0, Required: true, Reps: checks.Dialogs, MinReps: 1,
		PromptTokens: chatContext, Cost: checks.DialogTurns * p.ReqCost(turnPromptTokens, turnGenTokens),
		Expect: func() time.Duration {
			return checks.DialogTurns * e.ChatCost(turnPromptTokens, turnGenTokens, checks.AnswerMaxTokens)
		}}
	if e.Profile.Name == schema.ProfileQuick {
		chat.Reps = 1
		return []Item{chat}
	}
	cases := func(id string) time.Duration { return time.Duration(checks.Count(checkSuite, id)) }
	return []Item{chat,
		{ID: schema.CheckToolCalls, Kind: "scenario", Priority: 1, Reps: 1, PromptTokens: toolPromptTokens, GenTokens: checks.ToolMaxTokens,
			Cost: cases(schema.CheckToolCalls) * p.ReqCost(toolPromptTokens, toolGenTokens),
			Expect: func() time.Duration {
				return cases(schema.CheckToolCalls) * e.ChatCost(toolPromptTokens, toolGenTokens, checks.ToolMaxTokens)
			}},
		{ID: schema.CheckJSONSchema, Kind: "scenario", Priority: 2, Reps: 1, PromptTokens: 2 * jsonPromptTokens, GenTokens: checks.JSONMaxTokens,
			Cost: cases(schema.CheckJSONSchema) * p.ReqCost(jsonPromptTokens, jsonGenTokens),
			Expect: func() time.Duration {
				return cases(schema.CheckJSONSchema) * e.ChatCost(jsonPromptTokens, jsonGenTokens, checks.JSONMaxTokens)
			}},
	}
}

// scenarioSplit separates the checks this engine can run from those it cannot, with the skip reason by id.
func scenarioSplit(e *Env) (runnable []Item, skipped map[string]string) {
	skipped = map[string]string{}
	caps := e.Adapter.Capabilities()
	for _, it := range scenarioItems(e) {
		switch {
		case it.ID == schema.CheckToolCalls && !caps.Tools, it.ID == schema.CheckJSONSchema && !caps.JSONSchema:
			skipped[it.ID] = schema.SkipUnsupported
			continue
		case e.NCtx > 0 && it.PromptTokens+it.GenTokens > e.NCtx:
			skipped[it.ID] = schema.SkipCtx
			continue
		}
		runnable = append(runnable, it)
	}
	return runnable, skipped
}

// skipCheck records why a check has no replies.
func (e *Env) skipCheck(it Item, reason string) {
	id := it.ID
	if id == chatScenario {
		e.Run.Scenarios = append(e.Run.Scenarios, schema.ScenarioResult{ID: id, Metrics: map[string]float64{}, Skipped: &reason})
		id = schema.CheckDialog
	}
	e.Run.EngineChecks = append(e.Run.EngineChecks, schema.EngineCheck{ID: id, Items: []schema.CheckItem{}, Skipped: &reason})
}

func (ScenarioPhase) Run(ctx context.Context, e *Env) error {
	runnable, skipped := scenarioSplit(e)
	for _, it := range scenarioItems(e) {
		if reason, ok := skipped[it.ID]; ok {
			e.SkipTests("scenario", it, reason)
		}
	}
	started := e.itemsLeft(e.withRoom(runnable))
	done := 0
	return e.Planner.Schedule(ctx, runnable,
		func(it Item, reps int) error {
			done++
			started(it)
			e.Emit("item", it.ID, it.ID, done, len(runnable))
			if it.ID == chatScenario {
				return e.runDialogs(ctx, reps)
			}
			return e.runCases(ctx, it)
		},
		func(it Item, reason string) { e.SkipTests("scenario", it, reason) })
}

// ask sends one request of a check. A refused or unfinished request is part of the reply; the error is for an engine that cannot
// be reached and for a run that was stopped.
func (e *Env) ask(ctx context.Context, req adapters.GenRequest) (schema.CheckReply, adapters.GenResult, error) {
	seed, off := 1234, false
	req.TopK, req.Seed = 1, &seed
	req.ForceThinking = &off // in every profile: the checks are about the engine, and thinking would only use up the limit
	send := func() (adapters.GenResult, error) {
		rctx, cancel := context.WithTimeout(ctx, 5*time.Minute+time.Duration(req.MaxTokens)*500*time.Millisecond)
		defer cancel()
		return e.Adapter.Complete(rctx, req)
	}
	res, err := send()
	if err == nil && res.FinishReason == "length" && strings.TrimSpace(res.Text) == "" && len(res.ToolCalls) == 0 && res.Reasoning != "" {
		req.MaxTokens += RetryAllowance
		var more adapters.GenResult
		if more, err = send(); err == nil {
			more.T0, more.TFirst = res.T0, res.TFirst // the wait for the first token was the first request's
			res = more
		}
	}
	var refused *adapters.HTTPError
	var ne net.Error
	var dial *net.OpError
	switch {
	case ctx.Err() != nil:
		return schema.CheckReply{}, res, ctx.Err()
	case errors.As(err, &refused):
		return schema.CheckReply{Error: schema.CheckErrHTTP}, res, nil
	case errors.Is(err, context.DeadlineExceeded), errors.As(err, &ne) && ne.Timeout():
		return schema.CheckReply{Error: schema.CheckErrTimeout}, res, nil
	case errors.As(err, &dial) && dial.Op == "dial": // nobody there any more
		return schema.CheckReply{}, res, err
	case err != nil, !res.Finished(): // the connection broke during the reply
		return schema.CheckReply{Error: schema.CheckErrTruncated}, res, nil
	}
	if e.Tele != nil {
		e.Tele.SetTokens(e.phase, completionTokens(res))
	}
	out := schema.CheckReply{Text: res.Text, Cut: res.FinishReason == "length"}
	for _, c := range res.ToolCalls {
		out.Calls = append(out.Calls, schema.CheckCall{Name: c.Function.Name, Arguments: c.Function.Arguments})
	}
	if strings.TrimSpace(out.Text) == "" && len(out.Calls) == 0 {
		out.Text = res.Reasoning // as in the tasks: some engines put the whole reply there (§8.3)
	}
	out.Cap()
	return out, res, nil
}

func userMessage(text string) []adapters.Message {
	return []adapters.Message{{Role: "user", Content: text}}
}

// askPlain sends the plain messages of the replies that need one to tell the engine from the model.
func (e *Env) askPlain(ctx context.Context, id string, items []schema.CheckItem, maxTokens int, message func(index int) string) error {
	for i := range items {
		it := &items[i]
		if !checks.NeedsPlain(checkSuite, id, it.Index, it.Reply) {
			continue
		}
		if e.Planner.CapReached() {
			return nil
		}
		r, _, err := e.ask(ctx, adapters.GenRequest{Messages: userMessage(message(it.Index)), MaxTokens: maxTokens})
		if err != nil {
			return err
		}
		it.Plain = &r
	}
	return nil
}

// runDialogs holds n conversations one after the other. The engine may reuse the conversation so far, as in a real chat.
func (e *Env) runDialogs(ctx context.Context, n int) error {
	check := schema.EngineCheck{ID: schema.CheckDialog}
	waits := make([][]float64, checks.DialogTurns) // time to the first token by turn
	for d := range n {
		if d > 0 && e.Planner.CapReached() {
			break
		}
		items, ttft, err := e.dialog(ctx, d)
		if err != nil {
			if errors.Is(err, errCheckCap) { // an unfinished chat has no result
				break
			}
			if d > 0 && ctx.Err() == nil { // keep the conversations that worked
				e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings, fmt.Sprintf("engine check dialog stopped after %d of %d chats: %v", d, n, err))
				break
			}
			return err
		}
		check.Items = append(check.Items, items...)
		for i, ms := range ttft {
			waits[i] = append(waits[i], ms)
		}
	}
	if err := e.askPlain(ctx, check.ID, check.Items, checks.AnswerMaxTokens, func(i int) string { return checks.DialogPlain(checkSuite, i) }); err != nil {
		return err
	}
	e.Run.EngineChecks = append(e.Run.EngineChecks, check)
	var series []float64
	for _, ms := range waits {
		if len(ms) == 0 {
			break
		}
		slices.Sort(ms)
		series = append(series, Percentile(ms, 0.5))
	}
	if len(series) > 0 {
		e.Run.Scenarios = append(e.Run.Scenarios, schema.ScenarioResult{ID: chatScenario, Series: map[string][]float64{"ttft_ms_by_turn": series},
			Metrics: map[string]float64{"ttft_first_ms": series[0], "ttft_last_ms": series[len(series)-1]}})
	}
	return nil
}

var errCheckCap = errors.New("time cap reached")

// dialog holds conversation d. A turn that fails ends it: the questions after it have the same failure.
func (e *Env) dialog(ctx context.Context, d int) (items []schema.CheckItem, ttft []float64, err error) {
	var msgs []adapters.Message
	failed := schema.CheckReply{}
	for i, text := range checks.DialogAt(checkSuite, d).Turns() {
		if d > 0 && e.Planner.CapReached() {
			return nil, nil, errCheckCap
		}
		question := i - (checks.DialogTurns - checks.DialogQuestions)
		if i == 0 {
			text = e.NextNonce() + "\n" + text // only here, so the first turn is new to every cache and the later ones can reuse it
		}
		r := failed
		if failed.Error == "" {
			limit := checks.NoteMaxTokens
			if question >= 0 {
				limit = checks.AnswerMaxTokens
			}
			msgs = append(msgs, adapters.Message{Role: "user", Content: text})
			var res adapters.GenResult
			if r, res, err = e.ask(ctx, adapters.GenRequest{Messages: msgs, MaxTokens: limit}); err != nil {
				return nil, nil, err
			}
			if r.Error != "" {
				failed = r
			} else {
				ttft = append(ttft, Measure(res, MeasureOpts{}).TTFTms)
			}
			reply := r.Text
			if strings.TrimSpace(reply) == "" {
				reply = "OK"
			}
			msgs = append(msgs, adapters.Message{Role: "assistant", Content: reply})
		}
		if question >= 0 {
			items = append(items, schema.CheckItem{Index: d*checks.DialogQuestions + question, Reply: r})
		}
	}
	return items, ttft, nil
}

// runCases runs the tool calls or the JSON cases. An engine that refuses every one of them was not started with the feature.
func (e *Env) runCases(ctx context.Context, it Item) error {
	var request func(i int) adapters.GenRequest
	plain := checks.ToolPlain
	if it.ID == schema.CheckToolCalls {
		tools := checks.Tools()
		request = func(i int) adapters.GenRequest {
			return adapters.GenRequest{Messages: userMessage(checks.ToolRequest(i)), Tools: tools}
		}
	} else {
		plain = func(i int) string { return checks.JSONRequest(checkSuite, i) }
		request = func(i int) adapters.GenRequest {
			return adapters.GenRequest{Messages: userMessage(plain(i)), ResponseFormat: checks.ResponseFormat(checkSuite, i)}
		}
	}
	check := schema.EngineCheck{ID: it.ID}
	refused := 0
	for i := range checks.Count(checkSuite, it.ID) {
		if e.Planner.CapReached() { // part of a check has no result
			e.SkipTests("scenario", it, schema.SkipBudget)
			return nil
		}
		req := request(i)
		req.MaxTokens = it.GenTokens
		r, _, err := e.ask(ctx, req)
		if err != nil {
			return err
		}
		if r.Error == schema.CheckErrHTTP {
			refused++
		}
		check.Items = append(check.Items, schema.CheckItem{Index: i, Reply: r})
	}
	if refused == len(check.Items) {
		e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings, fmt.Sprintf("engine check %s skipped: the engine refused every request", it.ID))
		e.SkipTests("scenario", it, schema.SkipUnsupported)
		return nil
	}
	if err := e.askPlain(ctx, it.ID, check.Items, it.GenTokens, plain); err != nil {
		return err
	}
	e.Run.EngineChecks = append(e.Run.EngineChecks, check)
	return nil
}
