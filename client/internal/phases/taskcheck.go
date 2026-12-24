package phases

import (
	"context"
	"errors"
	"fmt"
	"hash/fnv"
	"log/slog"
	"net"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/tasks"
)

// Harness-error kinds recorded in schema.TaskItem.ErrorKind (BENCHMARK_SPEC §8.3).
const (
	errKindHTTP      = "http"
	errKindTimeout   = "timeout"
	errKindTruncated = "truncated"
)

// itemTimeout bounds one task request so a hung engine becomes a timeout error instead of stalling the phase.
const itemTimeout = 5 * time.Minute

// classifyErr maps a request failure to a harness-error kind.
func classifyErr(err error) string {
	var ne net.Error
	switch {
	case errors.Is(err, context.DeadlineExceeded), errors.As(err, &ne) && ne.Timeout():
		return errKindTimeout
	case isHTTPStatus(err):
		return errKindHTTP
	case strings.Contains(err.Error(), "stream"), strings.Contains(err.Error(), "unexpected EOF"), strings.Contains(err.Error(), "decode ndjson"):
		return errKindTruncated // stream cut off or an engine error mid-stream
	}
	return errKindHTTP // connection refused / reset and other transport failures
}

func isHTTPStatus(err error) bool {
	var he *adapters.HTTPError
	return errors.As(err, &he)
}

// gradeTask turns one finished request into a TaskItem with two-sided grading, the reasoning-only flag and
// the answer channel. Suite 1.7: when content is empty but the engine returned reasoning text, the reasoning
// is graded and the item is labelled answer_channel "reasoning" instead of being silently scored wrong.
// Grading uses ti.Output, the capped text that is uploaded: ClientCorrect and ForbiddenHit must describe the
// evidence the server re-grades, not the full in-memory reply.
func gradeTask(it tasks.Item, r adapters.GenResult, ctrl []string) schema.TaskItem {
	ti := schema.TaskItem{Family: it.Family, Index: it.Index, Difficulty: it.Difficulty,
		Output: capUTF8(r.Text, schema.MaxOutputBytes), ReasoningTokens: r.ReasoningTokens, Forbidden: it.Forbidden}
	if !r.Finished() { // no finish reason / [DONE] / done: the stream was cut off (§8.3), whatever text arrived
		ti.Output, ti.Errored, ti.ErrorKind = "", true, errKindTruncated
		return ti
	}
	answer := ti.Output
	if strings.TrimSpace(answer) == "" && strings.TrimSpace(r.Reasoning) != "" {
		answer = capUTF8(r.Reasoning, schema.MaxOutputBytes)
		ti.Output = answer
		ti.AnswerChannel = schema.AnswerChannelReasoning
	}
	major, minor := suiteVersion()
	ti.ClientCorrect, ti.ForbiddenHit = tasks.GradeTwoSidedAt(major, minor, it, answer, ctrl)
	ti.AnswerInReasoning = r.Text == "" && r.Reasoning != ""
	return ti
}

// erroredTask records a harness error (excluded from the denominator).
func erroredTask(it tasks.Item, err error) schema.TaskItem {
	return schema.TaskItem{Family: it.Family, Index: it.Index, Difficulty: it.Difficulty,
		Errored: true, ErrorKind: classifyErr(err), Forbidden: it.Forbidden}
}

// summarize builds the per-family summaries: errored items count only in Errors, never in N.
func summarize(items []schema.TaskItem) map[string]schema.TaskSummary {
	out := map[string]schema.TaskSummary{}
	for _, r := range items {
		s := out[r.Family]
		switch {
		case r.Errored:
			s.Errors++
		default:
			s.N++
			if r.ClientCorrect {
				s.Correct++
			}
			if r.AnswerInReasoning {
				s.AnswerInReasoning++
			}
			if r.AnswerChannel == schema.AnswerChannelReasoning {
				s.ReasoningChannel++
			}
			if r.TruncatedRetry {
				s.TruncatedRetry++
			}
		}
		out[r.Family] = s
	}
	return out // Accuracy stays nil: MarshalJSON writes Correct/N, or null when N == 0
}

// controlTokens returns the model's chat-template control tokens: from the engine when it exposes them,
// else the generic list (fail soft, never an error).
func controlTokens(ctx context.Context, ad adapters.Adapter) []string {
	if cr, ok := ad.(adapters.ControlTokenReader); ok {
		toks, err := cr.ControlTokens(ctx)
		if err == nil && len(toks) > 0 {
			return toks
		}
		slog.Info("control tokens unavailable from engine, using generic list", "err", err)
	}
	return adapters.MergeControlTokens(adapters.DefaultControlTokens)
}

// ---------- Chat-template checks (BENCHMARK_SPEC §8.4) ----------

// templatePairs per structure: 2 in standard, 4 in full (each pair is 2 short requests).
func templatePairsFor(p schema.Profile) int {
	if p == schema.ProfileFull {
		return 4
	}
	return 2
}

const templatePromptTokens = 90 // rough prompt size used for the budget estimate

var lookupBadgeTool = map[string]any{"type": "function", "function": map[string]any{
	"name": "lookup_badge", "description": "Look up the badge number registered for a desk.",
	"parameters": map[string]any{"type": "object", "properties": map[string]any{"desk": map[string]any{"type": "integer"}}, "required": []string{"desk"}},
}}

func toMessages(ms []tasks.TemplateMsg) []adapters.Message {
	out := make([]adapters.Message, 0, len(ms))
	for _, m := range ms {
		am := adapters.Message{Role: m.Role, Content: m.Content}
		if m.ToolName != "" {
			am.ToolCalls = []adapters.ToolCall{{ID: m.ToolCallID, Type: "function",
				Function: adapters.ToolFunction{Name: m.ToolName, Arguments: m.ToolArgs}}}
		} else if m.Role == "tool" {
			am.ToolCallID = m.ToolCallID
		}
		out = append(out, am)
	}
	return out
}

// templateSeed is the run seed of the pairs: the server challenge seed when held, else derived from the run id.
func templateSeed(env *runner.Env) uint64 {
	if ch := env.Run.Challenge; ch != nil {
		return ch.Seed
	}
	h := fnv.New64a()
	h.Write([]byte(env.RunID))
	return h.Sum64()
}

type pairOutcome struct {
	sErr, pErr error
	sRes, pRes adapters.GenResult
}

// scoreTemplatePairs folds per-pair outcomes of one structure into a TemplateCheck row.
// Rules: an error on the plain twin, or a timeout/truncation on the structured request, excludes the pair
// (Errors). An HTTP error status on the structured request counts as a structured failure, because rejecting a
// well-formed structure is exactly what the check looks for, except for tool_call where it means the engine was
// not started with tool support: that skips the whole structure (returns skip = true).
func scoreTemplatePairs(structure string, pairs []tasks.TemplatePair, outs []pairOutcome, ctrl []string) (row schema.TemplateCheck, skip string) {
	row = schema.TemplateCheck{Structure: structure}
	for i, o := range outs {
		code := pairs[i].Code
		if o.pErr != nil || (o.sErr != nil && !isHTTPStatus(o.sErr)) {
			row.Errors++
			continue
		}
		if o.sErr != nil && structure == tasks.StructToolCall {
			var he *adapters.HTTPError
			errors.As(o.sErr, &he)
			return schema.TemplateCheck{Structure: structure}, fmt.Sprintf("engine rejected tool messages (HTTP %d)", he.Status)
		}
		row.N++
		if o.sErr == nil {
			sLeak := len(tasks.ForbiddenHits(tasks.Item{}, o.sRes.Text, ctrl)) > 0
			if sLeak {
				row.StructuredLeaks++
			}
			if !sLeak && tasks.GradeTemplate(code, o.sRes.Text) {
				row.StructuredPass++
			}
		}
		pLeak := len(tasks.ForbiddenHits(tasks.Item{}, o.pRes.Text, ctrl)) > 0
		if pLeak {
			row.PlainLeaks++
		}
		if !pLeak && tasks.GradeTemplate(code, o.pRes.Text) {
			row.PlainPass++
		}
	}
	return row, ""
}

func templateRequest(msgs []adapters.Message, tool bool) adapters.GenRequest {
	seed := 1234
	req := adapters.GenRequest{Messages: msgs, MaxTokens: tasks.TemplateMaxTokens, TopK: 1, Seed: &seed, DisableThinking: true}
	if tool {
		req.Tools = []any{lookupBadgeTool}
		req.Extra = map[string]any{"tool_choice": "none"} // the reply must be text, not another tool call
	}
	return req
}

// runTemplateChecks runs the §8.4 pairs and returns one row per structure. It never fails the run.
// after is the predicted time of the task items that follow, for the time left.
func runTemplateChecks(ctx context.Context, env *runner.Env, slots int, ctrl []string, after time.Duration) []schema.TemplateCheck {
	n := templatePairsFor(env.Run.Profile)
	all := tasks.TemplatePairs(suiteMajor(), templateSeed(env), n)
	caps := env.Adapter.Capabilities()
	var rows []schema.TemplateCheck
	skip := func(structure, reason string) {
		rows = append(rows, schema.TemplateCheck{Structure: structure})
		env.Run.Skips = append(env.Run.Skips, schema.Skip{Test: "template_checks:" + structure, Reason: schema.SkipUnsupported})
		env.Run.Hardware.DetectionWarnings = append(env.Run.Hardware.DetectionWarnings,
			fmt.Sprintf("chat-template check %q skipped: %s", structure, reason))
		slog.Info("template check skipped", "structure", structure, "reason", reason)
	}
	var predicted time.Duration
	if env.Planner != nil {
		predicted = templateCost(env, slots)
	}
	meter := env.Meter(len(all), predicted, slots)
	env.SetLeft(func() time.Duration { return meter.Left() + after })
	done := 0
	for _, st := range tasks.TemplateStructures() {
		if ctx.Err() != nil || env.Planner.CapReached() {
			break
		}
		if st == tasks.StructToolCall && !caps.Tools {
			skip(st, "engine profile declares no tool support")
			continue
		}
		var pairs []tasks.TemplatePair
		for _, p := range all {
			if p.Structure == st {
				pairs = append(pairs, p)
			}
		}
		outs := make([]pairOutcome, len(pairs))
		sem := make(chan struct{}, max(1, slots))
		var wg sync.WaitGroup
		var mu sync.Mutex
		run := func(msgs []tasks.TemplateMsg, tool bool) (adapters.GenResult, error) {
			rctx, cancel := context.WithTimeout(ctx, itemTimeout)
			defer cancel()
			r, err := completeWithAllowance(rctx, env, templateRequest(toMessages(msgs), tool))
			if err == nil && !r.Finished() {
				err = errors.New("stream ended without a finish reason")
			}
			return r, err
		}
		for i, p := range pairs {
			sem <- struct{}{}
			wg.Add(1)
			go func(i int, p tasks.TemplatePair) {
				defer func() { <-sem; wg.Done() }()
				var o pairOutcome
				o.sRes, o.sErr = run(p.Structured, p.Tool != "")
				o.pRes, o.pErr = run(p.Plain, false)
				mu.Lock()
				outs[i] = o
				done++
				meter.Step(done)
				env.Emit("item", "template:"+st, "", done, len(all))
				mu.Unlock()
			}(i, p)
		}
		wg.Wait()
		if ctx.Err() != nil {
			break
		}
		row, why := scoreTemplatePairs(st, pairs, outs, ctrl)
		if why != "" {
			skip(st, why)
			continue
		}
		rows = append(rows, row)
	}
	return rows
}

// templateCost predicts the time of all template requests (2 per pair) at the given parallelism.
func templateCost(env *runner.Env, slots int) time.Duration {
	reqs := 2 * len(tasks.TemplateStructures()) * templatePairsFor(env.Run.Profile)
	per := env.Planner.ReqCost(templatePromptTokens, tasks.TemplateMaxTokens/4)
	return per * time.Duration(reqs) / time.Duration(max(1, slots))
}
