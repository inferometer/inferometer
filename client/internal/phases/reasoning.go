package phases

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/suite/tasks"
)

// reasoningAllowance is extra max_tokens granted when a model reasons even with thinking
// disabled (observed: Inkling 2 Mini on Strata reasons at reasoning_effort "none").
// The answer budget (req.MaxTokens) is kept for the content; reasoning gets its own allowance.
const reasoningAllowance = 1024

// truncationAllowance is extra max_tokens for a task answer cut off while the model was writing visible
// step-by-step work. It is only added after the first answer ran out of budget without a finished answer.
const truncationAllowance = 1024

// completeWithAllowance runs req; if the model spent the budget on reasoning and produced
// little or no content, it retries once with MaxTokens + reasoningAllowance. Tokens are
// reported to telemetry for J/token. It is used by every phase; task items use completeTask below.
func completeWithAllowance(ctx context.Context, env *runner.Env, req adapters.GenRequest) (adapters.GenResult, error) {
	r, err := env.Adapter.Complete(ctx, req)
	if err == nil && r.ReasoningTokens > 0 && r.FinishReason == "length" && len(strings.TrimSpace(r.Text)) == 0 {
		req.MaxTokens += reasoningAllowance
		if r2, err2 := env.Adapter.Complete(ctx, req); err2 == nil {
			r = r2
		}
	}
	if err == nil && env.Tele != nil {
		env.Tele.SetTokens(env.CurrentPhase(), r.CompletionTokens)
	}
	return r, err
}

// attemptTimeout bounds one attempt, so a hung engine becomes a timeout instead of stalling the phase. The part per
// token keeps a slow engine (2 tokens/s) from timing out on a long budget.
func attemptTimeout(maxTokens int) time.Duration {
	return itemTimeout + time.Duration(maxTokens)*500*time.Millisecond
}

// completeTask runs one task item. A reply that stops on the token limit before its answer is finished is retried with
// a larger budget: once when the budget went into the reasoning field, once when it went into visible working (suite
// 1.7; from 2.0 also when "Final answer:" had started). Every attempt has its own time limit. When a retry fails, its
// error is returned: the engine did not deliver the reply, so the unfinished first attempt must not be scored. The
// retry is task-only: perf, oracle, canary, fidelity and template-check requests never take it.
func completeTask(ctx context.Context, env *runner.Env, family string, req adapters.GenRequest) (r adapters.GenResult, retried bool, err error) {
	reasoningRetry, contentRetry := false, false
	for {
		actx, cancel := context.WithTimeout(ctx, attemptTimeout(req.MaxTokens))
		r, err = env.Adapter.Complete(actx, req)
		cancel()
		if err != nil {
			return r, retried, err
		}
		if env.Tele != nil {
			env.Tele.SetTokens(env.CurrentPhase(), r.CompletionTokens)
		}
		empty := strings.TrimSpace(r.Text) == ""
		switch {
		case !unfinished(family, r):
			return r, retried, nil
		case contextFull(r, req, env.NCtx):
			return r, retried, errContextFull
		case empty && !reasoningRetry:
			reasoningRetry = true
			req.MaxTokens += reasoningAllowance
		case !empty && !contentRetry:
			contentRetry = true
			req.MaxTokens += truncationAllowance
		default:
			return r, retried, nil
		}
		retried = true
	}
}

// unfinished reports a reply that stopped on the token limit before a finished answer.
func unfinished(family string, r adapters.GenResult) bool {
	if r.FinishReason != "length" {
		return false
	}
	text := r.Text
	if strings.TrimSpace(text) == "" {
		text = r.Reasoning
	}
	return !tasks.AnswerFinished(family, text)
}

// errContextFull means the engine ran out of context before the item was answered.
var errContextFull = errors.New("the served context is full")

// contextFull reports a reply that stopped because the context was full, not because its budget was used up. It needs
// the engine's own token counts.
func contextFull(r adapters.GenResult, req adapters.GenRequest, nctx int) bool {
	return r.FinishReason == "length" && nctx > 0 && r.PromptTokens > 0 &&
		r.CompletionTokens < req.MaxTokens && r.PromptTokens+r.CompletionTokens >= nctx-8
}
