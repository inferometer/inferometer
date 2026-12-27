package phases

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
)

// reasoningAllowance is extra max_tokens granted when a model reasons even with thinking
// disabled (observed: Inkling 2 Mini on Strata reasons at reasoning_effort "none").
// The answer budget (req.MaxTokens) is kept for the content; reasoning gets its own allowance.
const reasoningAllowance = runner.RetryAllowance

// completeWithAllowance runs req; if the model spent the budget on reasoning and produced
// little or no content, it retries once with MaxTokens + reasoningAllowance. Tokens are
// reported to telemetry for J/token. The quick questions and the long tasks do not use it (asker.ask).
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

// errContextFull means the engine ran out of context before the reply was finished.
var errContextFull = errors.New("the served context is full")

// contextFull reports a reply that stopped because the context was full, not because its budget was used up. It needs
// the engine's own token counts.
func contextFull(r adapters.GenResult, req adapters.GenRequest, nctx int) bool {
	return r.FinishReason == "length" && nctx > 0 && r.PromptTokens > 0 &&
		r.CompletionTokens < req.MaxTokens && r.PromptTokens+r.CompletionTokens >= nctx-8
}
