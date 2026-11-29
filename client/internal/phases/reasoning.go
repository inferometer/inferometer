package phases

import (
	"context"
	"strings"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
)

// reasoningAllowance is extra max_tokens granted when a model reasons even with thinking
// disabled (observed: Inkling 2 Mini on Strata reasons at reasoning_effort "none").
// The answer budget (req.MaxTokens) is kept for the content; reasoning gets its own allowance.
const reasoningAllowance = 1024

// completeWithAllowance runs req; if the model spent the budget on reasoning and produced
// little or no content, it retries once with MaxTokens + reasoningAllowance. Tokens are
// reported to telemetry for J/token.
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
