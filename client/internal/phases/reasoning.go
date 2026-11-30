package phases

import (
	"context"
	"strings"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/suite/tasks"
)

// reasoningAllowance is extra max_tokens granted when a model reasons even with thinking
// disabled (observed: Inkling 2 Mini on Strata reasons at reasoning_effort "none").
// The answer budget (req.MaxTokens) is kept for the content; reasoning gets its own allowance.
const reasoningAllowance = 1024

// truncationAllowance is extra max_tokens for a task answer cut off while the model was writing visible
// step-by-step work. It is only added after the first answer ran out of budget without a Final answer.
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

// completeTask runs one task item request with the existing reasoning allowance plus a one-shot
// truncation retry (suite 1.7). Verbose models can spend the whole answer budget on visible working and
// be cut off before "Final answer:" even with thinking disabled; when that happens the item is retried
// once with MaxTokens + truncationAllowance. The retry is recorded by the caller (truncated_retry) and is
// deliberately task-only: perf, oracle, canary, fidelity and template-check requests call
// completeWithAllowance directly and never take it.
func completeTask(ctx context.Context, env *runner.Env, req adapters.GenRequest) (adapters.GenResult, bool, error) {
	r, err := completeWithAllowance(ctx, env, req)
	if err != nil {
		return r, false, err
	}
	if !truncatedWithoutFinalAnswer(r) {
		return r, false, nil
	}
	req.MaxTokens += truncationAllowance
	if r2, err2 := env.Adapter.Complete(ctx, req); err2 == nil && r2.Finished() {
		r = r2
		if env.Tele != nil {
			env.Tele.SetTokens(env.CurrentPhase(), r.CompletionTokens)
		}
	}
	return r, true, nil
}

// truncatedWithoutFinalAnswer is the exact retry condition: the engine stopped on the token budget, the
// content channel is non-empty (an empty content is the reasoning-only fallback's job), and there is no
// Final answer line yet.
func truncatedWithoutFinalAnswer(r adapters.GenResult) bool {
	if r.FinishReason != "length" || strings.TrimSpace(r.Text) == "" {
		return false
	}
	_, ok := tasks.ExtractFinal(r.Text)
	return !ok
}
