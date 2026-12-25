package runner

import (
	"context"

	"github.com/inferometer/inferometer/client/internal/adapters"
)

// thinkingAdapter applies the reasoning-on profile (P-09) at the adapter boundary. All the standard profiles
// keep thinking off, matching the benchmark's thinking-off default. In the reasoning profile the engine's own
// thinking controls stay enabled and a per-generation cap bounds the extra tokens it may spend: thinking consumes
// part of max_tokens, so without a cap a reasoning model can blow the phase budget.
//
// Doing this in one wrapper (rather than in each phase) means retries and new phases inherit the policy and the
// profile's cap stays authoritative even when a phase adds its own allowance.
type thinkingAdapter struct {
	adapters.Adapter
	reasoning bool
	maxTokens int
	effort    string
}

func (a thinkingAdapter) Complete(ctx context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	if req.ForceThinking != nil {
		req.DisableThinking = !*req.ForceThinking
		if *req.ForceThinking {
			req.ThinkingEffort = ""
		} else {
			req.ThinkingEffort = a.effort
		}
	} else {
		req.DisableThinking = !a.reasoning
		if !a.reasoning && a.effort != "" {
			req.ThinkingEffort = a.effort
		}
	}
	if req.ForceThinking == nil && a.reasoning && a.maxTokens > 0 {
		if req.MaxTokens > a.maxTokens {
			req.MaxTokens = a.maxTokens
		}
		if req.MinTokens > req.MaxTokens {
			req.MinTokens = req.MaxTokens
		}
	}
	res, err := a.Adapter.Complete(ctx, req)
	return checkReply(ctx, a.Adapter, req, res), err // req holds the final max_tokens here
}
