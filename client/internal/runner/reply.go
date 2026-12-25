package runner

import (
	"context"
	"fmt"

	"github.com/inferometer/inferometer/client/internal/adapters"
)

const (
	// maxPromptCount is the largest prompt a run document may name (schema: n_ctx).
	maxPromptCount = 8_000_000
	// roundingLogprob is how far above 0 a log-probability may land through rounding alone.
	roundingLogprob = 1e-3
)

// minDecodeTokens is the shortest reply that counts as a decode measurement: a quarter of the tokens asked for
// (32 of 128). A model may end its reply early where the engine cannot be told to go on; a handful of tokens says
// nothing about the speed of 128 (BENCHMARK_SPEC §6.1).
func minDecodeTokens(requested int) int { return (requested + 3) / 4 }

// checkReply drops engine-reported numbers that cannot be true, so that one wrong counter does not become a speed or
// make the whole run document invalid. A generated-token count above max_tokens is replaced by a count of the text that
// arrived; when that is not possible the reply is marked, and it yields no decode speed.
func checkReply(ctx context.Context, a adapters.Adapter, req adapters.GenRequest, res adapters.GenResult) adapters.GenResult {
	if res.CompletionTokens < 0 {
		res.CompletionTokens = 0
	}
	if res.PromptTokens < 0 || res.PromptTokens > maxPromptCount {
		res.PromptTokens = 0
	}
	if res.ReasoningTokens < 0 {
		res.ReasoningTokens = 0
	}
	if c := res.CachedTokens; c != nil && (*c < 0 || *c > maxPromptCount) {
		res.CachedTokens = nil
	}
	res.Logprobs = checkLogprobs(res.Logprobs)
	limit := req.MaxTokens
	if limit <= 0 {
		return res
	}
	if n := res.Native; n != nil && n.GenTokens > limit { // its decode rate counts the same extra tokens
		c := *n
		c.GenTokens, c.GenMs, c.TGTokPerSec = 0, 0, 0
		res.Native = &c
	}
	if said := res.CompletionTokens; said > limit {
		n, ok := countArrived(ctx, a, res, limit)
		res.CompletionTokens = n
		if !ok {
			res.CountIssue = fmt.Sprintf("the engine reports %d generated tokens but was asked for at most %d", said, limit)
		}
	}
	return res
}

// countArrived counts the generated tokens without the engine's own total: from the stream when it came in
// exactly as many chunks as tokens were asked for, else with its tokenizer. ok=false: only the number of chunks is known,
// and a chunk may hold several tokens.
func countArrived(ctx context.Context, a adapters.Adapter, res adapters.GenResult, limit int) (n int, ok bool) {
	if len(res.Chunks) == limit {
		return limit, true
	}
	if text := res.Reasoning + res.Text; text != "" {
		if n, exact, err := a.Tokenize(ctx, text); err == nil && exact && n > 0 && n <= res.CompletionTokens {
			return n, true
		}
	}
	return min(len(res.Chunks), limit), false
}

// checkLogprobs returns lps without impossible values: a probability is at most 1, so its logarithm is at most 0.
func checkLogprobs(lps []adapters.TokenTop) []adapters.TokenTop {
	for i := range lps {
		if lps[i].Logprob > roundingLogprob {
			return nil
		}
		lps[i].Logprob = min(lps[i].Logprob, 0)
		for j := range lps[i].Top {
			if lps[i].Top[j].LP > roundingLogprob {
				return nil
			}
			lps[i].Top[j].LP = min(lps[i].Top[j].LP, 0)
		}
	}
	return lps
}
