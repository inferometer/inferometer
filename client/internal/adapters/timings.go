package adapters

import (
	"encoding/json"

	"github.com/inferometer/inferometer/schema"
)

// Native timing formats selectable via `timings.format` in an engine profile.
// Add a format: write a parser here and add it to the enum in data/validate.go.

// parseLlamaTimings reads llama.cpp's `timings` object (same shape in native /completion and OAI responses).
func parseLlamaTimings(raw json.RawMessage) *NativeTimings {
	var t struct {
		PromptN       int     `json:"prompt_n"`
		PromptMs      float64 `json:"prompt_ms"`
		PromptPerSec  float64 `json:"prompt_per_second"`
		PredictedN    int     `json:"predicted_n"`
		PredictedMs   float64 `json:"predicted_ms"`
		PredictedPerS float64 `json:"predicted_per_second"`
	}
	if json.Unmarshal(raw, &t) != nil || (t.PredictedN == 0 && t.PromptN == 0) {
		return nil
	}
	// Note: prompt_n counts only tokens actually evaluated (excludes cache_n reused from the KV cache).
	return &NativeTimings{PromptTokens: t.PromptN, GenTokens: t.PredictedN, PromptMs: t.PromptMs, GenMs: t.PredictedMs,
		PPTokPerSec: t.PromptPerSec, TGTokPerSec: t.PredictedPerS}
}

// parseLMStudioStats reads LM Studio's `stats` object; tokens are filled from usage by completeLMStudioStats.
func parseLMStudioStats(raw json.RawMessage) *NativeTimings {
	var st struct {
		TPS  float64 `json:"tokens_per_second"`
		TTFT float64 `json:"time_to_first_token"` // seconds
		Gen  float64 `json:"generation_time"`     // seconds
	}
	if json.Unmarshal(raw, &st) != nil || (st.TPS <= 0 && st.TTFT <= 0) {
		return nil
	}
	return &NativeTimings{TGTokPerSec: st.TPS, PromptMs: st.TTFT * 1000, GenMs: st.Gen * 1000}
}

func completeLMStudioStats(res *GenResult) {
	nt := res.Native
	if nt == nil {
		return
	}
	nt.PromptTokens, nt.GenTokens = res.PromptTokens, res.CompletionTokens
	if nt.PromptMs > 0 { // time_to_first_token approximates prompt processing time
		nt.PPTokPerSec = float64(nt.PromptTokens) / (nt.PromptMs / 1000)
	}
}

// koboldPerf is /api/extra/perf: global last-request timings (racy under concurrency), so it is only
// attributed to a request whose completion-token count matches. KoboldCpp reports last_process / last_eval as
// MILLISECONDS PER TOKEN (its own code: total seconds = last_process * last_input_count * 0.001) and, in current
// versions, the totals in seconds as last_process_time / last_eval_time; the totals are preferred.
type koboldPerf struct {
	LastProcess     float64 `json:"last_process"`      // ms per prompt token
	LastEval        float64 `json:"last_eval"`         // ms per generated token
	LastProcessTime float64 `json:"last_process_time"` // seconds of prompt processing (total)
	LastEvalTime    float64 `json:"last_eval_time"`    // seconds of generation (total)
	LastTokenCount  int     `json:"last_token_count"`
	LastInputCount  int     `json:"last_input_count"`
	DraftSuccess    int     `json:"last_draft_success"` // drafted tokens that were kept
	DraftFailed     int     `json:"last_draft_failed"`
}

// draft returns the draft counts of the last request; nil when nothing was drafted (older versions have no counts).
func (p koboldPerf) draft() *schema.DraftCounts {
	if p.DraftSuccess < 0 || p.DraftFailed < 0 || p.DraftSuccess+p.DraftFailed == 0 {
		return nil
	}
	return &schema.DraftCounts{Offered: p.DraftSuccess + p.DraftFailed, Accepted: p.DraftSuccess}
}

func (p koboldPerf) timings(res GenResult) *NativeTimings {
	// /api/extra/perf is a global "last request" endpoint, not a per-request timer. Attribute it only
	// when both counters it reports match this request exactly. If either side is unknown (usage did
	// not report the counts, or the payload has none), the timings cannot be verified: do not use them.
	if res.PromptTokens <= 0 || res.CompletionTokens <= 0 ||
		p.LastInputCount != res.PromptTokens || p.LastTokenCount != res.CompletionTokens {
		return nil
	}
	pp, tg := p.LastProcessTime, p.LastEvalTime // seconds
	if pp <= 0 && p.LastProcess > 0 {
		pp = p.LastProcess * float64(p.LastInputCount) / 1000
	}
	if tg <= 0 && p.LastEval > 0 {
		tg = p.LastEval * float64(p.LastTokenCount) / 1000
	}
	nt := &NativeTimings{PromptTokens: p.LastInputCount, GenTokens: p.LastTokenCount, PromptMs: pp * 1000, GenMs: tg * 1000}
	if pp > 0 {
		nt.PPTokPerSec = float64(p.LastInputCount) / pp
	}
	if tg > 0 {
		nt.TGTokPerSec = float64(p.LastTokenCount) / tg
	}
	return nt
}

// llamaCacheN reads timings.cache_n (prompt tokens reused from the KV cache); nil when the field is absent.
func llamaCacheN(raw json.RawMessage) *int {
	var t struct {
		CacheN *int `json:"cache_n"`
	}
	if json.Unmarshal(raw, &t) != nil || t.CacheN == nil || *t.CacheN < 0 {
		return nil
	}
	return t.CacheN
}

// llamaDraft reads llama.cpp's speculative decoding counts, which it sends only for a request that drafted. The Strata
// server uses the same names, and sends zeros when nothing was drafted. Counts that contradict each other are dropped.
func llamaDraft(raw json.RawMessage) *schema.DraftCounts {
	var t struct {
		Offered  *int `json:"draft_n"`
		Accepted *int `json:"draft_n_accepted"`
	}
	if json.Unmarshal(raw, &t) != nil || t.Offered == nil || t.Accepted == nil || *t.Accepted < 0 || *t.Accepted > *t.Offered {
		return nil
	}
	return &schema.DraftCounts{Offered: *t.Offered, Accepted: *t.Accepted}
}
