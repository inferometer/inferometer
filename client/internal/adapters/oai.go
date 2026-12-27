package adapters

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/inferometer/inferometer/schema"
)

// oaiConfig customizes the shared OpenAI-compatible streaming client per engine.
type oaiConfig struct {
	// Prefix of the API, default "/v1" (LM Studio uses "/api/v0").
	Prefix string
	// Mutate edits the request body after the generic fields are set and before req.Extra is merged.
	Mutate func(body map[string]any, req GenRequest, chat bool)
	// OnChunk sees every decoded top-level JSON object of the stream (e.g. llama.cpp "timings").
	OnChunk func(obj map[string]json.RawMessage, res *GenResult)
}

type oaiDelta struct {
	Content          *string       `json:"content"`
	ReasoningContent *string       `json:"reasoning_content"`
	Reasoning        *string       `json:"reasoning"`
	ToolCalls        []oaiToolCall `json:"tool_calls"`
}

// oaiToolCall is one tool call, streamed in fragments: id/type/name arrive once and arguments in pieces.
type oaiToolCall struct {
	Index    int    `json:"index"`
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type oaiChoice struct {
	Delta          oaiDelta        `json:"delta"`
	Message        oaiDelta        `json:"message"` // non-streaming fallback
	Text           *string         `json:"text"`
	FinishReason   *string         `json:"finish_reason"`
	Logprobs       json.RawMessage `json:"logprobs"`
	PromptLogprobs json.RawMessage `json:"prompt_logprobs"`
}

type oaiChunk struct {
	Choices []oaiChoice `json:"choices"`
	Usage   *struct {
		PromptTokens        int `json:"prompt_tokens"`
		CompletionTokens    int `json:"completion_tokens"`
		PromptTokensDetails *struct {
			CachedTokens *int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
		CompletionTokensDetails *struct {
			ReasoningTokens int `json:"reasoning_tokens"`
		} `json:"completion_tokens_details"`
	} `json:"usage"`
	Error          json.RawMessage `json:"error"`
	PromptLogprobs json.RawMessage `json:"prompt_logprobs"`
}

// buildOAIBody builds the engine-neutral OpenAI-style request body (Extra merged by the caller).
func buildOAIBody(req GenRequest, model string, chat bool) map[string]any {
	b := map[string]any{
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
		"temperature":    req.Temperature,
	}
	if model != "" {
		b["model"] = model
	}
	if req.MaxTokens > 0 {
		b["max_tokens"] = req.MaxTokens
	}
	if req.TopP > 0 {
		b["top_p"] = req.TopP
	}
	if req.TopK > 0 {
		b["top_k"] = req.TopK // non-standard, accepted by vLLM / llama.cpp / SGLang
	}
	if req.Seed != nil {
		b["seed"] = *req.Seed
	}
	if len(req.ResponseFormat) > 0 {
		b["response_format"] = req.ResponseFormat
	}
	if chat {
		b["messages"] = req.Messages
		if len(req.Tools) > 0 {
			b["tools"] = req.Tools
		}
		if req.AssistantPrefix != "" || req.OpenReply {
			b["messages"] = append(append([]Message(nil), req.Messages...), Message{Role: "assistant", Content: req.AssistantPrefix})
		}
		if req.Logprobs {
			b["logprobs"] = true
			if req.TopLogprobs > 0 {
				b["top_logprobs"] = req.TopLogprobs
			}
		}
		if req.DisableThinking {
			// Best effort, honoured by vLLM, SGLang and llama.cpp (jinja templates that read enable_thinking).
			// Some templates (Qwen4, Inkling) read reasoning_effort instead and reject other spellings.
			kw := map[string]any{"enable_thinking": false}
			if req.ThinkingEffort != "" {
				kw["reasoning_effort"] = req.ThinkingEffort
			}
			b["chat_template_kwargs"] = kw
		}
	} else {
		b["prompt"] = req.Prompt
		if req.Logprobs {
			n := req.TopLogprobs
			if n < 1 {
				n = 1
			}
			b["logprobs"] = n // completions API: integer count, not bool
		}
		if req.Echo {
			b["echo"] = true
		}
	}
	return b
}

// oaiComplete performs one streaming generation against {Prefix}/chat/completions or {Prefix}/completions.
//
// Timing choice (documented per BENCHMARK_SPEC §6.1): TFirst is the arrival of the first chunk that carries
// any generated token, content OR reasoning (reasoning_content/reasoning). Rationale: TTFT measures when the
// engine starts emitting tokens; reasoning tokens are generated tokens and tg uses them too. Reasoning tokens
// are additionally counted in ReasoningTokens (usage when present, else counted from chunks) and are not
// included in GenResult.Text.
func (b *base) oaiComplete(ctx context.Context, req GenRequest, cfg oaiConfig) (GenResult, error) {
	var res GenResult
	prefix := cfg.Prefix
	if prefix == "" {
		prefix = "/v1"
	}
	chat := !req.Raw
	p := prefix + "/completions"
	if chat {
		p = prefix + "/chat/completions"
	}
	body := buildOAIBody(req, b.servedModel(ctx), chat)
	if cfg.Mutate != nil {
		cfg.Mutate(body, req, chat)
	}
	for k, v := range req.Extra {
		body[k] = v
	}
	sanitizeSampling(body)
	bs, err := json.Marshal(body)
	if err != nil {
		return res, fmt.Errorf("marshal request: %w", err)
	}
	if _, ok := ctx.Deadline(); !ok {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, maxCompleteDur)
		defer cancel()
	}
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, b.url+p, strings.NewReader(string(bs)))
	if err != nil {
		return res, fmt.Errorf("build request: %w", err)
	}
	hreq.Header.Set("Content-Type", "application/json")
	hreq.Header.Set("Accept", "text/event-stream")
	res.T0 = time.Now()
	resp, err := b.hc.Do(hreq)
	if err != nil {
		return res, fmt.Errorf("POST %s: %w", p, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return res, &HTTPError{Method: "POST", URL: b.url + p, Status: resp.StatusCode, Body: snippet(data)}
	}

	var text, reasoningText strings.Builder
	reasoningChunkTokens := 0
	usageReasoning := -1
	var finalAt time.Time // arrival of the last chunk carrying usage/finish_reason
	handle := func(data string) (bool, error) {
		data = strings.TrimSpace(data)
		if data == "" {
			return false, nil
		}
		if data == "[DONE]" {
			res.StreamEnded = true
			return true, nil
		}
		now := time.Now()
		// Tool calls arrive as deltas: id/type/name once, arguments in fragments. Count the first fragment as
		// TTFT (a tool call is generated output) and merge the fragments per index.
		applyTool := func(tc oaiToolCall) error {
			idx := tc.Index
			if idx < 0 {
				idx = 0
			}
			if idx >= maxToolCalls {
				return fmt.Errorf("tool call number %d is over the limit of %d", idx, maxToolCalls)
			}
			for len(res.ToolCalls) <= idx {
				res.ToolCalls = append(res.ToolCalls, ToolCall{Type: "function"})
			}
			cur := &res.ToolCalls[idx]
			if tc.ID != "" {
				cur.ID = tc.ID
			}
			if tc.Type != "" {
				cur.Type = tc.Type
			}
			if tc.Function.Name != "" {
				cur.Function.Name = tc.Function.Name
			}
			cur.Function.Arguments += tc.Function.Arguments
			if res.TFirst.IsZero() {
				res.TFirst = now
				if req.OnFirstToken != nil {
					req.OnFirstToken()
				}
			}
			res.TLast = now
			res.Chunks = append(res.Chunks, ChunkMark{At: now, Tokens: 1})
			return nil
		}
		var ch oaiChunk
		if err := json.Unmarshal([]byte(data), &ch); err != nil {
			return false, fmt.Errorf("decode stream chunk: %w (data: %s)", err, snippet([]byte(data)))
		}
		if len(ch.Error) > 0 && string(ch.Error) != "null" {
			return false, fmt.Errorf("engine error mid-stream: %s", errMessage(ch.Error))
		}
		if cfg.OnChunk != nil {
			var obj map[string]json.RawMessage
			if json.Unmarshal([]byte(data), &obj) == nil {
				cfg.OnChunk(obj, &res)
			}
		}
		if ch.Usage != nil {
			finalAt = now
			res.PromptTokens = ch.Usage.PromptTokens
			res.CompletionTokens = ch.Usage.CompletionTokens
			if d := ch.Usage.PromptTokensDetails; d != nil && d.CachedTokens != nil && res.CachedTokens == nil {
				c := *d.CachedTokens
				res.CachedTokens = &c
			}
			if d := ch.Usage.CompletionTokensDetails; d != nil {
				usageReasoning = d.ReasoningTokens
			}
		}
		if len(ch.PromptLogprobs) > 0 {
			res.PromptLogprobs = parsePromptLogprobs(ch.PromptLogprobs, req.PromptLogprobs)
		}
		for _, c := range ch.Choices {
			if len(c.PromptLogprobs) > 0 {
				res.PromptLogprobs = parsePromptLogprobs(c.PromptLogprobs, req.PromptLogprobs)
			}
			content := ""
			if c.Delta.Content != nil {
				content = *c.Delta.Content
			} else if c.Message.Content != nil {
				content = *c.Message.Content
			} else if c.Text != nil {
				content = *c.Text
			}
			reasoning := firstNonEmpty(c.Delta.ReasoningContent, c.Delta.Reasoning, c.Message.ReasoningContent, c.Message.Reasoning)
			for _, tc := range append(c.Delta.ToolCalls, c.Message.ToolCalls...) {
				if err := applyTool(tc); err != nil {
					return false, err
				}
			}
			tops := parseLogprobs(c.Logprobs)
			res.Logprobs = append(res.Logprobs, tops...)
			if content != "" || reasoning != "" {
				n := len(tops)
				if n == 0 {
					n = 1
				}
				if res.TFirst.IsZero() {
					res.TFirst = now
					if req.OnFirstToken != nil {
						req.OnFirstToken()
					}
				}
				res.TLast = now
				res.Chunks = append(res.Chunks, ChunkMark{At: now, Tokens: n})
				if content == "" {
					reasoningChunkTokens += n
				}
			}
			text.WriteString(content)
			reasoningText.WriteString(reasoning)
			if c.FinishReason != nil && *c.FinishReason != "" {
				res.FinishReason = *c.FinishReason
				res.StreamEnded = true
				finalAt = now
			}
		}
		return false, checkChunks(len(res.Chunks), req.MaxTokens)
	}

	ct := resp.Header.Get("Content-Type")
	if strings.HasPrefix(ct, "application/json") {
		// Server ignored stream:true; treat the whole body as a single chunk (timing is then meaningless).
		data, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
		if err != nil {
			return res, fmt.Errorf("read response: %w", err)
		}
		_, err = handle(string(data))
		if err == nil {
			res.StreamEnded = true // a complete body arrived
		}
		res.Text, res.Reasoning = text.String(), reasoningText.String()
		finishOAI(&res, usageReasoning, reasoningChunkTokens, finalAt)
		return res, err
	}
	err = readSSE(limitStream(resp.Body, maxStreamBytes), func(ev sseEvent) (bool, error) { return handle(ev.Data) })
	res.Text, res.Reasoning = text.String(), reasoningText.String()
	finishOAI(&res, usageReasoning, reasoningChunkTokens, finalAt)
	if err != nil {
		if ctx.Err() != nil {
			return res, fmt.Errorf("stream cancelled: %w", ctx.Err())
		}
		return res, fmt.Errorf("stream: %w", err)
	}
	return res, nil
}

func finishOAI(res *GenResult, usageReasoning, chunkReasoning int, finalAt time.Time) {
	// A stream with no content/reasoning delta (e.g. max_tokens=1 on Strata: role chunk, then one final
	// chunk with finish_reason+usage) still generated tokens; use the final chunk's arrival so TTFT is not negative.
	if res.TFirst.IsZero() && !finalAt.IsZero() && res.CompletionTokens > 0 {
		res.TFirst, res.TLast = finalAt, finalAt
		res.Chunks = append(res.Chunks, ChunkMark{At: finalAt, Tokens: res.CompletionTokens})
	}
	if usageReasoning >= 0 {
		res.ReasoningTokens = usageReasoning
	} else {
		res.ReasoningTokens = chunkReasoning
	}
}

func firstNonEmpty(ps ...*string) string {
	for _, p := range ps {
		if p != nil && *p != "" {
			return *p
		}
	}
	return ""
}

func errMessage(raw json.RawMessage) string {
	var o struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    any    `json:"code"`
	}
	if json.Unmarshal(raw, &o) == nil && o.Message != "" {
		if o.Type != "" {
			return o.Type + ": " + o.Message
		}
		return o.Message
	}
	return snippet(raw)
}

// parseLogprobs handles both the chat shape ({"content":[{token,logprob,top_logprobs}]}) and the
// completions shape ({"tokens":[],"token_logprobs":[],"top_logprobs":[{tok:lp}]}).
func parseLogprobs(raw json.RawMessage) []TokenTop {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	var chat struct {
		Content []struct {
			Token       string  `json:"token"`
			Logprob     float64 `json:"logprob"`
			TopLogprobs []struct {
				Token   string  `json:"token"`
				Logprob float64 `json:"logprob"`
			} `json:"top_logprobs"`
		} `json:"content"`
		Tokens        []string             `json:"tokens"`
		TokenLogprobs []*float64           `json:"token_logprobs"`
		TopLogprobs   []map[string]float64 `json:"top_logprobs"`
	}
	if err := json.Unmarshal(raw, &chat); err != nil {
		return nil
	}
	var out []TokenTop
	for _, c := range chat.Content {
		tt := TokenTop{Token: c.Token, Logprob: c.Logprob}
		for _, t := range c.TopLogprobs {
			tt.Top = append(tt.Top, schema.TokenLogprob{T: t.Token, LP: t.Logprob})
		}
		out = append(out, tt)
	}
	for i, t := range chat.Tokens {
		tt := TokenTop{Token: t}
		if i < len(chat.TokenLogprobs) && chat.TokenLogprobs[i] != nil {
			tt.Logprob = *chat.TokenLogprobs[i]
		}
		if i < len(chat.TopLogprobs) {
			tt.Top = sortedTop(chat.TopLogprobs[i])
		}
		out = append(out, tt)
	}
	return out
}

func sortedTop(m map[string]float64) []schema.TokenLogprob {
	out := make([]schema.TokenLogprob, 0, len(m))
	for t, lp := range m {
		out = append(out, schema.TokenLogprob{T: t, LP: lp})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].LP != out[j].LP {
			return out[i].LP > out[j].LP
		}
		return out[i].T < out[j].T
	})
	return out
}

// parsePromptLogprobs parses vLLM's prompt_logprobs: a list with one entry per prompt token, the first
// being null (no context for BOS) and the rest {"<token_id>": {"logprob","rank","decoded_token"}}.
// Each dict holds the actual prompt token plus the top-k alternatives. The actual token is not flagged,
// so we infer it: with k requested, a dict of k+1 entries has the actual token as the entry with the
// highest rank (it fell outside the top k) unless it is itself in the top-k, in which case the dict has k
// entries and we cannot tell. With k=1 (recommended) the inference is exact. For ambiguous dicts the
// rank-1 entry is used. A null entry yields an empty TokenTop to keep positions aligned.
func parsePromptLogprobs(raw json.RawMessage, k int) []TokenTop {
	var entries []map[string]struct {
		Logprob      float64 `json:"logprob"`
		Rank         int     `json:"rank"`
		DecodedToken string  `json:"decoded_token"`
	}
	if err := json.Unmarshal(raw, &entries); err != nil {
		return nil
	}
	if k < 1 {
		k = 1
	}
	out := make([]TokenTop, 0, len(entries))
	for _, e := range entries {
		if len(e) == 0 {
			out = append(out, TokenTop{})
			continue
		}
		type ent struct {
			tok  string
			lp   float64
			rank int
		}
		es := make([]ent, 0, len(e))
		for _, v := range e {
			es = append(es, ent{v.DecodedToken, v.Logprob, v.Rank})
		}
		sort.Slice(es, func(i, j int) bool {
			if es[i].lp != es[j].lp {
				return es[i].lp > es[j].lp
			}
			return es[i].tok < es[j].tok
		})
		actual := es[0]
		if len(es) > k {
			for _, x := range es {
				if x.rank > actual.rank {
					actual = x
				}
			}
		}
		tt := TokenTop{Token: actual.tok, Logprob: actual.lp}
		for _, x := range es {
			tt.Top = append(tt.Top, schema.TokenLogprob{T: x.tok, LP: x.lp})
		}
		out = append(out, tt)
	}
	return out
}
