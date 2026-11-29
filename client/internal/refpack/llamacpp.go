package refpack

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/inferometer/inferometer/client/internal/kld"
)

// HOW RAW LOGPROBS ARE OBTAINED (kind=file packs)
//
// One non-streaming POST per oracle raw prompt to llama-server's native /completion endpoint:
//
//	{"prompt": <raw prompt>, "n_predict": 128, "temperature": 0, "top_k": 1, "top_p": 1, "seed": 1234,
//	 "n_probs": 20, "post_sampling_probs": false, "cache_prompt": false, "stream": false}
//
// With post_sampling_probs=false the server reports `completion_probabilities[i].top_logprobs`, the top-20 of
// log_softmax over the raw logits of the full vocabulary (before any sampler, so temperature, top-k/top-p and
// penalties do not distort them). Each entry also carries the sampled token's id, string and `bytes`.
// Greedy decoding makes the sampled token the argmax, which we assert.
//
// Caveats (the response shape below is from llama.cpp's server README and is UNVERIFIED against a real
// build until an integration run is done):
//   - llama.cpp computes logits and the softmax in float32; the pack's "float64 log_softmax" wording in
//     FORMAT.md is therefore approximate for kind=file packs (differences are ~1e-6).
//   - Token strings are llama.cpp's detokenised pieces (U+2581 already mapped to a space). A token that ends
//     mid-character is reported with replacement characters in `token`; we rebuild pieces from `bytes`.
//   - Builds older than the introduction of `post_sampling_probs` return {tok_str, prob} entries; we reject
//     those rather than guess (the manifest pins a recent build).
//   - If generation stops on EOS the EOS entry is dropped (FORMAT.md: EOS is not included).

// CompletionRequest is the llama-server /completion body used for reference generation.
type CompletionRequest struct {
	Prompt            string  `json:"prompt"`
	NPredict          int     `json:"n_predict"`
	Temperature       float64 `json:"temperature"`
	TopK              int     `json:"top_k,omitempty"` // <= 0 = server default, never send 0
	TopP              float64 `json:"top_p,omitempty"` // <= 0 = server default, never send 0
	Seed              int     `json:"seed"`
	NProbs            int     `json:"n_probs"`
	PostSamplingProbs bool    `json:"post_sampling_probs"`
	CachePrompt       bool    `json:"cache_prompt"`
	Stream            bool    `json:"stream"`
}

// LlamaTok is one entry of top_logprobs or one sampled token in completion_probabilities.
type LlamaTok struct {
	ID      int     `json:"id"`
	Token   string  `json:"token"`
	Logprob float64 `json:"logprob"`
	Bytes   []int   `json:"bytes"`
}

// LlamaPos is one element of completion_probabilities.
type LlamaPos struct {
	LlamaTok
	TopLogprobs []LlamaTok      `json:"top_logprobs"`
	TopProbs    json.RawMessage `json:"top_probs,omitempty"` // present only when post_sampling_probs=true
	Probs       json.RawMessage `json:"probs,omitempty"`     // legacy shape
}

// CompletionResponse is the part of the /completion reply we use.
type CompletionResponse struct {
	Content    string     `json:"content"`
	StopType   string     `json:"stop_type"`
	Probs      []LlamaPos `json:"completion_probabilities"`
	TokensPred int        `json:"tokens_predicted"`
}

// Completer runs one raw completion. HTTPCompleter is the real implementation; tests inject fakes.
type Completer func(ctx context.Context, req CompletionRequest) (*CompletionResponse, error)

// HTTPCompleter returns a Completer for a llama-server at base (http://127.0.0.1:port).
func HTTPCompleter(base string, hc *http.Client) Completer {
	if hc == nil {
		hc = &http.Client{Timeout: 2 * time.Hour}
	}
	return func(ctx context.Context, req CompletionRequest) (*CompletionResponse, error) {
		// Normalise sampling: 0/negative means "use the server default", so the omitempty tags drop it.
		// A strict server (TGI-style validation) rejects top_p <= 0 instead of treating it as unset.
		if req.TopK < 0 {
			req.TopK = 0
		}
		if req.TopP < 0 {
			req.TopP = 0
		}
		b, _ := json.Marshal(req)
		r, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(base, "/")+"/completion", bytes.NewReader(b))
		if err != nil {
			return nil, err
		}
		r.Header.Set("Content-Type", "application/json")
		resp, err := hc.Do(r)
		if err != nil {
			return nil, err
		}
		defer resp.Body.Close()
		body, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
		if err != nil {
			return nil, err
		}
		if resp.StatusCode != http.StatusOK {
			return nil, fmt.Errorf("/completion: HTTP %d: %.200s", resp.StatusCode, body)
		}
		var out CompletionResponse
		if err := json.Unmarshal(body, &out); err != nil {
			return nil, fmt.Errorf("/completion: %w", err)
		}
		return &out, nil
	}
}

// ConvertPositions turns a /completion reply into pack positions with incremental pieces.
func ConvertPositions(resp *CompletionResponse, topK int) ([]kld.PackPos, error) {
	ps := resp.Probs
	if resp.StopType == "eos" && len(ps) > 0 {
		ps = ps[:len(ps)-1]
	}
	out := make([]kld.PackPos, 0, len(ps))
	var pending []byte
	for i, p := range ps {
		if len(p.TopLogprobs) == 0 {
			if len(p.TopProbs) > 0 || len(p.Probs) > 0 {
				return nil, errors.New("llama-server returned post-sampling or legacy probabilities; a build supporting post_sampling_probs=false is required")
			}
			return nil, fmt.Errorf("position %d: no top_logprobs (was n_probs honoured?)", i)
		}
		top := make([]kld.TopEntry, 0, topK)
		for j, t := range p.TopLogprobs {
			if j >= topK {
				break
			}
			if j > 0 && t.Logprob > p.TopLogprobs[j-1].Logprob+1e-9 {
				return nil, fmt.Errorf("position %d: top_logprobs not sorted descending", i)
			}
			top = append(top, kld.TopEntry{T: t.Token, LP: t.Logprob})
		}
		if p.TopLogprobs[0].ID != p.ID && p.TopLogprobs[0].Logprob > p.Logprob+1e-6 {
			return nil, fmt.Errorf("position %d: sampled token %d is not the raw argmax (%d); sampling was not greedy", i, p.ID, p.TopLogprobs[0].ID)
		}
		var piece string
		piece, pending = piecePart(pending, p.LlamaTok)
		out = append(out, kld.PackPos{ID: p.ID, T: piece, Top: top})
	}
	return out, nil
}

// piecePart appends the token's bytes to pending and returns the longest valid UTF-8 prefix as the piece
// (a trailing incomplete character is held back, as in FORMAT.md "Pieces").
func piecePart(pending []byte, t LlamaTok) (string, []byte) {
	if len(t.Bytes) > 0 {
		for _, b := range t.Bytes {
			pending = append(pending, byte(b))
		}
	} else {
		pending = append(pending, t.Token...)
	}
	cut := len(pending)
	for i := len(pending) - 1; i >= 0 && i >= len(pending)-3; i-- {
		if utf8.RuneStart(pending[i]) {
			if !utf8.FullRune(pending[i:]) {
				cut = i
			}
			break
		}
	}
	return string(pending[:cut]), append([]byte(nil), pending[cut:]...)
}
