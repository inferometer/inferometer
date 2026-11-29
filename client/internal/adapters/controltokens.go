package adapters

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// ControlTokenReader is implemented by adapters whose engine exposes the served model's chat template or special
// tokens (BENCHMARK_SPEC §8.3). An error or an empty list means "unknown"; callers fall back to
// DefaultControlTokens and never fail the run.
type ControlTokenReader interface {
	ControlTokens(ctx context.Context) ([]string, error)
}

// DefaultControlTokens is the generic fallback list of common chat-template control tokens.
var DefaultControlTokens = []string{
	"<|im_start|>", "<|im_end|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
	"<start_of_turn>", "<end_of_turn>", "[INST]", "[/INST]", "<<SYS>>", "<</SYS>>", "</s>",
	"<|endoftext|>", "<|end|>", "<|assistant|>", "<|user|>", "<|system|>",
}

const (
	maxControlTokens = 64
	// maxControlTokenLen matches the schema's cap on forbidden strings (schema.maxForbiddenLen): a longer value
	// (a verbatim bos/eos token that is really a sentence) would make the whole upload fail validation, so it is
	// ignored rather than recorded.
	maxControlTokenLen = 128
)

// controlTokenRE matches the shapes control tokens take in chat templates: <|name|>, fullwidth <｜name｜>
// (DeepSeek), <start_of_turn>/<end_of_turn>, [INST]/[/INST], <<SYS>>/<</SYS>>, <s>, </s>.
var controlTokenRE = regexp.MustCompile(`<\|[^<>|\n]{1,40}\|>|<｜[^<>｜\n]{1,40}｜>|<(?:start|end)_of_turn>|\[/?INST\]|<</?SYS>>|</?s>`)

// ExtractControlTokens returns the distinct control-token-shaped strings in a chat template, sorted.
func ExtractControlTokens(template string) []string {
	return MergeControlTokens(controlTokenRE.FindAllString(template, -1))
}

// MergeControlTokens dedupes, drops blanks, very short and over-long (>128 bytes) strings, sorts and caps the list.
func MergeControlTokens(lists ...[]string) []string {
	seen := map[string]bool{}
	var out []string
	for _, l := range lists {
		for _, t := range l {
			if len(strings.TrimSpace(t)) < 3 || strings.ContainsAny(t, "\n\r") || len(t) > maxControlTokenLen || seen[t] {
				continue
			}
			seen[t] = true
			out = append(out, t)
		}
	}
	sort.Strings(out)
	if len(out) > maxControlTokens {
		out = out[:maxControlTokens]
	}
	return out
}

// ControlTokens reads the profile's control_tokens endpoint (llama.cpp GET /props).
func (a *declarative) ControlTokens(ctx context.Context) ([]string, error) {
	ct := a.api.ControlTokens
	if ct == nil || ct.Get == "" {
		return nil, fmt.Errorf("profile has no control_tokens source")
	}
	var root any
	if err := a.getJSON(ctx, ct.Get, &root); err != nil {
		return nil, fmt.Errorf("read control tokens: %w", err)
	}
	var found, verbatim []string
	for _, p := range ct.TemplatePaths {
		for _, v := range evalPath(root, p) {
			if s, ok := v.(string); ok {
				found = append(found, ExtractControlTokens(s)...)
			}
		}
	}
	for _, p := range ct.TokenPaths {
		for _, v := range evalPath(root, p) {
			if s, ok := v.(string); ok {
				verbatim = append(verbatim, s)
			}
		}
	}
	return MergeControlTokens(found, verbatim), nil
}

// ControlTokens reads Ollama's POST /api/show: the Go template and the model's stop parameters.
func (a *ollama) ControlTokens(ctx context.Context) ([]string, error) {
	var show struct {
		Template   string `json:"template"`
		Parameters string `json:"parameters"` // lines like: stop "<|im_end|>"
	}
	if err := a.postJSON(ctx, "/api/show", map[string]any{"model": a.resolveModel(ctx)}, &show); err != nil {
		return nil, fmt.Errorf("read control tokens: %w", err)
	}
	var stops []string
	for _, ln := range strings.Split(show.Parameters, "\n") {
		f := strings.Fields(ln)
		if len(f) < 2 || f[0] != "stop" {
			continue
		}
		var s string
		if json.Unmarshal([]byte(strings.Join(f[1:], " ")), &s) == nil {
			stops = append(stops, s)
		}
	}
	return MergeControlTokens(ExtractControlTokens(show.Template), stops), nil
}

var (
	_ ControlTokenReader = (*declarative)(nil)
	_ ControlTokenReader = (*ollama)(nil)
)
