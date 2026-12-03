package schema

// PelicanPrompt is the fixed instruction for the pelican canary. Every pelican submission must use it verbatim so
// the gallery compares models on the same request rather than on per-run prompting skill.
const PelicanPrompt = `Create a single self-contained SVG (viewBox 0 0 512 512) of a pelican riding a unicycle. ` +
	`Use only SVG shapes, paths and text. No external images, no scripts, no HTML, no CSS imports. ` +
	`Return only the SVG code.`

// MaxPelicanSVGBytes matches the gallery sanitizer's storage cap.
const MaxPelicanSVGBytes = 128 << 10

// PelicanResult is one fixed-prompt SVG generation: the wall-clock and token accounting plus the output itself.
// It is a canary, not a benchmark: no ranks or aggregates are derived from these numbers.
type PelicanResult struct {
	Prompt                 string  `json:"prompt"`
	WallS                  float64 `json:"wall_s"`
	TTFTMS                 float64 `json:"ttft_ms"`
	PromptTokens           int     `json:"prompt_tokens"`
	CompletionTokens       int     `json:"completion_tokens"`
	ReasoningTokens        int     `json:"reasoning_tokens"`
	TokensPerSecond        float64 `json:"tokens_per_second"`
	OverallTokensPerSecond float64 `json:"overall_tokens_per_second"`
	FinishReason           string  `json:"finish_reason,omitempty"`
	StreamEnded            bool    `json:"stream_ended"`
	SVG                    string  `json:"svg,omitempty"`
	SVGBytes               int     `json:"svg_bytes"`
	ValidSVG               bool    `json:"valid_svg"`
	ReasoningChars         int     `json:"reasoning_chars"`
	MaxTokens              int     `json:"max_tokens,omitempty"`
	Seed                   int     `json:"seed,omitempty"`
	Temperature            float64 `json:"temperature,omitempty"`
	DisableThinking        bool    `json:"disable_thinking,omitempty"`
}

// validate checks the canary block. A pelican run may fail to draw (ValidSVG false, empty SVG) and still be a
// valid record: the failure is the result. Only the accounting has hard bounds.
func (p *PelicanResult) validate(v *validator) {
	if p.Prompt != PelicanPrompt {
		v.add("pelican.prompt", "must be the fixed pelican prompt")
	}
	if p.WallS <= 0 {
		v.add("pelican.wall_s", "must be > 0")
	} else {
		v.num("pelican.wall_s", p.WallS, 7*24*3600)
	}
	v.num("pelican.ttft_ms", p.TTFTMS, 7*24*3600*1000)
	v.num("pelican.tokens_per_second", p.TokensPerSecond, 1e6)
	v.num("pelican.overall_tokens_per_second", p.OverallTokensPerSecond, 1e6)
	v.nonNeg("pelican.prompt_tokens", p.PromptTokens, 1<<30)
	v.nonNeg("pelican.completion_tokens", p.CompletionTokens, 1<<30)
	v.nonNeg("pelican.reasoning_tokens", p.ReasoningTokens, 1<<30)
	v.nonNeg("pelican.svg_bytes", p.SVGBytes, MaxPelicanSVGBytes)
	v.nonNeg("pelican.reasoning_chars", p.ReasoningChars, 1<<30)
	v.nonNeg("pelican.max_tokens", p.MaxTokens, 1<<30)
	if len(p.SVG) > MaxPelicanSVGBytes {
		v.add("pelican.svg", "is %d bytes, over the %d-byte limit", len(p.SVG), MaxPelicanSVGBytes)
	}
	if p.SVGBytes > 0 && p.SVGBytes != len(p.SVG) {
		v.add("pelican.svg_bytes", "must equal len(pelican.svg)")
	}
	switch p.FinishReason {
	case "", "stop", "length", "content_filter", "tool_calls", "error":
	default:
		v.add("pelican.finish_reason", "unknown finish reason %q", p.FinishReason)
	}
}
