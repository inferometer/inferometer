// Package adapters talks to inference engines. One file per engine implements Adapter.
// See docs/ARCHITECTURE.md §4.2 and docs/BENCHMARK_SPEC.md §2.2, §5, §6.1.
package adapters

import (
	"context"
	"encoding/json"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/data"
	"github.com/inferometer/inferometer/schema"
)

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
	// ToolCalls (assistant turns) and ToolCallID (role "tool" turns) carry the OpenAI tool-call structure used by
	// the chat-template checks (BENCHMARK_SPEC §8.4). Only for engines with Caps.Tools.
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
}

// ToolCall is one OpenAI-style function call in an assistant message. Arguments is a JSON string.
type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

type ToolFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// GenRequest is engine-neutral; adapters translate it to native params.
type GenRequest struct {
	Raw      bool // true: /v1/completions with Prompt; false: chat with Messages
	Prompt   string
	Messages []Message
	// Tools are OpenAI tool definitions ({"type":"function","function":{...}}), chat mode only (needs Caps.Tools).
	Tools []any

	MaxTokens   int
	MinTokens   int  // 0 = unset; used where supported
	IgnoreEOS   bool // used where supported
	Temperature float64
	TopK        int // 0 = engine default; 1 = greedy
	TopP        float64
	Seed        *int

	Logprobs       bool
	TopLogprobs    int // top-k alternatives per generated position
	PromptLogprobs int // >0: request logprobs of prompt tokens (teacher forcing), if Caps.PromptLogprobs
	Echo           bool

	// AssistantPrefix (chat mode only, needs Caps.AssistantPrefill): the OAI client appends it as a trailing
	// assistant message so the engine continues that text (assistant prefill). The profile knob
	// knobs.assistant_prefill adds the engine-specific body fields (e.g. continue_final_message).
	AssistantPrefix string
	// OpenReply sends the trailing assistant message even when AssistantPrefix is empty (ReplyOpener).
	OpenReply bool

	NoCache   bool   // disable prompt caching where the engine supports a toggle
	CacheSalt string // per-request prefix-cache salt where supported (vLLM cache_salt); "" = unset
	// KeepSpecialTokens asks the engine not to strip special tokens from the stream (vLLM/SGLang
	// skip_special_tokens:false). Perf requests set it (BENCHMARK_SPEC §5, suite 1.3).
	KeepSpecialTokens bool
	// SoloRequest says this is the only request in flight, so an adapter may attribute engine-global
	// counters (vLLM prefix-cache hits) to it when the response carries no per-request cached-token count.
	SoloRequest bool
	// OnFirstToken, when set, is called once when the first content or reasoning chunk arrives, i.e. when the
	// engine has started serving this request (the runner counts in-flight streams from this point, §6.4).
	OnFirstToken    func()
	ResponseFormat  json.RawMessage // OpenAI response_format, passed through
	DisableThinking bool            // best-effort: chat_template_kwargs / reasoning_effort / "/no_think"
	// ThinkingEffort is the template-specific "off" value when DisableThinking is set: Qwen4 accepts
	// "off", Inkling accepts "none", and an empty value sends only enable_thinking=false.
	ThinkingEffort string
	// ForceThinking overrides the runner's profile-level thinking policy for this request (nil = use
	// the profile policy). Qbench sets it so AIME keeps thinking on in every profile.
	ForceThinking *bool
	Extra         map[string]any // passed through verbatim into the request body
}

type TokenTop struct {
	Token   string
	Logprob float64
	Top     []schema.TokenLogprob
}

type NativeTimings struct {
	PromptTokens int
	GenTokens    int
	PromptMs     float64
	GenMs        float64
	PPTokPerSec  float64
	TGTokPerSec  float64
}

// Finished reports whether the response carries an end-of-stream signal (a finish reason or a clean end).
func (r GenResult) Finished() bool { return r.FinishReason != "" || r.StreamEnded }

// GenResult carries text, usage and raw timing marks. Derived metrics are computed by the runner.
type GenResult struct {
	Text string
	// Reasoning is the reasoning/thinking text the engine returned in its own field (reasoning_content, reasoning,
	// thinking). It is never part of Text. Non-empty Reasoning with empty Text is "answer in reasoning" (§8.3).
	Reasoning    string
	FinishReason string
	// StreamEnded is true when the stream ended the way the protocol says it should: [DONE], a finish_reason, an
	// Ollama done chunk, or a complete non-streaming body. A stream that just stops after partial text has neither
	// a FinishReason nor StreamEnded: it is truncated (BENCHMARK_SPEC §8.3).
	StreamEnded      bool
	PromptTokens     int // from usage (engine-reported)
	CompletionTokens int
	ReasoningTokens  int
	// CountIssue says why CompletionTokens cannot be trusted for a decode speed ("" = it can). Set by the runner.
	CountIssue string

	T0     time.Time   // request sent
	TFirst time.Time   // first content token chunk received
	TLast  time.Time   // last token chunk received
	Chunks []ChunkMark // arrival time + tokens in chunk (estimated 1 if unknown)

	Native *NativeTimings
	// Draft is the engine's own count of drafted and accepted tokens for this request; nil = it reported none.
	Draft *schema.DraftCounts
	// CachedTokens is the engine-reported number of prompt tokens served from a cache (llama.cpp timings.cache_n,
	// usage.prompt_tokens_details.cached_tokens, vLLM prefix-cache counter delta). nil = the engine reports none
	// ("unverified"); 0 = verified miss.
	CachedTokens   *int
	Logprobs       []TokenTop // generated positions
	PromptLogprobs []TokenTop // prompt positions, when requested and supported
	// ToolCalls are the tool calls the engine returned (OpenAI message.tool_calls, streamed as deltas).
	// Empty when the engine called no tool or does not support tools (Caps.Tools).
	ToolCalls []ToolCall
}

// Load is a snapshot of how busy an engine is (BENCHMARK_SPEC §6.4, §6.6). Each part is valid only when its Have
// flag is set; an engine that exposes nothing has no LoadReader at all.
type Load struct {
	Running, Waiting int  // requests currently running / queued
	HaveGauges       bool // Running and Waiting are meaningful
	Requests         float64
	HaveRequests     bool // Requests is a monotonic count of finished requests
	GenTokens        float64
	HaveTokens       bool // GenTokens is a monotonic count of generated tokens (used when no request counter exists)
	// Stamp changes whenever the engine did work that is otherwise invisible (Ollama /api/ps expires_at moves on
	// every finished request). Only compared for equality between two reads; "" = none.
	Stamp string
}

// HasCounters reports whether two Loads can be diffed to detect foreign traffic.
func (l Load) HasCounters() bool { return l.HaveRequests || l.HaveTokens }

// LoadReader is implemented by adapters whose engine exposes load counters. Reads are cheap GETs; an error
// means "unavailable right now" and callers fail soft.
type LoadReader interface {
	Load(ctx context.Context) (Load, error)
}

// LoadAvailability is implemented by LoadReaders that may have no counters at all (a declarative engine without
// a `load:` section). HasLoad false means "no counters": the runner then skips idle waits and foreign-traffic
// checks up front instead of probing.
type LoadAvailability interface {
	HasLoad() bool
}

// LoaderFor returns a as a LoadReader, or nil when it has none or declares it has no counters.
func LoaderFor(a Adapter) LoadReader {
	lr, ok := a.(LoadReader)
	if !ok {
		return nil
	}
	if av, ok := a.(LoadAvailability); ok && !av.HasLoad() {
		return nil
	}
	return lr
}

type ChunkMark struct {
	At     time.Time
	Tokens int
}

type Caps struct {
	RawCompletions    bool
	Tokenize          bool
	Logprobs          bool
	PromptLogprobs    bool
	Echo              bool
	AssistantPrefill  bool // engine continues a trailing assistant message (profile knob assistant_prefill)
	IgnoreEOS         bool
	MinTokens         bool
	JSONSchema        bool
	CachePromptToggle bool
	// CacheControl is how perf requests make the prompt cache miss (BENCHMARK_SPEC §5): "toggle" (a body
	// switch such as llama.cpp cache_prompt:false), "salt" (a per-request cache_salt), "launch" (no per-request
	// switch; the engine must be launched with its cache-disable flag), or "none" (no control; the runner adds a
	// per-request nonce). Empty means "none" for older adapters.
	CacheControl     string
	CacheSalt        bool     // accepts a per-request prefix-cache salt (vLLM/SGLang cache_salt)
	CacheDisableArgs []string // launch arguments that disable a resident conversation cache (cache_control "launch")
	// CacheBuster is an extra per-request fallback even when CacheControl is set: "nonce" prepends a fresh
	// nonce to perf prompts (an engine whose launch flag is necessary but not sufficient).
	CacheBuster string
	// RequiredLaunchArgs are launch arguments the client must add to a compare launch when the manifest
	// template lacks them (e.g. --jinja so the model's chat template honours request kwargs).
	RequiredLaunchArgs []string
	NativeTimings      bool
	Tools              bool // chat messages may carry tool calls/results (declared by the engine profile; the engine may still reject)
	MaxSlots           int  // 0 = unknown
	// LogprobSemantics: "raw" | "post_sampling" | "unknown" (ARCHITECTURE §7)
	LogprobSemantics string
}

type Adapter interface {
	Name() string
	// Detect returns 0..100 confidence that baseURL is served by this engine.
	Detect(ctx context.Context) (int, error)
	// Probe fills engine + model metadata (BENCHMARK_SPEC §2.2, §2.3).
	Probe(ctx context.Context) (schema.EngineInfo, schema.ModelInfo, error)
	// Tokenize returns the token count; ok=false if the engine has no tokenize endpoint.
	Tokenize(ctx context.Context, text string) (n int, ok bool, err error)
	// Complete performs one streaming generation and records timing marks.
	Complete(ctx context.Context, req GenRequest) (GenResult, error)
	Capabilities() Caps
	// ParseFlags normalizes a launch command into canonical keys + extras (BENCHMARK_SPEC §2.4).
	ParseFlags(cmdline string) (flags map[string]any, extra map[string]any)
}

// LocalModelPathProvider is optionally implemented by adapters whose probe learns
// where the engine loaded its model from (e.g. llama.cpp model_path, SGLang
// model_path, vLLM /v1/models root). It is a hint, not identity: callers must
// verify the path exists on this host before reading it and must never record it
// in the run document.
type LocalModelPathProvider interface {
	LocalModelPath() string
}

// ModelBytesReporter is optionally implemented by adapters whose engine reports the size of the model it serves
// (Ollama). The value is valid after Probe; 0 means not reported. It is the fallback for model files the client
// cannot read itself, and callers must not use it for a remote engine.
type ModelBytesReporter interface {
	ReportedModelBytes() int64
}

// DraftingReporter is optionally implemented by adapters whose engine can say whether it drafts (speculative decoding).
// nil means that it says nothing. Some engines only count drafted tokens, so the answer can change during a run.
type DraftingReporter interface {
	ReportsDrafting(ctx context.Context) *bool
}

// ReplyOpener is optionally implemented by adapters whose engine can show the prompt that its chat template makes, or can go on writing an
// assistant message. A model that thinks first whatever the request says can then be asked with its reply already opened: the prompt ends
// where the reply's text begins, or after an empty thinking block.
type ReplyOpener interface {
	CanOpenReply() bool
	// OpenReply changes a chat request into one whose reply is already opened and starts with block ("" = with nothing). effort is the
	// template's word for no thinking.
	OpenReply(ctx context.Context, req *GenRequest, effort, block string) error
	// ThinkingBlock returns the empty thinking block that the chat template puts, or would put, at the start of a reply; "" = none seen.
	ThinkingBlock(ctx context.Context, messages []Message, effort string) string
}

// Factory builds an adapter for baseURL (e.g. "http://127.0.0.1:8080") and optional model id.
type Factory func(baseURL, model string, hc *http.Client) Adapter

var (
	regMu    sync.RWMutex
	registry = map[string]Factory{}
)

// Register is called from each adapter file's init().
func Register(name string, f Factory) {
	regMu.Lock()
	defer regMu.Unlock()
	registry[name] = f
}

func Names() []string {
	regMu.RLock()
	defer regMu.RUnlock()
	out := make([]string, 0, len(registry))
	for n := range registry {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

func Get(name string) (Factory, bool) {
	regMu.RLock()
	defer regMu.RUnlock()
	f, ok := registry[name]
	return f, ok
}

// LaunchArgsForEngine returns the launch arguments the client must add to a compare launch for the named
// engine: cache-disable flags (cache_control: launch) and required profile flags (e.g. --jinja). It reads
// the catalog only, so it has no side effects on a test or a custom adapter factory.
func LaunchArgsForEngine(name string) []string {
	if name == "" {
		return nil
	}
	cat, err := data.Load()
	if err != nil {
		return nil
	}
	id := strings.ReplaceAll(strings.ToLower(name), ".", "")
	for _, e := range cat.Engines {
		if e.ID != id && !strings.EqualFold(e.Engine, name) && !strings.EqualFold(e.Name, name) {
			continue
		}
		api := e.API
		if api == nil && e.CoreEngine != "" {
			for _, c := range cat.Engines {
				if c.ID == e.CoreEngine || strings.EqualFold(c.Engine, e.CoreEngine) {
					api = c.API
					break
				}
			}
		}
		if api == nil {
			return nil
		}
		out := append([]string(nil), api.CacheDisableArgs...)
		return append(out, api.RequiredLaunchArgs...)
	}
	return nil
}

// ForEngine resolves an engine selected by the manifest (catalog id, engine or display name) to its
// registered adapter without probing the endpoint. A fork or wrapper with no `api:` profile of its own
// inherits its core engine's adapter (llamafile -> llama.cpp).
func ForEngine(name string) (Factory, bool) {
	if name == "" {
		return nil, false
	}
	if f, ok := Get(name); ok {
		return f, true
	}
	cat, err := data.Load()
	if err != nil {
		return nil, false
	}
	id := strings.ReplaceAll(strings.ToLower(name), ".", "")
	for _, e := range cat.Engines {
		if e.ID != id && !strings.EqualFold(e.Engine, name) && !strings.EqualFold(e.Name, name) {
			continue
		}
		if f, ok := Get(e.Engine); ok {
			return f, true
		}
		if e.CoreEngine != "" {
			for _, c := range cat.Engines {
				if c.ID == e.CoreEngine || strings.EqualFold(c.Engine, e.CoreEngine) {
					return Get(c.Engine)
				}
			}
		}
		return nil, false
	}
	return nil, false
}
