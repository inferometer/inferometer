// Package data embeds the seed catalog (GPUs, CPUs, engines, base models, quant classes, aliases)
// that seeds the canonical dimension tables (docs/DATA_MODEL.md §2.1) and drives client-side
// flag normalization (docs/BENCHMARK_SPEC.md §2.4).
package data

import (
	"bytes"
	"embed"
	"fmt"
	"io/fs"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"
)

//go:embed gpus.yaml cpus.yaml models.yaml quant_classes.yaml aliases.yaml settings.yaml engines/*.yaml
var files embed.FS

// GPU mirrors gpu_models + gpu_pci_ids. Pointer fields are nil when not applicable/unknown
// (e.g. unified-memory Apple parts have no fixed VRAM).
type GPU struct {
	Vendor        string   `yaml:"vendor"`
	Name          string   `yaml:"name"`
	Slug          string   `yaml:"slug"`
	Arch          string   `yaml:"arch"`
	Generation    string   `yaml:"generation"`
	Chip          string   `yaml:"chip"`
	VRAMGB        *float64 `yaml:"vram_gb"`
	MemType       string   `yaml:"mem_type"`
	MemBusBits    int      `yaml:"mem_bus_bits"`
	SpecMemBWGBs  float64  `yaml:"spec_mem_bw_gbs"`
	SpecFP16TFLOP float64  `yaml:"spec_fp16_tflops"`
	PCIeGenMax    int      `yaml:"pcie_gen_max"`
	// PCIeLanesMax is the electrical width of the card itself, from a published specification; 0 = not confirmed.
	PCIeLanesMax int  `yaml:"pcie_lanes_max"`
	ReleaseYear  int  `yaml:"release_year"`
	IsIGPU       bool `yaml:"is_igpu"`
	IsApple      bool `yaml:"is_apple"`
	// PCIIDs are lowercase "vendor:device" strings, e.g. "10de:1e84".
	PCIIDs []string `yaml:"pci_ids"`
	// SharedPCIIDs are ids this card has in common with the card that lists them in PCIIDs (1002:744c is the RX 7900 XTX,
	// XT and GRE), so such an id alone does not identify either.
	SharedPCIIDs []string `yaml:"shared_pci_ids"`
}

// CPU mirrors cpu_models.
type CPU struct {
	Vendor         string   `yaml:"vendor"`
	Name           string   `yaml:"name"`
	Slug           string   `yaml:"slug"`
	Arch           string   `yaml:"arch"`
	Generation     string   `yaml:"generation"`
	Cores          int      `yaml:"cores"`
	Threads        int      `yaml:"threads"`
	ISA            []string `yaml:"isa"`
	SpecMemChannel int      `yaml:"spec_mem_channels"` // 0 = unknown / n/a
	ReleaseYear    int      `yaml:"release_year"`
	// CPUID is the stable silicon identity (CPUID leaf-1 family/model/stepping, decimal). 0 = unknown;
	// the server matches a submission by (vendor, family, model, stepping) before falling back to the name.
	Family   int `yaml:"family"`
	Model    int `yaml:"model"`
	Stepping int `yaml:"stepping"`
}

// Probe describes how the client detects the engine (BENCHMARK_SPEC §2.2).
type Probe struct {
	Detect       []string `yaml:"detect"`
	NativeTiming string   `yaml:"native_timing"`
	Tokenize     string   `yaml:"tokenize"`
	Notes        string   `yaml:"notes"`
}

// Engine is one engines/*.yaml manifest.
type Engine struct {
	ID      string `yaml:"id"`
	Engine  string `yaml:"engine"`
	Name    string `yaml:"name"`
	RepoURL string `yaml:"repo_url"`
	// ColorIndex is the engine's stable palette slot on the site (0..7), or nil for engines drawn in the grey
	// "Other" bucket. It is explicit in the YAML so adding an engine never shifts another engine's colour.
	ColorIndex *int   `yaml:"color_index"`
	CoreEngine string `yaml:"core_engine"` // id of the upstream engine this one derives from, "" if none
	// Relation to CoreEngine: "fork" (its own modified copy of the upstream code, e.g. ik_llama.cpp, KoboldCpp,
	// PolyStrata) or "wrapper" (launches/embeds an essentially unmodified upstream, e.g. Ollama, LM Studio).
	Relation string   `yaml:"relation"`
	Backends []string `yaml:"backends"`
	Formats  []string `yaml:"formats"`
	Probe    Probe    `yaml:"probe"`
	Install  any      `yaml:"install"` // null until comparative mode
	// ProcessMatch: regexes matched against the exe/command line of the local process serving the
	// endpoint. Used when the HTTP API can't tell engines apart (PolyStrata reports service "strata").
	ProcessMatch []string `yaml:"process_match"`
	// API is the declarative client profile (see engines/README.md). nil = no declarative adapter.
	API *API `yaml:"api"`

	// Flag normalization (docs/BENCHMARK_SPEC.md §2.4).
	Binaries        []string `yaml:"binaries"`         // launcher names skipped as positionals (llama-server, vllm, serve, ...)
	PositionalModel bool     `yaml:"positional_model"` // first remaining positional is the model
	// FlagMap maps every raw spelling (long and short aliases) to a canonical key. settings.yaml names the keys.
	FlagMap map[string]string `yaml:"flag_map"`
	// Negations: raw spelling that sets the canonical key to false (e.g. --no-mmap -> mmap).
	Negations map[string]string `yaml:"negations"`
	// Fixed: raw spelling -> "key=value"; flag takes no value (e.g. --usevulkan -> backend=vulkan).
	Fixed map[string]string `yaml:"fixed"`
	// ValueTypes: canonical key -> bool|int|float|string|path.
	ValueTypes map[string]string `yaml:"value_types"`
	// BoolStyle is documentation of how booleans are expressed on this engine.
	BoolStyle  string   `yaml:"bool_style"`
	Repeatable []string `yaml:"repeatable"` // canonical keys collected into lists
	// Ignore lists raw flags that never reach engine.flags (value consumed): host, port, secrets. A flag that is also in
	// FlagMap still counts as a launch setting, with its value hidden (flags.ParseLaunch).
	Ignore []string          `yaml:"ignore"`
	EnvMap map[string]string `yaml:"env_map"` // env var -> canonical key
	// Implies: if canonical key (left) is present, set key (right) to true.
	Implies map[string]string `yaml:"implies"`
	// Drafting says what the engine does when no setting asks for drafting (docs/BENCHMARK_SPEC.md §6.7).
	Drafting DraftingRule `yaml:"drafting"`
}

// DraftingRule is what a launch command says about drafting (speculative decoding) beyond the settings in Implies.
type DraftingRule struct {
	// Default without any drafting setting. "off": the engine never drafts unasked. "depends": it does when the model,
	// its pack, a file next to it or a saved setting brings a drafter, so a command without drafting settings proves nothing.
	Default string `yaml:"default"`
	// OffWhen: the engine is known not to draft when every key of one of these sets is turned off. For engines whose
	// default is "depends".
	OffWhen [][]string `yaml:"off_when"`
	// HiddenBy lists raw flags that load settings from a file, where drafting can be turned on out of sight.
	HiddenBy []string `yaml:"hidden_by"`
	// Source is where in the engine's source or docs this was read: repository, commit, file.
	Source string `yaml:"source"`
}

// BaseModel mirrors base_models. Params are in billions.
type BaseModel struct {
	ID            string   `yaml:"id"`
	Slug          string   `yaml:"slug"`
	Name          string   `yaml:"name"`
	GGUFName      string   `yaml:"gguf_name"` // general.name from the GGUF header (e.g. "Ornith-1.5-9B"); "" = unknown
	Family        string   `yaml:"family"`
	Arch          string   `yaml:"arch"`
	ParamsTotal   *float64 `yaml:"params_total"`
	ParamsActive  *float64 `yaml:"params_active"`
	IsMoE         bool     `yaml:"is_moe"`
	ExpertsTotal  *int     `yaml:"experts_total"`
	ExpertsActive *int     `yaml:"experts_active"`
	HFRepo        string   `yaml:"hf_repo"`
	// HFDownloads is the Hub's 30-day download count for the base model, summed over its repos. nil = not measured;
	// scripts/sync-models.py writes it on the weekly catalog-sync PR, and the server shows it in the admin queues.
	HFDownloads *int64  `yaml:"hf_downloads"`
	RefpackVer  *string `yaml:"refpack_version"`
}

// QuantEntry maps a (format, quant type string) to a quant class and nominal bpw.
type QuantEntry struct {
	Format string  `yaml:"format"`
	Quant  string  `yaml:"quant"`
	Class  string  `yaml:"class"`
	BPW    float64 `yaml:"bpw"`
	Note   string  `yaml:"note"`
}

// BPWClass is a threshold rule for formats with a continuous bpw (EXL2/EXL3, ...): Min <= bpw < Max.
type BPWClass struct {
	Class string  `yaml:"class"`
	Min   float64 `yaml:"min"`
	Max   float64 `yaml:"max"`
}

// QuantCatalog is quant_classes.yaml.
type QuantCatalog struct {
	Classes    []string     `yaml:"classes"`
	Entries    []QuantEntry `yaml:"quants"`
	BPWClasses []BPWClass   `yaml:"bpw_classes"`
	// ContinuousFormats lists formats classified through BPWClasses (EXL2/EXL3 "4.0bpw").
	ContinuousFormats []string `yaml:"continuous_formats"`
}

// Alias seeds aliases(kind, alias_text, canonical_id). Canonical is a slug (id for engines/models).
type Alias struct {
	Kind      string `yaml:"kind"` // gpu|cpu|engine|model|quant
	Text      string `yaml:"alias"`
	Canonical string `yaml:"canonical"`
}

// LaunchSetting is the plain-language description of one canonical launch setting (settings.yaml).
type LaunchSetting struct {
	Label     string `yaml:"label"`
	Group     string `yaml:"group"`      // compute | context | memory | caching | drafting | output
	GPUChoice bool   `yaml:"gpu_choice"` // only says which GPU to use
	Skip      bool   `yaml:"skip"`       // parsed, but not a setting that affects inference
}

// Settings is settings.yaml.
type Settings struct {
	ByKey       map[string]LaunchSetting `yaml:"settings"`     // canonical key -> description
	IgnoreFlags []string                 `yaml:"ignore_flags"` // flags without dashes that are never settings, on any engine
	PublicWords []string                 `yaml:"public_words"` // the only words a published setting value may contain
}

// Catalog is the whole embedded dataset.
type Catalog struct {
	GPUs    []GPU
	CPUs    []CPU
	Engines []Engine
	Models  []BaseModel
	Quants  QuantCatalog
	Aliases []Alias
	// Settings names the canonical launch settings of the engines.
	Settings Settings
}

func decode(name string, out any) error {
	b, err := files.ReadFile(name)
	if err != nil {
		return err
	}
	dec := yaml.NewDecoder(bytes.NewReader(b))
	dec.KnownFields(true)
	if err := dec.Decode(out); err != nil {
		return fmt.Errorf("decode %s: %w", name, err)
	}
	return nil
}

// Load parses and validates the embedded catalog.
func Load() (*Catalog, error) {
	c := &Catalog{}
	var gf struct {
		GPUs []GPU `yaml:"gpus"`
	}
	var cf struct {
		CPUs []CPU `yaml:"cpus"`
	}
	var mf struct {
		Models []BaseModel `yaml:"models"`
	}
	var af struct {
		Aliases []Alias `yaml:"aliases"`
	}
	for name, out := range map[string]any{"gpus.yaml": &gf, "cpus.yaml": &cf, "models.yaml": &mf, "aliases.yaml": &af, "quant_classes.yaml": &c.Quants, "settings.yaml": &c.Settings} {
		if err := decode(name, out); err != nil {
			return nil, err
		}
	}
	c.GPUs, c.CPUs, c.Models, c.Aliases = gf.GPUs, cf.CPUs, mf.Models, af.Aliases
	ents, err := fs.Glob(files, "engines/*.yaml")
	if err != nil {
		return nil, err
	}
	sort.Strings(ents)
	for _, n := range ents {
		var e Engine
		if err := decode(n, &e); err != nil {
			return nil, err
		}
		want := strings.TrimSuffix(strings.TrimPrefix(n, "engines/"), ".yaml")
		if e.ID != want {
			return nil, fmt.Errorf("engine file %s declares id %q (want %q)", n, e.ID, want)
		}
		c.Engines = append(c.Engines, e)
	}
	if err := c.Validate(); err != nil {
		return nil, err
	}
	return c, nil
}

// EngineProfileYAML returns the exact embedded bytes of engines/<id>.yaml (the declarative engine profile).
func EngineProfileYAML(id string) ([]byte, bool) {
	if id == "" || strings.ContainsAny(id, `/\.`) {
		return nil, false
	}
	b, err := files.ReadFile("engines/" + id + ".yaml")
	return b, err == nil
}

// Engine returns the engine with the given id.
func (c *Catalog) Engine(id string) (*Engine, bool) {
	for i := range c.Engines {
		if c.Engines[i].ID == id {
			return &c.Engines[i], true
		}
	}
	return nil, false
}

// ClassifyBPW returns the quant class for a continuous bits-per-weight value, or "".
func (q *QuantCatalog) ClassifyBPW(bpw float64) string {
	for _, r := range q.BPWClasses {
		if bpw >= r.Min && bpw < r.Max {
			return r.Class
		}
	}
	return ""
}

// LookupQuant finds an entry case-insensitively. When the format is unknown (older clients and
// engines that do not report one), fall back to the quant name if every match agrees on the class
// and bpw; an ambiguous name is still not guessed.
func (q *QuantCatalog) LookupQuant(format, quant string) (QuantEntry, bool) {
	for _, e := range q.Entries {
		if e.Format == format && equalFold(e.Quant, quant) {
			return e, true
		}
	}
	if format != "" && !equalFold(format, "unknown") {
		return QuantEntry{}, false
	}
	var found QuantEntry
	n := 0
	for _, e := range q.Entries {
		if !equalFold(e.Quant, quant) {
			continue
		}
		if n == 0 {
			found = e
		} else if e.Class != found.Class || e.BPW != found.BPW {
			return QuantEntry{}, false
		}
		n++
	}
	return found, n > 0
}

// ---------- declarative client profile (engines/README.md "api:") ----------

// API describes how the client identifies, probes and drives an OpenAI-compatible engine.
type API struct {
	DetectedBy       string            `yaml:"detected_by"`             // evidence string, e.g. "GET /health service"
	Detect           APIDetect         `yaml:"detect"`                  // identification rules
	Probe            APIProbe          `yaml:"probe"`                   // metadata extraction
	Endpoints        APIEndpoints      `yaml:"endpoints"`               // paths and tokenize
	Knobs            APIKnobs          `yaml:"knobs"`                   // request-body templates
	Timings          APITimings        `yaml:"timings"`                 // native timings format
	Runtime          *APIRuntime       `yaml:"runtime"`                 // wrapped runtime learned from completion chunks
	WrapperChain     []APIWrapper      `yaml:"wrapper_chain"`           // wrappers, outermost first
	Caps             APICaps           `yaml:"caps"`                    // static capability flags
	Load             *APILoad          `yaml:"load"`                    // engine load counters for foreign-traffic checks (suite 1.3)
	ControlTokens    *APIControlTokens `yaml:"control_tokens"`          // where the model's chat-template control tokens can be read (suite 1.3)
	LogprobSemantics string            `yaml:"logprob_semantics"`       // raw | post_sampling | unknown
	Anthropic        string            `yaml:"anthropic_messages_path"` // informational: Anthropic-compatible path
	// CacheControl says how the client can make perf requests miss the prompt cache (BENCHMARK_SPEC §5):
	// "toggle" (a request-body knob, e.g. cache_prompt:false), "salt" (a per-request cache_salt), "launch"
	// (the engine has no per-request switch; it must be launched with CacheDisableArgs), or "none" (no control,
	// so the runner uses a per-request nonce). Empty is derived from the knobs.
	CacheControl string `yaml:"cache_control"`
	// CacheDisableArgs are the launch arguments that disable a resident conversation cache, e.g.
	// ["--prompt-cache", "0"]. Recorded in the run's launch command/flags; the client warns when a local
	// launch command lacks them. Only meaningful with cache_control: launch.
	CacheDisableArgs []string `yaml:"cache_disable_args"`
	// CacheBuster asks the runner to prepend a fresh nonce to every perf prompt even when CacheControl is
	// not "none". "nonce" is for engines where a launch flag is necessary but not sufficient (the wrapper
	// still reuses the previous request's prefix). Empty means no extra fallback.
	CacheBuster string `yaml:"cache_buster"`
	// RequiredLaunchArgs are launch arguments the client adds to a compare launch when the manifest
	// template lacks them (e.g. --jinja so the model's chat template is used and enable_thinking=false
	// is honoured). They are not cache controls; cache_disable_args is separate.
	RequiredLaunchArgs []string `yaml:"required_launch_args"`
}

// APICond is one JSON-path condition. All set operators must hold (AND); with [*] paths any element may satisfy.
type APICond struct {
	Path     string   `yaml:"path"`
	Exists   *bool    `yaml:"exists"`
	Equals   string   `yaml:"equals"` // case-insensitive string equality
	Regex    string   `yaml:"regex"`
	Gt       *float64 `yaml:"gt"`
	NonEmpty bool     `yaml:"nonempty"`
}

// APIDetectRule: GET path; matches when it answers 2xx JSON and every When condition holds (no When: 2xx is enough).
// A matching Deny rule forces the whole score to 0.
type APIDetectRule struct {
	Get   string    `yaml:"get"`
	When  []APICond `yaml:"when"`
	Score int       `yaml:"score"`
	Deny  bool      `yaml:"deny"`
}

type APIDetect struct {
	Combine string          `yaml:"combine"` // max (default) | sum
	Cap     int             `yaml:"cap"`     // upper bound, default 100
	Rules   []APIDetectRule `yaml:"rules"`
}

// APISelect picks one element of a list as the source root.
type APISelect struct {
	Path   string    `yaml:"path"`
	Skip   []APICond `yaml:"skip"`    // elements matching are never chosen
	Prefer []APICond `yaml:"prefer"`  // preferred when no model id was configured
	IDPath string    `yaml:"id_path"` // matched against the configured model id
}

type APISource struct {
	Name        string     `yaml:"name"`
	Get         string     `yaml:"get"`
	Required    bool       `yaml:"required"`     // failure aborts Probe
	LivenessKey string     `yaml:"liveness_key"` // body ignored; failure recorded in evidence.raw[key]
	Select      *APISelect `yaml:"select"`
	// Format "prometheus": the text metrics become {values: {name: number}, labels: {name: {label: text}}}.
	Format string `yaml:"format"`
}

// APIMap rewrites a string by the first matching regex.
type APIMap struct {
	Match string `yaml:"match"`
	Value string `yaml:"value"`
}

// APIExtract is one candidate for a probe field; the first candidate that yields a value wins.
type APIExtract struct {
	From        string   `yaml:"from"` // source name, or "runtime" (learned from a completion)
	Path        string   `yaml:"path"`
	Value       string   `yaml:"value"` // constant (no From)
	Regex       string   `yaml:"regex"` // applied to the string value
	Group       int      `yaml:"group"` // regex group to keep
	StripPrefix string   `yaml:"strip_prefix"`
	Basename    bool     `yaml:"basename"` // keep last path element (never keep full paths)
	Map         []APIMap `yaml:"map"`      // first matching regex wins; no match = no value
	Min         *int     `yaml:"min"`      // numbers: clamp up (value counts as found even if 0)
	Gt          *float64 `yaml:"gt"`       // number -> bool(value > gt)
	// Definite is for spec_decoding: an empty, zero, null, "none" or false value means that the engine does not draft.
	// Without it such a value says nothing (a draft counter is also 0 on a server that has not drafted yet).
	Definite bool `yaml:"definite"`
}

type APIRawCopy struct {
	From string   `yaml:"from"`
	Path string   `yaml:"path"`
	Keys []string `yaml:"keys"`
}

type APIFields struct {
	EngineName   []APIExtract `yaml:"engine_name"`
	Version      []APIExtract `yaml:"version"`
	Commit       []APIExtract `yaml:"commit"`
	Backend      []APIExtract `yaml:"backend"`
	NCtx         []APIExtract `yaml:"n_ctx"`
	Slots        []APIExtract `yaml:"slots"`
	SpecDecoding []APIExtract `yaml:"spec_decoding"`
	ModelFile    []APIExtract `yaml:"model_file"` // basename is forced
	HFRepo       []APIExtract `yaml:"hf_repo"`
	// ModelRef goes to hf_repo when it looks like "org/name", else to the file name (basename).
	ModelRef          []APIExtract            `yaml:"model_ref"`
	ServedIDs         []APIExtract            `yaml:"served_ids"` // all candidates are collected (deduplicated)
	LMStudioQuant     []APIExtract            `yaml:"lmstudio_quant"`
	GGUFArch          []APIExtract            `yaml:"gguf_arch"`
	GGUFFileType      []APIExtract            `yaml:"gguf_file_type"`
	GGUFContextLength []APIExtract            `yaml:"gguf_context_length"`
	Raw               map[string][]APIExtract `yaml:"raw"` // evidence.raw entries (non-empty only)
	RawCopy           []APIRawCopy            `yaml:"raw_copy"`
}

type APIProbeIf struct {
	Source string    `yaml:"source"`
	When   []APICond `yaml:"when"`
}

type APIProbe struct {
	Sources []APISource `yaml:"sources"`
	Fields  APIFields   `yaml:"fields"`
	// SetModel: use served_ids[0] as the request model id when none was configured.
	SetModel bool `yaml:"set_model"`
	// RequestIf: send a 1-token completion during Probe (to learn `runtime`) when the condition holds.
	RequestIf *APIProbeIf `yaml:"request_if"`
}

type APITokenize struct {
	Path       string         `yaml:"path"`
	Body       map[string]any `yaml:"body"`        // template: "$text", "$model" (key dropped when empty)
	CountPaths []string       `yaml:"count_paths"` // first usable: number > 0, or array length
}

type APIEndpoints struct {
	ChatPrefix     string       `yaml:"chat_prefix"`     // default /v1; {prefix}/chat/completions, {prefix}/completions
	RawCompletions bool         `yaml:"raw_completions"` // false: raw prompts are sent as one user chat turn
	Tokenize       *APITokenize `yaml:"tokenize"`
	// ApplyTemplate is a POST route that returns {"prompt": ...}: the text that the model's chat template makes of {"messages": ...}.
	// With it and raw_completions the client can open the reply of a model that always thinks first (BENCHMARK_SPEC §8.1a).
	ApplyTemplate string `yaml:"apply_template"`
}

// APIKnobs are request-body templates merged over the OpenAI body when the GenRequest asks for the feature.
// Variables: "$min_tokens", "$top_logprobs" (min 1), "$prompt_logprobs", "$cache_salt".
type APIKnobs struct {
	DisableThinking map[string]any `yaml:"disable_thinking"`
	NoCache         map[string]any `yaml:"no_cache"`
	IgnoreEOS       map[string]any `yaml:"ignore_eos"`
	MinTokens       map[string]any `yaml:"min_tokens"`
	Logprobs        map[string]any `yaml:"logprobs"` // extra to the standard OpenAI logprobs fields
	PromptLogprobs  map[string]any `yaml:"prompt_logprobs"`
	// AssistantPrefill: body fields that make the engine continue a trailing assistant message, e.g.
	// {continue_final_message: true, add_generation_prompt: false} (vLLM/SGLang style). Absent = unsupported.
	AssistantPrefill map[string]any `yaml:"assistant_prefill"`
	// KeepSpecialTokens: body fields so special tokens are not stripped from the stream, e.g. {skip_special_tokens: false}
	// (vLLM/SGLang perf requests, BENCHMARK_SPEC §5, suite 1.3). Absent = the engine has no such switch.
	KeepSpecialTokens map[string]any `yaml:"keep_special_tokens"`
	// CacheSalt: body fields isolating the prefix cache per request, e.g. {cache_salt: "$cache_salt"} (suite 1.3).
	CacheSalt map[string]any `yaml:"cache_salt"`
	// ThinkingAlwaysOn: "" | possible (knob only lowers effort; model may still reason) | yes. Informational.
	ThinkingAlwaysOn string `yaml:"thinking_always_on"`
}

type APITimings struct {
	Format   string `yaml:"format"`   // none | llama_cpp_timings | lmstudio_stats | koboldcpp_perf
	Field    string `yaml:"field"`    // stream chunk key override
	Endpoint string `yaml:"endpoint"` // koboldcpp_perf
}

// APILoad says where the engine exposes how busy it is (BENCHMARK_SPEC §6.6, §6.4). Format "prometheus" reads
// /metrics: Running and Waiting name gauges, Requests lists counters of finished requests (summed), Tokens lists
// counters of generated tokens (used when no request counter exists). Format "llamacpp" reads /slots (busy slot
// count) and, when --metrics is on, /metrics with the same fields. Every part is optional; none = unavailable.
type APILoad struct {
	Format   string   `yaml:"format"` // prometheus | llamacpp
	Running  []string `yaml:"running"`
	Waiting  []string `yaml:"waiting"`
	Requests []string `yaml:"requests"`
	Tokens   []string `yaml:"tokens"`
}

type APIRuntime struct {
	ChunkField  string `yaml:"chunk_field"`
	NamePath    string `yaml:"name_path"`
	VersionPath string `yaml:"version_path"`
}

type APIWrapper struct {
	Name        string `yaml:"name"`
	FromRuntime bool   `yaml:"from_runtime"`
}

// APIControlTokens says where to read the served model's chat-template control tokens (BENCHMARK_SPEC §8.3):
// GET Get, then scan every string at TemplatePaths for control-token patterns and take every string at TokenPaths
// (bos/eos) verbatim.
type APIControlTokens struct {
	Get           string   `yaml:"get"`
	TemplatePaths []string `yaml:"template_paths"`
	TokenPaths    []string `yaml:"token_paths"`
}

type APICaps struct {
	Tools      bool `yaml:"tools"` // chat messages may carry tool calls and tool results (BENCHMARK_SPEC §8.4)
	Logprobs   bool `yaml:"logprobs"`
	Echo       bool `yaml:"echo"`
	JSONSchema bool `yaml:"json_schema"`
	MaxSlots   int  `yaml:"max_slots"` // static; 0 = use probed slots
}
