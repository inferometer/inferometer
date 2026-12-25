// Package benchinfo discovers and parses the engine metadata endpoint proposed in
// docs/BENCHINFO.md (GET /.well-known/benchinfo then GET /benchinfo).
//
// It is additive: a missing, unsupported or malformed endpoint yields no document and the
// caller keeps its existing probes. The endpoint is metadata only; hardware identity and
// wall-clock timings always come from the client. Nothing in this package logs URLs, paths,
// launch commands or document bodies.
package benchinfo

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/schema/redact"
)

const (
	// SchemaName is the document schema served at /benchinfo.
	SchemaName = "inferometer.benchinfo"
	// DiscoverySchema is the tiny pointer served at /.well-known/benchinfo.
	DiscoverySchema = "inferometer.benchinfo.discovery"
	// SupportedMajor is the only document major the client understands.
	SupportedMajor = 1

	// MaxDocBytes caps a benchinfo response before it is parsed.
	MaxDocBytes = 256 << 10
	// requestTimeout is the per-request budget. Discovery (well-known) plus the direct
	// endpoint therefore cost at most ~2 s, and a slow engine never delays a run for long.
	requestTimeout = time.Second
)

// Doc is the versioned benchinfo document. All objects are optional: absent means unknown,
// never a guessed default. Unknown enum values are kept as opaque strings.
type Doc struct {
	Schema       string       `json:"schema"`
	Version      string       `json:"version"`
	GeneratedAt  string       `json:"generated_at,omitempty"`
	Engine       Engine       `json:"engine"`
	Model        Model        `json:"model"`
	Runtime      Runtime      `json:"runtime"`
	Capabilities Capabilities `json:"capabilities"`
	Cache        Cache        `json:"cache"`
	API          APIPaths     `json:"api"`
	Limits       Limits       `json:"limits"`
	Provenance   Provenance   `json:"provenance"`
}

// Engine describes the serving build.
type Engine struct {
	Name              string               `json:"name"`
	Version           string               `json:"version"`
	Commit            string               `json:"commit"`
	Tag               string               `json:"tag"`
	SourceURL         string               `json:"source_url"`
	Build             string               `json:"build"`
	Backend           string               `json:"backend"`
	BackendVersion    string               `json:"backend_version"`
	WrapperChain      []schema.WrapperLink `json:"wrapper_chain"`
	SpecDecoding      *bool                `json:"spec_decoding"`
	SpecMethod        string               `json:"spec_method"`
	SpecDraftTokens   *int                 `json:"spec_draft_tokens"`
	LaunchCmdRedacted string               `json:"launch_cmd_redacted"`
}

// Model describes the served model.
type Model struct {
	ServedIDs     []string `json:"served_ids"`
	BaseModel     string   `json:"base_model"`
	Name          string   `json:"name"`
	Format        string   `json:"format"`
	Quant         string   `json:"quant"`
	QuantClass    string   `json:"quant_class"`
	Quantizer     string   `json:"quantizer"`
	DType         string   `json:"dtype"`
	Architecture  string   `json:"architecture"`
	ParamsTotal   int64    `json:"params_total"`
	ParamsActive  int64    `json:"params_active"`
	ExpertsTotal  *int     `json:"experts_total"`
	ExpertsActive *int     `json:"experts_active"`
	ContextLength int      `json:"context_length"`
	VocabSize     int      `json:"vocab_size"`
	Tokenizer     string   `json:"tokenizer"`
	// WeightBytes is the main model's weights only. FileBytes is everything on disk, all files together.
	WeightBytes int64  `json:"weight_bytes"`
	FileBytes   int64  `json:"file_bytes"`
	FileName    string `json:"file_name"`
	FileSHA256  string `json:"file_sha256"`
	HFRepo      string `json:"hf_repo"`
	HFRevision  string `json:"hf_revision"`
	Source      Source `json:"source"`
	Parts       Parts  `json:"parts"`
}

// Source is the original file that a converted pack was made from.
type Source struct {
	HFRepo      string `json:"hf_repo"`
	HFRevision  string `json:"hf_revision"`
	FileName    string `json:"file_name"`
	WeightBytes int64  `json:"weight_bytes"`
}

// Parts splits the files into components. Engram is the n-gram (per-layer embedding) table.
type Parts struct {
	Experts *Part `json:"experts"`
	Trunk   *Part `json:"trunk"`
	Engram  *Part `json:"engram"`
	Draft   *Part `json:"draft"`
	Vision  *Part `json:"vision"`
}

// Part is one component: its size, and where it is while the model is loaded. A nil place is unknown; 0 means none.
type Part struct {
	Bytes     int64  `json:"bytes"`
	Quant     string `json:"quant"`
	VRAMBytes *int64 `json:"vram_bytes"`
	RAMBytes  *int64 `json:"ram_bytes"`
	DiskBytes *int64 `json:"disk_bytes"`
}

// Runtime describes how the engine was launched.
type Runtime struct {
	ContextSize    int      `json:"context_size"`
	Slots          int      `json:"slots"`
	Parallel       int      `json:"parallel"`
	BatchSize      int      `json:"batch_size"`
	UBatchSize     int      `json:"ubatch_size"`
	GPULayers      int      `json:"gpu_layers"`
	Offload        string   `json:"offload"`
	KVCacheType    string   `json:"kv_cache_type"`
	KVCacheDType   string   `json:"kv_cache_dtype"`
	FlashAttention *bool    `json:"flash_attention"`
	ExpertCacheMB  int64    `json:"expert_cache_mb"`
	ResidentMB     int64    `json:"resident_mb"`
	Devices        []Device `json:"devices"`
	DriverVersion  string   `json:"driver_version"`
	RuntimeVersion string   `json:"runtime_version"`
	// Settings are the values in effect after defaults and automatic tuning, by the engine's own flag names.
	Settings map[string]any `json:"settings"`
}

// Device is informational only. Hardware identity for ranking stays with `inferometer detect`.
type Device struct {
	Vendor string `json:"vendor"`
	Name   string `json:"name"`
	VRAMMB int64  `json:"vram_mb"`
	// Used says whether the engine runs any of the model on this device.
	Used *bool `json:"used"`
}

// logprobs describes token alternatives the engine returns.
type logprobs struct {
	Prompt     bool `json:"prompt"`
	Completion bool `json:"completion"`
	TopK       int  `json:"top_k"`
	// Semantics is raw (the model's own distribution) or post_sampling (after temperature and filters).
	Semantics string `json:"semantics"`
}

// Capabilities describes the served API surface.
type Capabilities struct {
	OpenAI         bool     `json:"openai"`
	Chat           bool     `json:"chat"`
	Completions    bool     `json:"completions"`
	Streaming      bool     `json:"streaming"`
	Tokenize       bool     `json:"tokenize"`
	Logprobs       logprobs `json:"logprobs"`
	NativeTimings  bool     `json:"native_timings"`
	JSONSchema     bool     `json:"json_schema"`
	Tools          bool     `json:"tools"`
	Embeddings     bool     `json:"embeddings"`
	Reasoning      bool     `json:"reasoning"`
	MaxConcurrency int      `json:"max_concurrency"`
}

// Cache describes prompt/conversation cache behaviour.
type Cache struct {
	PromptCache       *bool    `json:"prompt_cache"`
	ConversationCache *bool    `json:"conversation_cache"`
	PrefixCache       string   `json:"prefix_cache"`
	CacheControl      string   `json:"cache_control"`
	CacheBuster       string   `json:"cache_buster"`
	DisableFlags      []string `json:"disable_flags"`
	Notes             string   `json:"notes"`
}

// APIPaths lists where the engine exposes each API. Empty means not exposed.
type APIPaths struct {
	Health      string `json:"health"`
	Models      string `json:"models"`
	Chat        string `json:"chat"`
	Completions string `json:"completions"`
	Tokenize    string `json:"tokenize"`
	Props       string `json:"props"`
	Metrics     string `json:"metrics"`
	Benchinfo   string `json:"benchinfo"`
}

// Limits are the engine's request limits.
type Limits struct {
	MaxContext      int   `json:"max_context"`
	MaxInputTokens  int   `json:"max_input_tokens"`
	MaxOutputTokens int   `json:"max_output_tokens"`
	MaxBatchTokens  int   `json:"max_batch_tokens"`
	MaxConcurrency  int   `json:"max_concurrency"`
	MaxRequestBytes int64 `json:"max_request_bytes"`
}

// Provenance describes the build artifact. No paths are accepted or recorded.
type Provenance struct {
	Builder       string   `json:"builder"`
	BinarySHA256  string   `json:"binary_sha256"`
	Compiler      string   `json:"compiler"`
	CUDAVersion   string   `json:"cuda_version"`
	ROCMVersion   string   `json:"rocm_version"`
	VulkanVersion string   `json:"vulkan_version"`
	BuildFlags    []string `json:"build_flags"`
}

// Fetch discovers and validates the endpoint. It returns (nil, nil) when no usable endpoint
// exists: a 404, an unsupported version, a non-JSON response, invalid JSON or a missing
// schema all fall back silently to the caller's probes. A non-empty warning slice explains a
// document that was found but rejected; warnings never contain response bodies, URLs or paths.
func Fetch(ctx context.Context, hc *http.Client, baseURL string) (*Doc, []string) {
	baseURL = strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if baseURL == "" {
		return nil, nil
	}
	if hc == nil {
		hc = &http.Client{}
	}

	// 1. Well-known pointer. Engines may serve the full document there as well.
	if body, ok := getJSON(ctx, hc, baseURL+"/.well-known/benchinfo"); ok {
		var probe struct {
			Schema  string `json:"schema"`
			Version string `json:"version"`
			URL     string `json:"url"`
		}
		if json.Unmarshal(body, &probe) == nil {
			switch probe.Schema {
			case DiscoverySchema:
				if target, ok := sameOriginURL(baseURL, probe.URL); ok {
					if doc, warn := fetchDoc(ctx, hc, target); doc != nil {
						return doc, warn
					}
				}
			case SchemaName:
				if doc, warn := parseDoc(body); doc != nil {
					return doc, warn
				}
			}
		}
	}

	// 2. Direct endpoint (always tried when the pointer is absent, invalid or unusable).
	return fetchDoc(ctx, hc, baseURL+"/benchinfo")
}

// fetchDoc GETs one candidate document.
func fetchDoc(ctx context.Context, hc *http.Client, target string) (*Doc, []string) {
	body, ok := getJSON(ctx, hc, target)
	if !ok {
		return nil, nil
	}
	return parseDoc(body)
}

// getJSON returns the body of a 200 application/json response, up to MaxDocBytes. It never
// returns an error string that could echo a URL or body.
func getJSON(ctx context.Context, hc *http.Client, target string) ([]byte, bool) {
	if ctx == nil {
		ctx = context.Background()
	}
	reqCtx, cancel := context.WithTimeout(ctx, requestTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, target, nil)
	if err != nil {
		return nil, false
	}
	req.Header.Set("Accept", "application/json")
	resp, err := hc.Do(req)
	if err != nil {
		return nil, false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		// 404 (absent) and 406 (unsupported version negotiation) are normal fallbacks.
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4<<10))
		return nil, false
	}
	if ct := strings.ToLower(strings.TrimSpace(resp.Header.Get("Content-Type"))); ct != "" {
		media, _, _ := strings.Cut(ct, ";")
		media = strings.TrimSpace(media)
		if media != "application/json" && !strings.HasSuffix(media, "+json") {
			return nil, false // HTML and other non-JSON payloads are not parsed
		}
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, MaxDocBytes+1))
	if err != nil || len(body) > MaxDocBytes {
		return nil, false
	}
	return body, true
}

// sameOriginURL resolves a discovery pointer but refuses another host: the client's engine
// HTTP client may carry an API key, and following an arbitrary URL would forward it. Relative
// pointers and absolute same-origin pointers are both accepted.
func sameOriginURL(base, ref string) (string, bool) {
	ref = strings.TrimSpace(ref)
	if ref == "" {
		return "", false
	}
	b, err := url.Parse(base)
	if err != nil || b.Scheme == "" || b.Host == "" {
		return "", false
	}
	r, err := url.Parse(ref)
	if err != nil {
		return "", false
	}
	u := b.ResolveReference(r)
	if u.Scheme != "http" && u.Scheme != "https" {
		return "", false
	}
	if !strings.EqualFold(u.Host, b.Host) {
		return "", false
	}
	u.Fragment = ""
	return u.String(), true
}

// parseDoc validates schema and major version, then decodes the document.
func parseDoc(body []byte) (*Doc, []string) {
	var d Doc
	if err := json.Unmarshal(body, &d); err != nil {
		return nil, []string{"benchinfo: endpoint returned invalid JSON; using probes"}
	}
	if d.Schema != SchemaName {
		return nil, []string{"benchinfo: endpoint returned an unsupported schema; using probes"}
	}
	major, ok := majorVersion(d.Version)
	if !ok {
		return nil, []string{"benchinfo: endpoint returned no usable version; using probes"}
	}
	if major != SupportedMajor {
		return nil, []string{fmt.Sprintf("benchinfo: unsupported major version %d (client supports %d.x); using probes",
			major, SupportedMajor)}
	}
	return &d, d.dropImpossible()
}

// The largest values a run document accepts (schema.Validate).
const (
	maxContext    = 8_000_000
	maxSlots      = 100_000
	maxModelBytes = int64(1) << 50
)

// dropImpossible makes numbers that no real engine has unknown, so that one wrong field does not make the finished run
// impossible to upload. It returns one warning that names the fields.
func (d *Doc) dropImpossible() []string {
	var bad []string
	small := func(name string, limit int, v *int) {
		if *v < 0 || *v > limit {
			*v = 0
			bad = append(bad, name)
		}
	}
	large := func(name string, v *int64) {
		if *v < 0 || *v > maxModelBytes {
			*v = 0
			bad = append(bad, name)
		}
	}
	small("runtime.context_size", maxContext, &d.Runtime.ContextSize)
	small("limits.max_context", maxContext, &d.Limits.MaxContext)
	small("model.context_length", maxContext, &d.Model.ContextLength)
	small("runtime.slots", maxSlots, &d.Runtime.Slots)
	small("runtime.parallel", maxSlots, &d.Runtime.Parallel)
	small("limits.max_concurrency", maxSlots, &d.Limits.MaxConcurrency)
	large("model.weight_bytes", &d.Model.WeightBytes)
	large("model.file_bytes", &d.Model.FileBytes)
	large("model.source.weight_bytes", &d.Model.Source.WeightBytes)
	large("model.params_total", &d.Model.ParamsTotal)
	large("model.params_active", &d.Model.ParamsActive)
	for _, p := range []struct {
		name string
		part *Part
	}{{"experts", d.Model.Parts.Experts}, {"trunk", d.Model.Parts.Trunk}, {"engram", d.Model.Parts.Engram},
		{"draft", d.Model.Parts.Draft}, {"vision", d.Model.Parts.Vision}} {
		if p.part != nil {
			large("model.parts."+p.name+".bytes", &p.part.Bytes)
		}
	}
	for name, v := range map[string]**int{"model.experts_total": &d.Model.ExpertsTotal, "model.experts_active": &d.Model.ExpertsActive} {
		if *v != nil && **v < 0 {
			*v = nil
			bad = append(bad, name)
		}
	}
	if len(bad) == 0 {
		return nil
	}
	sort.Strings(bad)
	return []string{"benchinfo: ignored impossible values in " + strings.Join(bad, ", ")}
}

// majorVersion parses the leading component of "1", "1.0" or "1.0.0".
func majorVersion(v string) (int, bool) {
	v = strings.TrimSpace(v)
	if v == "" {
		return 0, false
	}
	head, _, _ := strings.Cut(v, ".")
	n, err := strconv.Atoi(head)
	if err != nil || n <= 0 {
		return 0, false
	}
	return n, true
}

// ---------- Adapter overlay ----------

// Wrap returns an adapter whose Probe and Capabilities are overlaid with the benchinfo
// document. Detection, completion, tokenization and launch-flag parsing still go to the
// wrapped adapter. Optional interfaces are forwarded so local precision detection and load
// counters keep working.
func Wrap(a adapters.Adapter, d *Doc) adapters.Adapter {
	if a == nil || d == nil {
		return a
	}
	return &wrapped{Adapter: a, doc: d}
}

type wrapped struct {
	adapters.Adapter
	doc *Doc
}

func (w *wrapped) Probe(ctx context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	e, m, err := w.Adapter.Probe(ctx)
	// Apply even when the probe failed: the endpoint just answered, so its metadata is still
	// more informative than the empty zero values, and the caller decides whether to continue.
	ApplyEngine(w.doc, &e)
	ApplyModel(w.doc, &m)
	return e, m, err
}

func (w *wrapped) Capabilities() adapters.Caps {
	c := w.Adapter.Capabilities()
	ApplyCapabilities(w.doc, &c)
	return c
}

// LocalModelPath forwards the optional path hint.
func (w *wrapped) LocalModelPath() string {
	if p, ok := w.Adapter.(adapters.LocalModelPathProvider); ok {
		return p.LocalModelPath()
	}
	return ""
}

// HasLoad forwards load-counter availability. The wrapper implements LoadReader so the inner
// adapter's optional interface stays reachable; HasLoad hides it when the inner one has none.
func (w *wrapped) HasLoad() bool {
	if av, ok := w.Adapter.(adapters.LoadAvailability); ok {
		return av.HasLoad()
	}
	_, ok := w.Adapter.(adapters.LoadReader)
	return ok
}

// ReportsDrafting forwards the engine's own answer; the document fills in when the engine gives none.
func (w *wrapped) ReportsDrafting(ctx context.Context) *bool {
	if r, ok := w.Adapter.(adapters.DraftingReporter); ok {
		if v := r.ReportsDrafting(ctx); v != nil && (*v || w.doc.Engine.SpecDecoding == nil) {
			return v
		}
	}
	return w.doc.Engine.SpecDecoding
}

// Load forwards the optional load reader.
func (w *wrapped) Load(ctx context.Context) (adapters.Load, error) {
	if lr, ok := w.Adapter.(adapters.LoadReader); ok {
		return lr.Load(ctx)
	}
	return adapters.Load{}, errors.New("adapter has no load counters")
}

// ---------- Mapping into the run model ----------

// ApplyEngine maps engine and runtime metadata into the existing EngineInfo fields. It never
// touches hardware: runtime.devices is stored only as opaque evidence (ApplyModel).
func ApplyEngine(d *Doc, e *schema.EngineInfo) {
	if d == nil || e == nil {
		return
	}
	if d.Engine.Name != "" {
		e.Name = d.Engine.Name
	}
	if d.Engine.Version != "" {
		e.Version = d.Engine.Version
	}
	if d.Engine.Commit != "" {
		e.Commit = d.Engine.Commit
	}
	if d.Engine.SourceURL != "" && validSourceURL(d.Engine.SourceURL) {
		e.SourceURL = d.Engine.SourceURL
	}
	if d.Engine.Tag != "" && validRef(d.Engine.Tag) {
		e.SourceTag = d.Engine.Tag
	}
	if d.Engine.Commit != "" && validRef(d.Engine.Commit) {
		e.SourceRef = d.Engine.Commit
	}
	if d.Engine.Backend != "" {
		e.Backend = d.Engine.Backend
		if e.BackendSource == "" {
			e.BackendSource = schema.BackendSourceProbe
		}
	}
	if len(d.Engine.WrapperChain) > 0 {
		chain := make([]schema.WrapperLink, 0, len(d.Engine.WrapperChain))
		for _, l := range d.Engine.WrapperChain {
			if l.Name != "" {
				chain = append(chain, l)
			}
		}
		if len(chain) > 0 {
			e.WrapperChain = chain
		}
	}
	// A document that says no does not overrule draft counters that the engine's own API already showed.
	if d.Engine.SpecDecoding != nil && (*d.Engine.SpecDecoding || !e.SpecDecoding) {
		e.SpecDecoding = *d.Engine.SpecDecoding
		e.Drafting = &schema.Drafting{Reported: d.Engine.SpecDecoding}
	}
	if s := d.Capabilities.Logprobs.Semantics; s == "raw" || s == "post_sampling" {
		e.LogprobSemantics = s
	}
	moe := d.Model.ExpertsTotal != nil && *d.Model.ExpertsTotal > 0
	if f, ok := gpuFraction(d.Model.Parts); ok && e.GPULayersFrac == nil && (d.Model.Parts.Experts != nil || !moe) {
		e.GPULayersFrac = &f
	}
	if n := d.Runtime.ContextSize; n > 0 {
		// n_ctx is what one request can use. Keep the probe's per-slot value when benchinfo states the total.
		if sl := max(d.Runtime.Slots, d.Runtime.Parallel); e.NCtx <= 0 || sl <= 1 || n != e.NCtx*sl {
			e.NCtx = n
		}
	} else if d.Limits.MaxContext > 0 && e.NCtx == 0 {
		e.NCtx = d.Limits.MaxContext
	}
	slots := d.Runtime.Slots
	if slots == 0 {
		slots = d.Runtime.Parallel
	}
	if slots == 0 {
		slots = d.Limits.MaxConcurrency
	}
	if slots > 0 {
		e.Slots = slots
	}
}

// ApplyModel maps model metadata into ModelEvidence and stores fields with no existing home
// in evidence.raw.benchinfo (a schema-permitted object). It never invents a GGUF block unless
// the schema's required values are present.
func ApplyModel(d *Doc, m *schema.ModelInfo) {
	if d == nil || m == nil {
		return
	}
	if len(d.Model.ServedIDs) > 0 {
		m.Evidence.ServedIDs = append([]string(nil), d.Model.ServedIDs...)
	}
	if d.Model.FileSHA256 != "" {
		m.Evidence.FileSHA256 = d.Model.FileSHA256
	}
	if d.Model.HFRepo != "" {
		m.Evidence.HFRepo = d.Model.HFRepo
	}
	if n := baseName(d.Model.FileName); n != "" {
		m.Evidence.FileName = n
	}
	if g := m.Evidence.GGUF; g != nil {
		applyGGUF(d, g)
	} else if hasRequiredGGUF(d) {
		g := &schema.GGUFInfo{}
		applyGGUF(d, g)
		m.Evidence.GGUF = g
	}
	if m.Evidence.Raw == nil {
		m.Evidence.Raw = map[string]any{}
	}
	if b := rawBlock(d); len(b) > 0 {
		m.Evidence.Raw["benchinfo"] = b
	}
}

// RecordSize records the size the engine reports for its own model. A size the client read from the files stays.
// Version 1.0 did not say whether weight_bytes includes the engram table and other parts, so it only counts from 1.1.
func RecordSize(d *Doc, e *schema.ModelEvidence) bool {
	if d == nil || !versionAtLeast(d.Version, 1, 1) {
		return false
	}
	m := d.Model
	if m.FileBytes > 0 && m.WeightBytes > m.FileBytes {
		return false // the parts cannot be larger than the whole
	}
	engram := int64(0)
	if m.Parts.Engram != nil {
		engram = m.Parts.Engram.Bytes
	}
	return e.SetSize(m.WeightBytes, engram, m.FileName, "", schema.SizeSourceEngine)
}

// versionAtLeast compares the first two components; a missing minor is 0.
func versionAtLeast(v string, major, minor int) bool {
	got, ok := majorVersion(v)
	if !ok || got != major {
		return ok && got > major
	}
	p := strings.SplitN(strings.TrimSpace(v), ".", 3)
	if len(p) < 2 {
		return minor == 0
	}
	n, err := strconv.Atoi(p[1])
	return err == nil && n >= minor
}

func hasRequiredGGUF(d *Doc) bool {
	return d.Model.Architecture != "" && d.Model.WeightBytes > 0 &&
		d.Model.ParamsTotal > 0 && d.Model.ParamsActive > 0
}

func applyGGUF(d *Doc, g *schema.GGUFInfo) {
	if d.Model.Architecture != "" {
		g.Architecture = d.Model.Architecture
	}
	if d.Model.Name != "" {
		g.Name = d.Model.Name
	}
	// A size read from the file itself is exact; the engine's only fills a gap.
	if d.Model.WeightBytes > 0 && g.WeightBytes == 0 {
		g.WeightBytes = d.Model.WeightBytes
	}
	if d.Model.ParamsTotal > 0 {
		g.ParamsTotal = d.Model.ParamsTotal
	}
	if d.Model.ParamsActive > 0 && (d.Model.ParamsTotal <= 0 || d.Model.ParamsActive <= d.Model.ParamsTotal) {
		g.ParamsActive = d.Model.ParamsActive
	}
	if d.Model.ExpertsTotal != nil {
		v := *d.Model.ExpertsTotal
		g.ExpertsTotal = &v
	}
	if d.Model.ExpertsActive != nil {
		v := *d.Model.ExpertsActive
		g.ExpertsActive = &v
	}
	if d.Model.ContextLength > 0 {
		g.ContextLength = d.Model.ContextLength
	}
}

// ApplyIdentity fills the user-confirmed identity only where the user gave no explicit value
// (--base-model, --quant, --format, --quantizer). dtype is used as the quant label only when
// the engine reported neither a quant label nor a coarse class, which is the safetensors case
// BENCHINFO.md calls out.
func ApplyIdentity(d *Doc, id *schema.ModelIdentity) {
	if d == nil || id == nil {
		return
	}
	if id.BaseModel == "" {
		if d.Model.BaseModel != "" {
			id.BaseModel = d.Model.BaseModel
		} else if len(d.Model.ServedIDs) > 0 {
			id.BaseModel = d.Model.ServedIDs[0]
		}
	}
	if id.Quant == "" {
		switch {
		case d.Model.Quant != "":
			id.Quant = d.Model.Quant
		case d.Model.DType != "":
			id.Quant = d.Model.DType
		}
	}
	if id.Format == "" {
		id.Format = d.Model.Format
	}
	if id.Quantizer == "" {
		id.Quantizer = d.Model.Quantizer
	}
}

// MergeRuntime adds runtime settings to the existing canonical flag maps after the probe has
// produced the final EngineInfo. Launch-command flags win on conflict (they describe the exact
// process); benchinfo fills what the command did not state. Fields with no canonical flag go to
// flags_extra.
func MergeRuntime(d *Doc, e *schema.EngineInfo) {
	if d == nil || e == nil {
		return
	}
	flags := map[string]any{}
	if e.Flags != nil {
		for k, v := range e.Flags {
			flags[k] = v
		}
	}
	setIfAbsent(flags, "ctx_size", d.Runtime.ContextSize)
	setIfAbsent(flags, "parallel", d.Runtime.Parallel)
	setIfAbsent(flags, "batch", d.Runtime.BatchSize)
	setIfAbsent(flags, "ubatch", d.Runtime.UBatchSize)
	setIfAbsent(flags, "gpu_layers", d.Runtime.GPULayers)
	if d.Runtime.FlashAttention != nil {
		if _, ok := flags["flash_attn"]; !ok {
			flags["flash_attn"] = *d.Runtime.FlashAttention
		}
	}
	if d.Runtime.KVCacheType != "" {
		if _, ok := flags["kv_cache_type_k"]; !ok {
			flags["kv_cache_type_k"] = d.Runtime.KVCacheType
		}
		if _, ok := flags["kv_cache_type_v"]; !ok {
			flags["kv_cache_type_v"] = d.Runtime.KVCacheType
		}
	}
	if len(flags) > 0 {
		e.Flags = flags
	}
	extra := map[string]any{}
	if e.FlagsExtra != nil {
		for k, v := range e.FlagsExtra {
			extra[k] = v
		}
	}
	if d.Runtime.Offload != "" {
		extra["offload"] = d.Runtime.Offload
	}
	if d.Runtime.KVCacheDType != "" {
		extra["kv_cache_dtype"] = d.Runtime.KVCacheDType
	}
	if d.Runtime.ExpertCacheMB > 0 {
		extra["expert_cache_mb"] = d.Runtime.ExpertCacheMB
	}
	if d.Runtime.ResidentMB > 0 {
		extra["resident_mb"] = d.Runtime.ResidentMB
	}
	if len(extra) > 0 {
		e.FlagsExtra = extra
	}
}

// ApplyCapabilities overlays the capabilities and cache behaviour the client can act on.
// It only enables capabilities, never disables what the adapter already proved working, and
// uses cache.disable_flags for the existing launch-command validation.
func ApplyCapabilities(d *Doc, c *adapters.Caps) {
	if d == nil || c == nil {
		return
	}
	if d.Capabilities.Tokenize {
		c.Tokenize = true
	}
	if d.Capabilities.NativeTimings {
		c.NativeTimings = true
	}
	if d.Capabilities.JSONSchema {
		c.JSONSchema = true
	}
	if d.Capabilities.Tools {
		c.Tools = true
	}
	if d.Capabilities.MaxConcurrency > 0 {
		c.MaxSlots = d.Capabilities.MaxConcurrency
	} else if d.Limits.MaxConcurrency > 0 {
		c.MaxSlots = d.Limits.MaxConcurrency
	}
	if d.Runtime.Slots > 0 {
		c.MaxSlots = d.Runtime.Slots
	}
	if len(d.Cache.DisableFlags) > 0 {
		c.CacheDisableArgs = append([]string(nil), d.Cache.DisableFlags...)
		// A launch-time control is exactly what the runner's existing cache-policy check
		// validates against engine.launch_cmd_raw.
		if strings.EqualFold(d.Cache.CacheControl, "launch") {
			c.CacheControl = "launch"
		}
	}
	if strings.EqualFold(d.Cache.CacheControl, "none") {
		c.CacheControl = "none"
	}
	if b := d.Cache.CacheBuster; b != "" && !strings.EqualFold(b, "none") {
		c.CacheBuster = b
	}
}

// ---------- Evidence without a schema home ----------

// rawBlock is the small, opaque map stored at model.evidence.raw.benchinfo. It deliberately
// omits launch_cmd_redacted (the client never records another command line), paths, URLs and
// devices as hardware identity. It is not a second run schema: fields with a real home were
// already mapped above.
func rawBlock(d *Doc) map[string]any {
	m := map[string]any{"version": d.Version}
	if d.GeneratedAt != "" {
		m["generated_at"] = clip(d.GeneratedAt, 64)
	}
	eng := map[string]any{}
	if d.Engine.BackendVersion != "" {
		eng["backend_version"] = clip(d.Engine.BackendVersion, 64)
	}
	if d.Engine.SpecMethod != "" {
		eng["spec_method"] = clip(d.Engine.SpecMethod, 64)
	}
	if d.Engine.SpecDraftTokens != nil {
		eng["spec_draft_tokens"] = *d.Engine.SpecDraftTokens
	}
	if len(eng) > 0 {
		m["engine"] = eng
	}
	mod := map[string]any{}
	if d.Model.Name != "" {
		mod["name"] = clip(d.Model.Name, 128)
	}
	if d.Model.QuantClass != "" {
		mod["quant_class"] = clip(d.Model.QuantClass, 32)
	}
	if d.Model.DType != "" {
		mod["dtype"] = clip(d.Model.DType, 32)
	}
	if d.Model.VocabSize > 0 {
		mod["vocab_size"] = d.Model.VocabSize
	}
	if d.Model.Tokenizer != "" {
		mod["tokenizer"] = clip(d.Model.Tokenizer, 64)
	}
	if d.Model.HFRevision != "" {
		mod["hf_revision"] = clip(d.Model.HFRevision, 100)
	}
	if d.Model.WeightBytes > 0 {
		mod["weight_bytes"] = d.Model.WeightBytes
	}
	if d.Model.FileBytes > 0 {
		mod["file_bytes"] = d.Model.FileBytes
	}
	if src := sourceBlock(d.Model.Source); len(src) > 0 {
		mod["source"] = src
	}
	if len(mod) > 0 {
		m["model"] = mod
	}
	if rt := runtimeBlock(d.Runtime); len(rt) > 0 {
		m["runtime"] = rt
	}
	if caps := capabilitiesBlock(d.Capabilities); len(caps) > 0 {
		m["capabilities"] = caps
	}
	if cache := cacheBlock(d.Cache); len(cache) > 0 {
		m["cache"] = cache
	}
	if limits := limitsBlock(d.Limits); len(limits) > 0 {
		m["limits"] = limits
	}
	if prov := provenanceBlock(d.Provenance); len(prov) > 0 {
		m["provenance"] = prov
	}
	return m
}

func runtimeBlock(r Runtime) map[string]any {
	m := map[string]any{}
	if r.ContextSize > 0 {
		m["context_size"] = r.ContextSize
	}
	if r.Slots > 0 {
		m["slots"] = r.Slots
	}
	if r.Parallel > 0 {
		m["parallel"] = r.Parallel
	}
	if r.BatchSize > 0 {
		m["batch_size"] = r.BatchSize
	}
	if r.UBatchSize > 0 {
		m["ubatch_size"] = r.UBatchSize
	}
	if r.GPULayers > 0 {
		m["gpu_layers"] = r.GPULayers
	}
	if r.Offload != "" {
		m["offload"] = clip(r.Offload, 16)
	}
	if r.KVCacheType != "" {
		m["kv_cache_type"] = clip(r.KVCacheType, 32)
	}
	if r.KVCacheDType != "" {
		m["kv_cache_dtype"] = clip(r.KVCacheDType, 32)
	}
	if r.FlashAttention != nil {
		m["flash_attention"] = *r.FlashAttention
	}
	if r.ExpertCacheMB > 0 {
		m["expert_cache_mb"] = r.ExpertCacheMB
	}
	if r.ResidentMB > 0 {
		m["resident_mb"] = r.ResidentMB
	}
	if len(r.Devices) > 0 {
		m["devices"] = r.Devices // informational, never hardware identity
	}
	if r.DriverVersion != "" {
		m["driver_version"] = clip(r.DriverVersion, 64)
	}
	if r.RuntimeVersion != "" {
		m["runtime_version"] = clip(r.RuntimeVersion, 64)
	}
	if s := settingsBlock(r.Settings); len(s) > 0 {
		m["settings"] = s
	}
	return m
}

func capabilitiesBlock(c Capabilities) map[string]any {
	m := map[string]any{}
	if c.OpenAI {
		m["openai"] = true
	}
	if c.Chat {
		m["chat"] = true
	}
	if c.Completions {
		m["completions"] = true
	}
	if c.Streaming {
		m["streaming"] = true
	}
	if c.Tokenize {
		m["tokenize"] = true
	}
	if c.Logprobs.Prompt || c.Logprobs.Completion || c.Logprobs.TopK > 0 {
		m["logprobs"] = map[string]any{"prompt": c.Logprobs.Prompt, "completion": c.Logprobs.Completion, "top_k": c.Logprobs.TopK}
	}
	if c.NativeTimings {
		m["native_timings"] = true
	}
	if c.JSONSchema {
		m["json_schema"] = true
	}
	if c.Tools {
		m["tools"] = true
	}
	if c.Embeddings {
		m["embeddings"] = true
	}
	if c.Reasoning {
		m["reasoning"] = true
	}
	if c.MaxConcurrency > 0 {
		m["max_concurrency"] = c.MaxConcurrency
	}
	return m
}

func cacheBlock(c Cache) map[string]any {
	m := map[string]any{}
	if c.PromptCache != nil {
		m["prompt_cache"] = *c.PromptCache
	}
	if c.ConversationCache != nil {
		m["conversation_cache"] = *c.ConversationCache
	}
	if c.PrefixCache != "" {
		m["prefix_cache"] = clip(c.PrefixCache, 32)
	}
	if c.CacheControl != "" {
		m["cache_control"] = clip(c.CacheControl, 16)
	}
	if c.CacheBuster != "" {
		m["cache_buster"] = clip(c.CacheBuster, 16)
	}
	if len(c.DisableFlags) > 0 {
		m["disable_flags"] = append([]string(nil), c.DisableFlags...)
	}
	return m
}

func limitsBlock(l Limits) map[string]any {
	m := map[string]any{}
	if l.MaxContext > 0 {
		m["max_context"] = l.MaxContext
	}
	if l.MaxInputTokens > 0 {
		m["max_input_tokens"] = l.MaxInputTokens
	}
	if l.MaxOutputTokens > 0 {
		m["max_output_tokens"] = l.MaxOutputTokens
	}
	if l.MaxBatchTokens > 0 {
		m["max_batch_tokens"] = l.MaxBatchTokens
	}
	if l.MaxConcurrency > 0 {
		m["max_concurrency"] = l.MaxConcurrency
	}
	if l.MaxRequestBytes > 0 {
		m["max_request_bytes"] = l.MaxRequestBytes
	}
	return m
}

func provenanceBlock(p Provenance) map[string]any {
	m := map[string]any{}
	if p.Builder != "" {
		m["builder"] = clip(p.Builder, 32)
	}
	if p.BinarySHA256 != "" {
		m["binary_sha256"] = clip(p.BinarySHA256, 64)
	}
	if p.Compiler != "" {
		m["compiler"] = clip(p.Compiler, 64)
	}
	if p.CUDAVersion != "" {
		m["cuda_version"] = clip(p.CUDAVersion, 32)
	}
	if p.ROCMVersion != "" {
		m["rocm_version"] = clip(p.ROCMVersion, 32)
	}
	if p.VulkanVersion != "" {
		m["vulkan_version"] = clip(p.VulkanVersion, 32)
	}
	return m
}

func setIfAbsent(m map[string]any, key string, v int) {
	if v <= 0 {
		return
	}
	if _, ok := m[key]; !ok {
		m[key] = v
	}
}

func clip(s string, n int) string {
	if len(s) <= n {
		return s
	}
	// Trim at a rune boundary so JSON stays valid UTF-8.
	for n > 0 && (s[n]&0xC0) == 0x80 {
		n--
	}
	return s[:n]
}

// validSourceURL mirrors the run schema's engine.source_url rule closely enough to keep an
// invalid self-reported URL from making the whole document fail upload validation. The
// interactive prompt still lets the user replace it.
func validSourceURL(raw string) bool {
	if len(raw) > 300 {
		return false
	}
	u, err := url.Parse(raw)
	if err != nil || u.Scheme != "https" || u.Host == "" || u.User != nil {
		return false
	}
	h := strings.ToLower(u.Hostname())
	return h != "localhost" && strings.Contains(h, ".")
}

// validRef mirrors the schema's source_branch/tag/ref character rule.
func validRef(s string) bool {
	if s == "" || len(s) > 100 {
		return false
	}
	for _, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9',
			r == '.', r == '_', r == '/', r == '-':
		default:
			return false
		}
	}
	return true
}

// QuantDetail maps model.parts to the run's pack composition, or returns nil when the engine reported none.
func QuantDetail(d *Doc) *schema.QuantDetail {
	if d == nil {
		return nil
	}
	p := d.Model.Parts
	q := &schema.QuantDetail{Experts: p.Experts.run(), Trunk: p.Trunk.run(), PLE: p.Engram.run(), MTP: p.Draft.run(),
		Vision: p.Vision.run(), Source: "benchinfo"}
	if q.Experts == nil && q.Trunk == nil && q.PLE == nil && q.MTP == nil && q.Vision == nil {
		return nil
	}
	return q
}

func (p *Part) run() *schema.QuantPart {
	if p == nil || p.Bytes <= 0 {
		return nil
	}
	// A place can hold at most the whole part; anything else is a bug in the engine's report, so it stays unknown.
	place := func(v *int64) *int64 {
		if v == nil || *v < 0 || *v > p.Bytes {
			return nil
		}
		n := *v
		return &n
	}
	return &schema.QuantPart{Precision: clip(p.Quant, 32), Bytes: p.Bytes, VRAMBytes: place(p.VRAMBytes),
		HostBytes: place(p.RAMBytes), DiskBytes: place(p.DiskBytes)}
}

// gpuFraction is the share of the main weights (experts and trunk) held in GPU memory. The engram table is left out: it
// is made to stay in RAM or on disk. Unknown unless every main part states it.
func gpuFraction(p Parts) (float64, bool) {
	var total, vram int64
	for _, part := range []*Part{p.Experts, p.Trunk} {
		if part == nil {
			continue
		}
		x := part.run()
		if x == nil || x.VRAMBytes == nil { // a part without a size may be most of the model
			return 0, false
		}
		total += x.Bytes
		vram += *x.VRAMBytes
	}
	if total == 0 || p.Trunk.run() == nil { // experts alone say nothing about the rest of the model
		return 0, false
	}
	return float64(vram) / float64(total), true
}

// GPUsUsed maps the devices the engine marks as used to the client's own GPU list, by name. It returns nil when the
// engine did not say, when a name is unknown, or when only some of several identical cards are used.
func GPUsUsed(d *Doc, gpus []schema.GPU) []int {
	if d == nil {
		return nil
	}
	want := map[string]int{}
	for _, v := range d.Runtime.Devices {
		if v.Used == nil {
			return nil
		}
		if *v.Used {
			want[gpuName(v.Name)]++
		}
	}
	if len(want) == 0 {
		return nil
	}
	var out []int
	for name, n := range want {
		var idx []int
		for _, g := range gpus {
			if gpuName(g.Name) == name {
				idx = append(idx, g.Index)
			}
		}
		if name == "" || len(idx) != n {
			return nil
		}
		out = append(out, idx...)
	}
	sort.Ints(out)
	return out
}

func gpuName(s string) string {
	s = strings.NewReplacer("nvidia", "", "amd", "", "geforce", "", "radeon", "", "(tm)", "").Replace(strings.ToLower(s))
	return strings.Join(strings.Fields(s), " ")
}

// baseName keeps the last element of a name an engine may have sent as a path.
func baseName(s string) string {
	s = strings.TrimSpace(strings.ReplaceAll(s, "\\", "/"))
	return clip(s[strings.LastIndexByte(s, '/')+1:], 200)
}

func sourceBlock(s Source) map[string]any {
	m := map[string]any{}
	if s.HFRepo != "" {
		m["hf_repo"] = clip(s.HFRepo, 200)
	}
	if s.HFRevision != "" {
		m["hf_revision"] = clip(s.HFRevision, 100)
	}
	if n := baseName(s.FileName); n != "" {
		m["file_name"] = n
	}
	if s.WeightBytes > 0 {
		m["weight_bytes"] = s.WeightBytes
	}
	return m
}

const maxSettings = 64

var (
	settingNameRE  = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9_.-]{0,47}$`)
	settingValueRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_.,:+-]{0,47}$`)
	secretNameRE   = regexp.MustCompile(`(?i)key|token$|secret|password|auth|host|addr|url|path|file|dir$|user`)
)

// settingsBlock keeps switches, numbers and short option words. Names or values that could carry a path, an address or a
// credential are dropped, whatever the engine sent.
func settingsBlock(in map[string]any) map[string]any {
	names := make([]string, 0, len(in))
	for k := range in {
		names = append(names, k)
	}
	sort.Strings(names)
	out := map[string]any{}
	for _, k := range names {
		if len(out) >= maxSettings {
			break
		}
		name := strings.TrimLeft(k, "-")
		if !settingNameRE.MatchString(name) || secretNameRE.MatchString(name) {
			continue
		}
		switch v := in[k].(type) {
		case bool, float64:
			out[name] = v
		case string:
			if settingValueRE.MatchString(v) && redact.String(v) == v {
				out[name] = v
			}
		}
	}
	return out
}
