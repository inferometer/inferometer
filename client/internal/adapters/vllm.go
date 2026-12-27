package adapters

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/inferometer/inferometer/data"
	"github.com/inferometer/inferometer/schema"
)

type vllm struct {
	base
	slots int
	// modelRoot is the /v1/models root hint (never recorded). It may be an HF
	// repo id; LocalModelPath only returns path-like values.
	modelRoot string
}

func init() {
	Register("vllm", func(u, m string, hc *http.Client) Adapter { return &vllm{base: newBase(u, m, hc)} })
}

func (a *vllm) Name() string { return "vllm" }

// LocalModelPath returns the /v1/models root when it looks like a filesystem
// path. A container-internal path is ignored by the caller unless it exists on
// this host.
func (a *vllm) LocalModelPath() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	if looksLikeHFRepo(a.modelRoot) {
		return ""
	}
	return a.modelRoot
}

type versionResp struct {
	Version string `json:"version"`
}

func (a *vllm) Detect(ctx context.Context) (int, error) {
	var v versionResp
	if err := a.getJSON(ctx, "/version", &v); err != nil || v.Version == "" {
		return 0, err
	}
	// SGLang also serves /version; vLLM's /v1/models says owned_by "vllm".
	if ms, err := a.listModels(ctx); err == nil && len(ms) > 0 && str(ms[0], "owned_by") == "vllm" {
		return 95, nil
	}
	return 40, nil
}

func (a *vllm) Probe(ctx context.Context) (engineInfo, modelInfo, error) {
	ei := engineInfo{Name: "vllm", WrapperChain: []wrapperLink{}, DetectedBy: "GET /version", LogprobSemantics: "raw"}
	var mi modelInfo
	a.mu.Lock()
	a.modelRoot = "" // a failed probe must not leave a stale path hint
	a.mu.Unlock()
	var v versionResp
	if err := a.getJSON(ctx, "/version", &v); err != nil {
		return ei, mi, err
	}
	ei.Version = v.Version
	ms, err := a.listModels(ctx)
	if err != nil {
		return ei, mi, err
	}
	for _, m := range ms {
		if id := str(m, "id"); id != "" {
			mi.Evidence.ServedIDs = append(mi.Evidence.ServedIDs, id)
		}
	}
	if len(ms) > 0 {
		ei.NCtx = int(num(ms[0], "max_model_len"))
		// root is the model path or HF repo id; only keep it as hf_repo if it looks like "org/name" and not a path.
		r := str(ms[0], "root")
		a.mu.Lock()
		a.modelRoot = r
		a.mu.Unlock()
		if looksLikeHFRepo(r) {
			mi.Evidence.HFRepo = r
		}
	} else {
		a.mu.Lock()
		a.modelRoot = ""
		a.mu.Unlock()
	}
	if m, err := a.Metrics(ctx); err == nil {
		if lbl, ok := m.Labels["vllm:cache_config_info"]; ok { // labels incl. block_size, num_gpu_blocks, ... (verify)
			mi.Evidence.Raw = map[string]any{"cache_config": lbl}
		}
		// vLLM does not expose --max-num-seqs on /v1/models. Some builds publish it (or an equivalent
		// limit) as a label of a config_info metric; use it when present, otherwise leave slots unknown.
		ei.Slots = vllmSlots(m)
		if vllmDrafted(m) {
			yes := true
			ei.SpecDecoding, ei.Drafting = true, &schema.Drafting{Reported: &yes}
		}
	}
	a.slots = ei.Slots
	return ei, mi, nil
}

// vllmDrafted: vLLM counts its drafts. Zero proves nothing: V0 always had the counters, and a new server has not drafted yet.
func vllmDrafted(m PromMetrics) bool {
	return m.Values["vllm:spec_decode_num_drafts_total"] > 0 || m.Values["vllm:spec_decode_num_draft_tokens_total"] > 0
}

// ReportsDrafting reads the counters again.
func (a *vllm) ReportsDrafting(ctx context.Context) *bool {
	if m, err := a.Metrics(ctx); err != nil || !vllmDrafted(m) {
		return nil
	}
	yes := true
	return &yes
}

// vllmSlots reads a configured concurrency limit from /metrics labels. No label means unknown (0),
// never an invented default: an unknown limit falls back to the VRAM fit + staircase.
func vllmSlots(m PromMetrics) int {
	for name, labels := range m.Labels {
		if !strings.Contains(name, "config_info") && !strings.Contains(name, "cache_config") {
			continue
		}
		for _, k := range []string{"max_num_seqs", "max_concurrency", "max_concurrent_requests", "max_running_requests"} {
			if v, ok := labels[k]; ok {
				if n, err := strconv.Atoi(v); err == nil && n > 0 {
					return n
				}
			}
		}
	}
	return 0
}

func looksLikeHFRepo(s string) bool {
	if s == "" || strings.HasPrefix(s, "/") || strings.Contains(s, "\\") || strings.HasPrefix(s, ".") || strings.Contains(s, ":") {
		return false
	}
	parts := strings.Split(s, "/")
	return len(parts) == 2 && parts[0] != "" && parts[1] != ""
}

func (a *vllm) Tokenize(ctx context.Context, text string) (int, bool, error) {
	var out struct {
		Count  int   `json:"count"`
		Tokens []int `json:"tokens"`
	}
	body := map[string]any{"prompt": text, "add_special_tokens": false}
	if m := a.servedModel(ctx); m != "" {
		body["model"] = m
	}
	if err := a.postTokenize(ctx, "/tokenize", body, &out); err != nil {
		return 0, true, err
	}
	if out.Count == 0 {
		out.Count = len(out.Tokens)
	}
	return out.Count, true, nil
}

// vllmLoadSpec names the vLLM Prometheus metrics used for load and prefix-cache attribution.
var vllmLoadSpec = data.APILoad{
	Format:   "prometheus",
	Running:  []string{"vllm:num_requests_running"},
	Waiting:  []string{"vllm:num_requests_waiting"},
	Requests: []string{"vllm:request_success_total"},
	Tokens:   []string{"vllm:generation_tokens_total"},
}

// Load implements LoadReader from /metrics.
func (a *vllm) Load(ctx context.Context) (Load, error) {
	pm, err := a.Metrics(ctx)
	if err != nil {
		return Load{}, fmt.Errorf("%w: %v", ErrLoadUnavailable, err)
	}
	l, ok := loadFromProm(pm, vllmLoadSpec)
	if !ok {
		return Load{}, ErrLoadUnavailable
	}
	return l, nil
}

var _ LoadReader = (*vllm)(nil)

// prefixCacheHits returns vLLM's cumulative prefix-cache hit token counter (V1: vllm:prefix_cache_hits_total).
func (a *vllm) prefixCacheHits(ctx context.Context) (float64, bool) {
	pm, err := a.Metrics(ctx)
	if err != nil {
		return 0, false
	}
	// One name only: V1 exposes vllm:prefix_cache_hits_total; the older vllm:gpu_prefix_cache_hits_total may exist
	// next to it as a deprecated alias of the same count, and summing both would double it.
	for _, n := range []string{"vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"} {
		if v, ok := pm.Values[n]; ok {
			return v, true
		}
	}
	return 0, false
}

func (a *vllm) Complete(ctx context.Context, req GenRequest) (GenResult, error) {
	// Without per-request cached-token usage (vLLM only reports it with --enable-prompt-tokens-details), a solo
	// request is attributed the prefix-cache hit counter delta. Reads happen outside the timed window.
	var hitsBefore float64
	var haveBefore bool
	if req.SoloRequest {
		hitsBefore, haveBefore = a.prefixCacheHits(ctx)
	}
	res, err := a.completeOAI(ctx, req)
	if err == nil && res.CachedTokens == nil && haveBefore {
		if after, ok := a.prefixCacheHits(ctx); ok && after >= hitsBefore {
			c := int(after - hitsBefore + 0.5)
			res.CachedTokens = &c
		}
	}
	return res, err
}

func (a *vllm) completeOAI(ctx context.Context, req GenRequest) (GenResult, error) {
	return a.oaiComplete(ctx, req, oaiConfig{Mutate: func(b map[string]any, r GenRequest, chat bool) {
		if r.OpenReply {
			b["continue_final_message"], b["add_generation_prompt"] = true, false
		}
		if r.IgnoreEOS {
			b["ignore_eos"] = true
		}
		if r.KeepSpecialTokens {
			// Under ignore_eos the model may emit special tokens after EOS; skipped, they stream as empty chunks
			// that end t_last early (BENCHMARK_SPEC §5, suite 1.3).
			b["skip_special_tokens"] = false
		}
		if r.CacheSalt != "" {
			b["cache_salt"] = r.CacheSalt
		}
		if r.MinTokens > 0 {
			b["min_tokens"] = r.MinTokens
		}
		if r.PromptLogprobs > 0 {
			b["prompt_logprobs"] = r.PromptLogprobs
		}
	}})
}

// CanOpenReply: vLLM documents continue_final_message. The final message is left open-ended, and the model continues it.
func (a *vllm) CanOpenReply() bool { return true }

func (a *vllm) OpenReply(_ context.Context, req *GenRequest, _, block string) error {
	req.OpenReply, req.AssistantPrefix = true, block
	return nil
}

func (a *vllm) ThinkingBlock(context.Context, []Message, string) string { return "" } // it shows no template; the replies may

func (a *vllm) Capabilities() Caps {
	return Caps{RawCompletions: true, Tokenize: true, Logprobs: true, PromptLogprobs: true, Echo: true,
		IgnoreEOS: true, MinTokens: true, JSONSchema: true, NativeTimings: false, Tools: true,
		MaxSlots: a.slots, CacheControl: "salt", CacheSalt: true,
		// vLLM default logprobs_mode is raw_logprobs (pre-temperature); older versions are equivalent.
		LogprobSemantics: "raw"}
}

func (a *vllm) ParseFlags(string) (map[string]any, map[string]any) { return nil, nil }

// PromMetrics is a minimal Prometheus text parse: Values sums samples per metric name, Labels keeps the
// first sample's labels per metric name.
type PromMetrics struct {
	Values map[string]float64
	Labels map[string]map[string]string
}

// Metrics reads /metrics (optional; callers take deltas around a run for native counters).
func (a *vllm) Metrics(ctx context.Context) (PromMetrics, error) {
	return fetchProm(ctx, &a.base)
}

func fetchProm(ctx context.Context, b *base) (PromMetrics, error) {
	ctx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, b.url+"/metrics", nil)
	if err != nil {
		return PromMetrics{}, err
	}
	resp, err := b.hc.Do(req)
	if err != nil {
		return PromMetrics{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		return PromMetrics{}, &HTTPError{Method: "GET", URL: b.url + "/metrics", Status: resp.StatusCode}
	}
	return ParseProm(resp.Body), nil
}

func ParseProm(r io.Reader) PromMetrics {
	pm := PromMetrics{Values: map[string]float64{}, Labels: map[string]map[string]string{}}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 8<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || line[0] == '#' {
			continue
		}
		sp := strings.LastIndexByte(line, ' ')
		if sp < 0 {
			continue
		}
		v, err := strconv.ParseFloat(line[sp+1:], 64)
		if err != nil {
			continue
		}
		name, lbls := line[:sp], ""
		if i := strings.IndexByte(name, '{'); i >= 0 {
			lbls = strings.TrimSuffix(name[i+1:], "}")
			name = name[:i]
		}
		pm.Values[name] += v
		if _, ok := pm.Labels[name]; !ok && lbls != "" {
			m := map[string]string{}
			for _, kv := range strings.Split(lbls, ",") {
				k, val, ok := strings.Cut(kv, "=")
				if ok {
					m[strings.TrimSpace(k)] = strings.Trim(val, `"`)
				}
			}
			pm.Labels[name] = m
		}
	}
	return pm
}
