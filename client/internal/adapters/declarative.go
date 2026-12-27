package adapters

// Declarative adapter: implements Adapter from an engine profile (data/engines/<id>.yaml, `api:` section;
// schema in data/engines/README.md) on top of the shared OpenAI streaming client (oai.go). One adapter is
// registered per profile at init, named after the profile's `engine` field. Engines that need native APIs
// (ollama NDJSON, vLLM metrics/prompt_logprobs) stay in Go.

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"sync"

	"github.com/inferometer/inferometer/client/internal/gguf"
	"github.com/inferometer/inferometer/data"
	"github.com/inferometer/inferometer/schema"
)

// genericProfile is the built-in fallback for any OpenAI-compatible server (not a catalog engine).
var genericProfile = data.Engine{
	ID: "generic", Engine: "generic", Name: "Generic OpenAI-compatible",
	API: &data.API{
		DetectedBy:       "GET /v1/models",
		LogprobSemantics: "unknown",
		Detect:           data.APIDetect{Rules: []data.APIDetectRule{{Get: "/v1/models", Score: 10}}},
		Probe: data.APIProbe{
			// Optional sources let a generic OpenAI-compatible endpoint still report its configured
			// concurrency limit (TGI /info, llama.cpp /props, SGLang /get_server_info) without an engine
			// profile. A 404 is ignored.
			Sources: []data.APISource{
				{Name: "models", Get: "/v1/models", Required: true},
				{Name: "info", Get: "/info"},
				{Name: "props", Get: "/props"},
				{Name: "serverinfo", Get: "/get_server_info"},
			},
			Fields: data.APIFields{
				ServedIDs: []data.APIExtract{{From: "models", Path: "data[*].id"}},
				NCtx: []data.APIExtract{
					{From: "models", Path: "data[0].max_model_len"},
					{From: "props", Path: "default_generation_settings.n_ctx"},
					{From: "props", Path: "n_ctx"},
					{From: "info", Path: "max_total_tokens"},
				},
				Slots: []data.APIExtract{
					{From: "props", Path: "total_slots"},
					{From: "props", Path: "n_slots"},
					{From: "info", Path: "max_concurrent_requests"},
					{From: "info", Path: "max_concurrency"},
					{From: "info", Path: "max_num_seqs"},
					{From: "info", Path: "max_running_requests"},
					{From: "serverinfo", Path: "max_running_requests"},
				},
			},
		},
		Endpoints: data.APIEndpoints{ChatPrefix: "/v1", RawCompletions: true},
		Caps:      data.APICaps{Logprobs: true}, // JSON schema only if benchinfo says so: an unknown server may ignore response_format
	},
}

func init() {
	profiles := []data.Engine{genericProfile}
	if cat, err := data.Load(); err != nil {
		slog.Error("engine catalog failed to load; only the generic adapter is available", "err", err)
	} else {
		for _, e := range cat.Engines {
			if e.API != nil {
				profiles = append(profiles, e)
			}
		}
	}
	for _, p := range profiles {
		p := p
		Register(p.Engine, func(u, m string, hc *http.Client) Adapter { return newDeclarative(&p, u, m, hc) })
	}
}

type declarative struct {
	base
	p     *data.Engine
	api   *data.API
	rtMu  sync.Mutex
	rt    map[string]any // runtime learned from completion chunks
	slots int
	// modelPath is the probe-reported local path hint (never recorded). It is
	// empty when the probe only reported an HF repo id or a served model name.
	modelPath string
}

func newDeclarative(p *data.Engine, u, m string, hc *http.Client) *declarative {
	return &declarative{base: newBase(u, m, hc), p: p, api: p.API}
}

func (a *declarative) Name() string { return a.p.Engine }

// LocalModelPath returns the probe-reported path, if it looks like a path rather
// than an HF repo id or served model name. The caller must check it locally.
func (a *declarative) LocalModelPath() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.modelPath
}

func (a *declarative) setLocalModelPath(p string) {
	a.mu.Lock()
	a.modelPath = p
	a.mu.Unlock()
}

func (a *declarative) ParseFlags(string) (map[string]any, map[string]any) { return nil, nil }

// fetch GETs p and decodes JSON; liveness fetches ignore the body.
func (a *declarative) fetch(ctx context.Context, p string, liveness bool) (any, error) {
	if liveness {
		return nil, a.getJSON(ctx, p, nil)
	}
	var v any
	err := a.getJSON(ctx, p, &v)
	return v, err
}

// fetchSource gets one probe source.
func (a *declarative) fetchSource(ctx context.Context, s data.APISource) (any, error) {
	if s.Format != "prometheus" {
		return a.fetch(ctx, s.Get, s.LivenessKey != "")
	}
	pm, err := fetchProm(ctx, &a.base)
	if err != nil {
		return nil, err
	}
	values, labels := map[string]any{}, map[string]any{}
	for k, v := range pm.Values {
		values[k] = v
	}
	for k, ls := range pm.Labels {
		m := map[string]any{}
		for n, v := range ls {
			m[n] = v
		}
		labels[k] = m
	}
	return map[string]any{"values": values, "labels": labels}, nil
}

// ReportsDrafting asks the engine again, with only the sources the answer is in.
func (a *declarative) ReportsDrafting(ctx context.Context) *bool {
	srcs := map[string]any{}
	for _, s := range a.api.Probe.Sources {
		if !slices.ContainsFunc(a.api.Probe.Fields.SpecDecoding, func(c data.APIExtract) bool { return c.From == s.Name }) {
			continue
		}
		if root, err := a.fetchSource(ctx, s); err == nil {
			srcs[s.Name] = root
		}
	}
	return draftingFrom(srcs, a.api.Probe.Fields.SpecDecoding)
}

// draftingFrom reads what the engine says about drafting. A "no" counts only from a definite source.
func draftingFrom(srcs map[string]any, cs []data.APIExtract) *bool {
	yes, no := true, false
	for _, c := range cs {
		root, ok := srcs[c.From]
		if !ok {
			continue
		}
		if c.Gt != nil || len(c.Map) > 0 {
			if v, ok := extractValue(srcs, c); ok && v != false {
				return &yes
			}
			continue
		}
		v, ok := lookPath(root, c.Path)
		switch {
		case !ok:
		case saysNo(v):
			if c.Definite {
				return &no
			}
		default:
			return &yes
		}
	}
	return nil
}

func saysNo(v any) bool {
	switch x := v.(type) {
	case nil:
		return true
	case bool:
		return !x
	case float64:
		return x == 0
	case string:
		return x == "" || strings.EqualFold(x, "none") || strings.EqualFold(x, "off") || strings.EqualFold(x, "false")
	case map[string]any:
		return len(x) == 0
	}
	return false
}

func (a *declarative) Detect(ctx context.Context) (int, error) {
	d := a.api.Detect
	type res struct {
		root any
		err  error
	}
	cache := map[string]res{}
	get := func(p string) res {
		if r, ok := cache[p]; ok {
			return r
		}
		root, err := a.fetch(ctx, p, false)
		cache[p] = res{root, err}
		return cache[p]
	}
	score := 0
	var lastErr error
	failed := 0
	for _, r := range d.Rules {
		got := get(r.Get)
		if got.err != nil {
			lastErr = got.err
			failed++
			continue
		}
		if !condsHold(got.root, r.When) {
			continue
		}
		if r.Deny {
			return 0, nil
		}
		if d.Combine == "sum" {
			score += r.Score
		} else {
			score = max(score, r.Score)
		}
	}
	c := d.Cap
	if c == 0 {
		c = 100
	}
	score = min(score, c)
	if score == 0 && failed == len(d.Rules) && lastErr != nil {
		return 0, lastErr
	}
	return score, nil
}

func (a *declarative) runtimeSnapshot() map[string]any {
	a.rtMu.Lock()
	defer a.rtMu.Unlock()
	if a.rt == nil {
		return nil
	}
	cp := make(map[string]any, len(a.rt))
	for k, v := range a.rt {
		cp[k] = v
	}
	return cp
}

// selectEntry picks one list element per APISelect (see data.APISelect).
func (a *declarative) selectEntry(root any, s *data.APISelect) any {
	vals := evalPath(root, s.Path)
	if len(vals) == 1 {
		if arr, ok := vals[0].([]any); ok {
			vals = arr
		}
	}
	a.mu.Lock()
	model := a.model
	a.mu.Unlock()
	var first, pick any
	for _, v := range vals {
		if condsAny(v, s.Skip) {
			continue
		}
		if first == nil {
			first = v
		}
		ids := evalPath(v, s.IDPath)
		switch {
		case model != "" && len(ids) > 0 && ids[0] == model:
			return v
		case model == "" && pick == nil && len(s.Prefer) > 0 && condsHold(v, s.Prefer):
			pick = v
		}
	}
	if pick != nil {
		return pick
	}
	return first
}

func condsAny(v any, cs []data.APICond) bool {
	if len(cs) == 0 {
		return false
	}
	for _, c := range cs {
		if condHolds(v, c) {
			return true
		}
	}
	return false
}

func (a *declarative) Probe(ctx context.Context) (engineInfo, modelInfo, error) {
	api := a.api
	sem := api.LogprobSemantics
	if sem == "" {
		sem = "unknown"
	}
	ei := engineInfo{Name: a.p.Engine, DetectedBy: api.DetectedBy, WrapperChain: []wrapperLink{}, LogprobSemantics: sem}
	for _, w := range api.WrapperChain {
		if !w.FromRuntime {
			ei.WrapperChain = append(ei.WrapperChain, wrapperLink{Name: w.Name})
		}
	}
	var mi modelInfo
	a.setLocalModelPath("") // a failed probe must not leave a stale path hint
	srcs := map[string]any{}
	raw := map[string]any{}
	for _, s := range api.Probe.Sources {
		root, err := a.fetchSource(ctx, s)
		if err != nil {
			if s.LivenessKey != "" {
				raw[s.LivenessKey] = err.Error()
			} else if s.Required {
				return ei, mi, err
			}
			continue
		}
		if s.Select != nil {
			root = a.selectEntry(root, s.Select)
		}
		if root != nil {
			srcs[s.Name] = root
		}
	}
	f := api.Probe.Fields
	first := func(cs []data.APIExtract) (any, bool) {
		for _, c := range cs {
			if v, ok := extractValue(srcs, c); ok {
				return v, true
			}
		}
		return nil, false
	}
	firstStr := func(cs []data.APIExtract) string {
		v, _ := first(cs)
		s, _ := v.(string)
		return s
	}
	firstInt := func(cs []data.APIExtract) int {
		v, _ := first(cs)
		n, _ := v.(float64)
		return int(n)
	}
	var served []string
	collectServed := func() {
		served = nil
		for _, c := range f.ServedIDs {
			for _, s := range allStrings(srcs, c) {
				if !contains(served, s) {
					served = append(served, s)
				}
			}
		}
	}
	collectServed()
	if api.Probe.SetModel && len(served) > 0 {
		a.setModelIfEmpty(served[0])
	}
	// A 1-token completion reveals the wrapped runtime (LM Studio) when the model is loaded.
	if r := api.Probe.RequestIf; r != nil && api.Runtime != nil && a.runtimeSnapshot() == nil {
		if root, ok := srcs[r.Source]; ok && condsHold(root, r.When) {
			pctx, cancel := context.WithTimeout(ctx, probeTimeout)
			_, _ = a.Complete(pctx, GenRequest{Messages: []Message{{Role: "user", Content: "hi"}}, MaxTokens: 1})
			cancel()
		}
	}
	if rt := a.runtimeSnapshot(); rt != nil {
		srcs["runtime"] = rt
		for _, w := range api.WrapperChain {
			if w.FromRuntime {
				if n, _ := rt["name"].(string); n != "" {
					v, _ := rt["version"].(string)
					ei.WrapperChain = append(ei.WrapperChain, wrapperLink{Name: n, Version: v})
				}
			}
		}
	}
	if s := firstStr(f.EngineName); s != "" {
		ei.Name = s
	}
	ei.Version = firstStr(f.Version)
	ei.Commit = firstStr(f.Commit)
	ei.Backend = firstStr(f.Backend)
	ei.NCtx = firstInt(f.NCtx)
	ei.Slots = firstInt(f.Slots)
	a.mu.Lock()
	a.slots = ei.Slots
	a.mu.Unlock()
	if r := draftingFrom(srcs, f.SpecDecoding); r != nil {
		ei.SpecDecoding, ei.Drafting = *r, &schema.Drafting{Reported: r}
	}
	mi.Evidence.ServedIDs = served
	modelPath := firstStr(f.ModelFile)
	modelRef := firstStr(f.ModelRef)
	// Expose a local path hint without recording it. A model_ref can be an HF
	// repo id; only path-like refs are candidates. The consumer stats the path,
	// so a container-internal one that does not exist on this host is ignored.
	localPath := modelPath
	if modelRef != "" && !looksLikeHFRepo(modelRef) {
		localPath = modelRef
	}
	a.setLocalModelPath(localPath)
	if modelPath != "" {
		mi.Evidence.FileName = baseName(modelPath) // basename only
	}
	if s := firstStr(f.HFRepo); s != "" {
		mi.Evidence.HFRepo = s
	}
	if s := modelRef; s != "" {
		if looksLikeHFRepo(s) {
			mi.Evidence.HFRepo = s
		} else {
			mi.Evidence.FileName = baseName(s)
		}
	}
	mi.Evidence.LMStudioQuant = firstStr(f.LMStudioQuant)
	if arch := firstStr(f.GGUFArch); arch != "" {
		mi.Evidence.GGUF = &schema.GGUFInfo{Architecture: arch, FileType: firstStr(f.GGUFFileType), ContextLength: firstInt(f.GGUFContextLength)}
	}
	// llama.cpp-family servers expose the model path but not its layer count. When the engine runs on this
	// machine, read the GGUF header for block_count (and the identity fields); a remote path fails softly.
	// The path itself is never recorded: only the header fields reach the run document.
	if modelPath != "" && (mi.Evidence.GGUF == nil || mi.Evidence.GGUF.BlockCount == 0 || mi.Evidence.GGUF.KVBytesPerToken == 0) {
		if g, meta, err := gguf.ReadFile(modelPath); err == nil {
			if mi.Evidence.GGUF == nil {
				mi.Evidence.GGUF = g
			} else {
				mi.Evidence.GGUF.BlockCount = g.BlockCount
			}
			if meta != nil && mi.Evidence.GGUF.KVBytesPerToken == 0 {
				gguf.FillKV(mi.Evidence.GGUF, meta)
			}
		}
	}
	for k, cs := range f.Raw {
		if v, ok := first(cs); ok {
			raw[k] = v
		}
	}
	for _, rc := range f.RawCopy {
		for _, o := range evalPath(srcs[rc.From], rc.Path) {
			if m, ok := o.(map[string]any); ok {
				for _, k := range rc.Keys {
					if v, ok := m[k]; ok && v != nil {
						raw[k] = v
					}
				}
			}
		}
	}
	if len(raw) > 0 {
		mi.Evidence.Raw = raw
	}
	return ei, mi, nil
}

func (a *declarative) Tokenize(ctx context.Context, text string) (int, bool, error) {
	t := a.api.Endpoints.Tokenize
	if t == nil {
		return 0, false, nil
	}
	vars := map[string]any{"text": text, "model": a.servedModelIf(ctx, t.Body)}
	body, _ := renderTemplate(anyMap(t.Body), vars)
	var out any
	if err := a.postTokenize(ctx, t.Path, body, &out); err != nil {
		return 0, true, err
	}
	for _, p := range t.CountPaths {
		for _, v := range evalPath(out, p) {
			switch x := v.(type) {
			case float64:
				if x > 0 {
					return int(x), true, nil
				}
			case []any:
				return len(x), true, nil
			}
		}
	}
	return 0, true, nil
}

// servedModelIf resolves the model id only when the template uses "$model".
func (a *declarative) servedModelIf(ctx context.Context, tmpl map[string]any) string {
	for _, v := range tmpl {
		if v == "$model" {
			return a.servedModel(ctx)
		}
	}
	return ""
}

func anyMap(m map[string]any) any { return m }

func (a *declarative) Capabilities() Caps {
	api := a.api
	a.mu.Lock()
	slots := a.slots
	a.mu.Unlock()
	if api.Caps.MaxSlots > 0 {
		slots = api.Caps.MaxSlots
	}
	sem := api.LogprobSemantics
	if sem == "" {
		sem = "unknown"
	}
	k := api.Knobs
	cc := api.CacheControl
	if cc == "" {
		switch {
		case len(k.NoCache) > 0:
			cc = "toggle"
		case len(k.CacheSalt) > 0:
			cc = "salt"
		default:
			cc = "none"
		}
	}
	return Caps{
		RawCompletions: api.Endpoints.RawCompletions, Tokenize: api.Endpoints.Tokenize != nil,
		Tools: api.Caps.Tools, Logprobs: api.Caps.Logprobs, PromptLogprobs: len(k.PromptLogprobs) > 0, Echo: api.Caps.Echo,
		IgnoreEOS: len(k.IgnoreEOS) > 0, MinTokens: len(k.MinTokens) > 0, JSONSchema: api.Caps.JSONSchema,
		AssistantPrefill: len(k.AssistantPrefill) > 0, CachePromptToggle: len(k.NoCache) > 0,
		CacheControl: cc, CacheSalt: len(k.CacheSalt) > 0, CacheDisableArgs: api.CacheDisableArgs,
		CacheBuster:        api.CacheBuster,
		RequiredLaunchArgs: api.RequiredLaunchArgs,
		NativeTimings:      nativeFormat(api.Timings) != "none",
		MaxSlots:           slots, LogprobSemantics: sem,
	}
}

func nativeFormat(t data.APITimings) string {
	if t.Format == "" {
		return "none"
	}
	return t.Format
}

func (a *declarative) Complete(ctx context.Context, req GenRequest) (GenResult, error) {
	api := a.api
	if req.Raw && !api.Endpoints.RawCompletions { // no raw endpoint: send the prompt as a single user turn
		req.Raw = false
		req.Messages = []Message{{Role: "user", Content: req.Prompt}}
	}
	timings := nativeFormat(api.Timings)
	chunkField := api.Timings.Field
	switch {
	case chunkField != "":
	case timings == "llama_cpp_timings":
		chunkField = "timings"
	case timings == "lmstudio_stats":
		chunkField = "stats"
	}
	res, err := a.oaiComplete(ctx, req, oaiConfig{
		Prefix: api.Endpoints.ChatPrefix,
		Mutate: func(b map[string]any, r GenRequest, chat bool) { a.applyKnobs(b, r) },
		OnChunk: func(obj map[string]json.RawMessage, res *GenResult) {
			if rt := api.Runtime; rt != nil {
				if raw, ok := obj[rt.ChunkField]; ok {
					var v any
					if json.Unmarshal(raw, &v) == nil {
						n := evalPath(v, rt.NamePath)
						if len(n) > 0 {
							m := map[string]any{"name": n[0]}
							if ver := evalPath(v, rt.VersionPath); len(ver) > 0 {
								m["version"] = ver[0]
							}
							a.rtMu.Lock()
							a.rt = m
							a.rtMu.Unlock()
						}
					}
				}
			}
			if raw, ok := obj["timings"]; ok && timings != "llama_cpp_timings" { // TabbyAPI: llama.cpp's names, only after drafting
				if d := llamaDraft(raw); d != nil {
					res.Draft = d
				}
			}
			if chunkField == "" {
				return
			}
			if raw, ok := obj[chunkField]; ok {
				switch timings {
				case "llama_cpp_timings":
					if nt := parseLlamaTimings(raw); nt != nil {
						res.Native = nt
					}
					if c := llamaCacheN(raw); c != nil {
						res.CachedTokens = c
					}
					if d := llamaDraft(raw); d != nil {
						res.Draft = d
					}
				case "lmstudio_stats":
					if nt := parseLMStudioStats(raw); nt != nil {
						res.Native = nt
					}
				}
			}
		},
	})
	if timings == "lmstudio_stats" {
		completeLMStudioStats(&res)
	}
	if timings == "koboldcpp_perf" && err == nil {
		var perf koboldPerf
		if a.getJSON(ctx, api.Timings.Endpoint, &perf) == nil {
			if nt := perf.timings(res); nt != nil {
				res.Native, res.Draft = nt, perf.draft()
			}
		}
	}
	return res, err
}

// replyMark stands for the reply while the chat template is applied.
const replyMark = "REPLY-STARTS-HERE"

func (a *declarative) CanOpenReply() bool {
	return a.api.Endpoints.ApplyTemplate != "" || len(a.api.Knobs.AssistantPrefill) > 0
}

// OpenReply uses the chat template when the engine shows it, else a trailing assistant message that the engine continues.
func (a *declarative) OpenReply(ctx context.Context, req *GenRequest, effort, block string) error {
	if a.api.Endpoints.ApplyTemplate == "" {
		req.OpenReply, req.AssistantPrefix = true, block
		return nil
	}
	prompt, err := a.openedPrompt(ctx, req.Messages, effort)
	if err != nil {
		return err
	}
	req.Raw, req.Prompt, req.Messages = true, prompt+block, nil
	return nil
}

// openedPrompt has the engine write the conversation with a finished reply and one more turn, and cuts the text where the reply's own words
// begin. So the template itself says how a reply without thinking starts, for any model.
func (a *declarative) openedPrompt(ctx context.Context, messages []Message, effort string) (string, error) {
	text, err := a.applyTemplate(ctx, append(slices.Clone(messages), Message{Role: "assistant", Content: replyMark}, Message{Role: "user", Content: "Thank you."}), effort)
	if err != nil {
		return "", err
	}
	prompt, _, found := strings.Cut(text, replyMark)
	if !found {
		return "", errors.New("the chat template does not show the reply")
	}
	return prompt, nil
}

// ThinkingBlock compares the prompt for a new reply with the one that ends where a finished reply's words begin. What the template adds is
// the start of the thinking, or a whole empty block.
func (a *declarative) ThinkingBlock(ctx context.Context, messages []Message, effort string) string {
	if a.api.Endpoints.ApplyTemplate == "" {
		return ""
	}
	opened, err := a.openedPrompt(ctx, messages, effort)
	if err != nil {
		return ""
	}
	fresh, err := a.applyTemplate(ctx, messages, effort)
	if err != nil {
		return ""
	}
	added, _ := strings.CutPrefix(fresh, opened) // unchanged when the two differ earlier; then no tag is at its start
	return EmptyThinking(added)
}

func (a *declarative) applyTemplate(ctx context.Context, messages []Message, effort string) (string, error) {
	render := func(kwargs map[string]any) (string, error) {
		var out struct{ Prompt string }
		err := a.postJSON(ctx, a.api.Endpoints.ApplyTemplate, map[string]any{"messages": messages, "chat_template_kwargs": kwargs}, &out)
		return out.Prompt, err
	}
	text, err := render(map[string]any{"enable_thinking": false, "reasoning_effort": effort})
	if err != nil && ctx.Err() == nil { // some templates refuse a word they do not know
		text, err = render(map[string]any{"enable_thinking": false})
	}
	return text, err
}

var thinkTag = regexp.MustCompile(`^(?:<([a-zA-Z:_]*think[a-zA-Z_]*)>|\[(THINK)\])`)

// EmptyThinking returns the empty, closed form of the thinking block that text starts with; "" when it starts with none. A block that is
// already empty and closed is returned as it is.
func EmptyThinking(text string) string {
	text = strings.TrimLeft(text, " \n")
	m := thinkTag.FindStringSubmatch(text)
	if m == nil {
		return ""
	}
	end, gap := "</"+m[1]+">", "\n\n"
	if m[2] != "" {
		end, gap = "[/THINK]", ""
	}
	if inside, after, closed := strings.Cut(text[len(m[0]):], end); closed && strings.TrimSpace(inside) == "" {
		return m[0] + inside + end + after[:len(after)-len(strings.TrimLeft(after, " \n"))]
	}
	return m[0] + gap + end + gap
}

// applyKnobs merges the profile's request templates for the features the request asks for.
func (a *declarative) applyKnobs(b map[string]any, r GenRequest) {
	k := a.api.Knobs
	vars := map[string]any{"min_tokens": r.MinTokens, "prompt_logprobs": r.PromptLogprobs, "top_logprobs": max(r.TopLogprobs, 1),
		"cache_salt": r.CacheSalt}
	merge := func(t map[string]any) {
		if len(t) == 0 {
			return
		}
		if m, ok := renderTemplate(t, vars); ok {
			for key, v := range m.(map[string]any) {
				b[key] = v
			}
		}
	}
	if r.DisableThinking {
		merge(k.DisableThinking)
	}
	if r.NoCache {
		merge(k.NoCache)
	}
	if r.IgnoreEOS {
		merge(k.IgnoreEOS)
	}
	if r.MinTokens > 0 {
		merge(k.MinTokens)
	}
	if r.Logprobs {
		merge(k.Logprobs)
	}
	if r.PromptLogprobs > 0 {
		merge(k.PromptLogprobs)
	}
	if r.AssistantPrefix != "" || r.OpenReply {
		merge(k.AssistantPrefill)
	}
	if r.KeepSpecialTokens {
		merge(k.KeepSpecialTokens)
	}
	if r.CacheSalt != "" {
		merge(k.CacheSalt)
	}
}
