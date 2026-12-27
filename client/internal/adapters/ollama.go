package adapters

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/gguf"
	"github.com/inferometer/inferometer/client/internal/maker"
	"github.com/inferometer/inferometer/schema"
)

type ollama struct {
	base
	version string
	slots   int
	// modelPath is the model blob on the server's disk and modelBytes the size Ollama reports for the model, both
	// from the last Probe. The path is a hint and is never recorded (LocalModelPathProvider).
	modelPath  string
	modelBytes int64
}

func init() {
	Register("ollama", func(u, m string, hc *http.Client) Adapter { return &ollama{base: newBase(u, m, hc)} })
}

func (a *ollama) Name() string { return "ollama" }

// LocalModelPath returns the model blob named by /api/show.
func (a *ollama) LocalModelPath() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.modelPath
}

// ReportedModelBytes returns the model's size on disk from /api/tags: its weights plus a few KB of template and
// license text. It is 0 when that total also covers something that is not the main weights.
func (a *ollama) ReportedModelBytes() int64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.modelBytes
}

// ollamaModelPath returns the first FROM line of a Modelfile that names a file. Ollama prints the model blob first and
// its projectors after it.
func ollamaModelPath(modelfile string) string {
	for _, line := range strings.Split(modelfile, "\n") {
		if p, ok := strings.CutPrefix(strings.TrimSpace(line), "FROM "); ok {
			if p = strings.Trim(strings.TrimSpace(p), `"`); filepath.IsAbs(p) {
				return p
			}
			return ""
		}
	}
	return ""
}

func (a *ollama) Detect(ctx context.Context) (int, error) {
	var v struct {
		Version string `json:"version"`
	}
	if err := a.getJSON(ctx, "/api/version", &v); err != nil {
		return 0, err
	}
	if v.Version == "" {
		return 0, nil
	}
	a.version = v.Version
	score := 70
	var tags struct {
		Models []any `json:"models"`
	}
	if a.getJSON(ctx, "/api/tags", &tags) == nil {
		score = 95
	}
	return score, nil
}

// resolveModel picks the configured model, else the first loaded model (/api/ps), else the first pulled.
func (a *ollama) resolveModel(ctx context.Context) string {
	a.mu.Lock()
	m := a.model
	a.mu.Unlock()
	if m != "" {
		return m
	}
	var ps struct {
		Models []map[string]any `json:"models"`
	}
	if a.getJSON(ctx, "/api/ps", &ps) == nil && len(ps.Models) > 0 {
		m = firstStr(ps.Models[0], "name", "model")
	}
	if m == "" {
		var tags struct {
			Models []map[string]any `json:"models"`
		}
		if a.getJSON(ctx, "/api/tags", &tags) == nil && len(tags.Models) > 0 {
			m = firstStr(tags.Models[0], "name", "model")
		}
	}
	a.setModelIfEmpty(m)
	return m
}

func firstStr(m map[string]any, keys ...string) string {
	for _, k := range keys {
		if s := str(m, k); s != "" {
			return s
		}
	}
	return ""
}

func (a *ollama) Probe(ctx context.Context) (engineInfo, modelInfo, error) {
	ei := engineInfo{Name: "ollama", WrapperChain: []wrapperLink{{Name: "ollama"}, {Name: "llama.cpp"}},
		DetectedBy: "GET /api/version", LogprobSemantics: "unknown"}
	var mi modelInfo
	a.mu.Lock()
	a.modelPath, a.modelBytes = "", 0 // a failed probe must not leave a stale hint
	a.mu.Unlock()
	var v struct {
		Version string `json:"version"`
	}
	if err := a.getJSON(ctx, "/api/version", &v); err != nil {
		return ei, mi, err
	}
	a.version = v.Version
	ei.Version = v.Version
	ei.WrapperChain[0].Version = v.Version
	model := a.resolveModel(ctx)
	if model == "" {
		return ei, mi, fmt.Errorf("ollama: no model loaded or pulled")
	}
	mi.Evidence.ServedIDs = []string{model}
	raw := map[string]any{}
	var show struct {
		Details    map[string]any `json:"details"`
		ModelInfo  map[string]any `json:"model_info"`
		Parameters string         `json:"parameters"`
		Modelfile  string         `json:"modelfile"`
		Projector  map[string]any `json:"projector_info"`
	}
	if err := a.postJSON(ctx, "/api/show", map[string]any{"model": model}, &show); err != nil {
		return ei, mi, fmt.Errorf("ollama /api/show: %w", err)
	}
	for _, k := range []string{"family", "parameter_size", "quantization_level", "format"} {
		if s := str(show.Details, k); s != "" {
			raw[k] = s
		}
	}
	if d := str(show.Details, "digest"); d != "" {
		mi.Evidence.OllamaDigest = d
	}
	if s := maker.FromGGUF(show.ModelInfo); s != "" {
		raw["quantized_by"] = s
	}
	arch := str(show.ModelInfo, "general.architecture")
	g := &schema.GGUFInfo{Architecture: arch, Name: str(show.ModelInfo, "general.name"), FileType: str(show.Details, "quantization_level"), SizeLabel: str(show.Details, "parameter_size")}
	if arch != "" {
		g.ContextLength = int(num(show.ModelInfo, arch+".context_length"))
		if n := int(num(show.ModelInfo, arch+".block_count")); n > 0 {
			g.BlockCount = n
		}
	}
	g.ParamsTotal = int64(num(show.ModelInfo, "general.parameter_count"))
	if qv := int(num(show.ModelInfo, "general.quantization_version")); qv > 0 {
		g.QuantVersion = qv
	}
	// Ollama exposes the model's GGUF metadata through /api/show. Derive the KV geometry from it (the
	// same best-effort rule as a local GGUF header) for the memory preflight.
	if arch != "" {
		meta := &gguf.Metadata{KV: show.ModelInfo, Arch: arch}
		gguf.FillKV(g, meta)
	}
	if arch != "" || g.FileType != "" {
		mi.Evidence.GGUF = g
	}
	// num_parallel is an Ollama server option, not a model property. It is accepted in a Modelfile
	// "parameters" block; when present it is the engine's configured concurrency limit.
	a.slots = ollamaSlots(show.Parameters, show.ModelInfo)
	ei.Slots = a.slots
	if d := ollamaDrafts(show.Modelfile, show.Parameters); d != nil && show.Modelfile != "" {
		ei.SpecDecoding, ei.Drafting = *d, &schema.Drafting{Reported: d}
	}
	// Loaded state: size_vram, digest, loaded context.
	var ps struct {
		Models []map[string]any `json:"models"`
	}
	if a.getJSON(ctx, "/api/ps", &ps) == nil {
		for _, m := range ps.Models {
			if firstStr(m, "name", "model") != model {
				continue
			}
			size, sizeVRAM := num(m, "size"), num(m, "size_vram")
			raw["size"] = size
			raw["size_vram"] = sizeVRAM
			if size > 0 && g.WeightBytes == 0 {
				g.WeightBytes = int64(size) // loaded model size: the best weight-bytes evidence Ollama gives
			}
			// Measured residency: the share of the loaded model that Ollama put in VRAM. This is the best
			// available fraction (the engine reports no layer count), and 0 is a real CPU-only measurement.
			if size > 0 && sizeVRAM >= 0 {
				frac := math.Min(1, math.Max(0, sizeVRAM/size))
				ei.GPULayersFrac = &frac
			}
			if d := str(m, "digest"); d != "" && mi.Evidence.OllamaDigest == "" {
				mi.Evidence.OllamaDigest = d
			}
			if n := int(num(m, "context_length")); n > 0 { // newer Ollama versions
				ei.NCtx = n
			}
		}
	}
	var tags struct {
		Models []map[string]any `json:"models"`
	}
	var onDisk int64
	if a.getJSON(ctx, "/api/tags", &tags) == nil {
		for _, m := range tags.Models {
			if firstStr(m, "name", "model") != model {
				continue
			}
			if mi.Evidence.OllamaDigest == "" {
				mi.Evidence.OllamaDigest = str(m, "digest")
			}
			onDisk = int64(num(m, "size"))
		}
	}
	// The reported total has one number for everything in the model, so it says nothing about the main weights when a
	// vision projector or an engram table is part of it.
	if len(show.Projector) > 0 || gguf.DeclaresEngram(show.ModelInfo) {
		onDisk = 0
	}
	a.mu.Lock()
	a.modelPath, a.modelBytes = ollamaModelPath(show.Modelfile), onDisk
	a.mu.Unlock()
	if len(raw) > 0 {
		mi.Evidence.Raw = raw
	}
	return ei, mi, nil
}

// ollamaSlots reads num_parallel from /api/show (parameters block or model_info). Ollama has no
// API for the server's OLLAMA_NUM_PARALLEL default; an absent value stays unknown (0).
func ollamaSlots(parameters string, info map[string]any) int {
	if n := int(num(info, "num_parallel")); n > 0 {
		return n
	}
	for _, line := range strings.Split(parameters, "\n") {
		f := strings.Fields(line)
		if len(f) >= 2 && f[0] == "num_parallel" {
			if n, err := strconv.Atoi(f[1]); err == nil && n > 0 {
				return n
			}
		}
	}
	return 0
}

func (a *ollama) Tokenize(context.Context, string) (int, bool, error) { return 0, false, nil }

// ollamaOptions maps GenRequest to Ollama's options object. Extra["num_ctx"] and other Ollama option
// names listed in ollamaOptionKeys go into options; remaining Extra keys go to the top level.
var ollamaOptionKeys = map[string]bool{"num_ctx": true, "num_batch": true, "num_gpu": true, "repeat_penalty": true, "min_p": true, "stop": true}

func buildOllamaBody(model string, req GenRequest, logprobsOK bool) (string, map[string]any) {
	opts := map[string]any{"temperature": req.Temperature}
	if req.MaxTokens > 0 {
		opts["num_predict"] = req.MaxTokens
	}
	if req.TopK > 0 {
		opts["top_k"] = req.TopK
	}
	if req.TopP > 0 {
		opts["top_p"] = req.TopP
	}
	if req.Seed != nil {
		opts["seed"] = *req.Seed
	}
	body := map[string]any{"model": model, "stream": true, "options": opts}
	ep := "/api/chat"
	if req.Raw {
		ep = "/api/generate"
		body["prompt"] = req.Prompt
		body["raw"] = true // bypass the chat template
	} else {
		body["messages"] = req.Messages
	}
	if req.DisableThinking {
		body["think"] = false
	}
	if len(req.ResponseFormat) > 0 {
		var rf struct {
			Type       string `json:"type"`
			JSONSchema struct {
				Schema json.RawMessage `json:"schema"`
			} `json:"json_schema"`
		}
		if json.Unmarshal(req.ResponseFormat, &rf) == nil {
			switch {
			case rf.Type == "json_schema" && len(rf.JSONSchema.Schema) > 0:
				body["format"] = rf.JSONSchema.Schema
			case rf.Type == "json_object":
				body["format"] = "json"
			}
		}
	}
	if req.Logprobs && logprobsOK {
		body["logprobs"] = true
		if req.TopLogprobs > 0 {
			body["top_logprobs"] = req.TopLogprobs
		}
	}
	for k, v := range req.Extra {
		if ollamaOptionKeys[k] {
			opts[k] = v
		} else {
			body[k] = v
		}
	}
	// A zero top_p/top_k is "unset", never a value to send (TGI and strict OAI servers reject it).
	sanitizeSampling(opts)
	sanitizeSampling(body)
	return ep, body
}

// ollamaHasLogprobs: native logprobs arrived in Ollama 0.12.11 (uncertain, verify against a real engine).
func ollamaHasLogprobs(version string) bool {
	parts := strings.SplitN(strings.TrimPrefix(version, "v"), ".", 3)
	if len(parts) < 3 {
		return false
	}
	maj, _ := strconv.Atoi(parts[0])
	min, _ := strconv.Atoi(parts[1])
	patch := 0
	for _, r := range parts[2] {
		if r < '0' || r > '9' {
			break
		}
		patch = patch*10 + int(r-'0')
	}
	if maj != 0 {
		return maj > 0
	}
	return min > 12 || (min == 12 && patch >= 11)
}

type ollamaChunk struct {
	Response string `json:"response"`
	Thinking string `json:"thinking"`
	Message  struct {
		Content  string `json:"content"`
		Thinking string `json:"thinking"`
	} `json:"message"`
	Done               bool   `json:"done"`
	DoneReason         string `json:"done_reason"`
	PromptEvalCount    int    `json:"prompt_eval_count"`
	PromptEvalDuration int64  `json:"prompt_eval_duration"`
	EvalCount          int    `json:"eval_count"`
	EvalDuration       int64  `json:"eval_duration"`
	Error              string `json:"error"`
	Logprobs           []struct {
		Token       string  `json:"token"`
		Logprob     float64 `json:"logprob"`
		TopLogprobs []struct {
			Token   string  `json:"token"`
			Logprob float64 `json:"logprob"`
		} `json:"top_logprobs"`
	} `json:"logprobs"`
}

// Complete streams from native /api/generate (raw) or /api/chat (NDJSON). TFirst is recorded at the first
// chunk with any response or thinking text (same choice as oai.go).
func (a *ollama) Complete(ctx context.Context, req GenRequest) (GenResult, error) {
	var res GenResult
	model := a.resolveModel(ctx)
	ep, body := buildOllamaBody(model, req, ollamaHasLogprobs(a.version))
	bs, err := json.Marshal(body)
	if err != nil {
		return res, fmt.Errorf("marshal request: %w", err)
	}
	if _, ok := ctx.Deadline(); !ok {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, maxCompleteDur)
		defer cancel()
	}
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, a.url+ep, strings.NewReader(string(bs)))
	if err != nil {
		return res, fmt.Errorf("build request: %w", err)
	}
	hreq.Header.Set("Content-Type", "application/json")
	res.T0 = time.Now()
	resp, err := a.hc.Do(hreq)
	if err != nil {
		return res, fmt.Errorf("POST %s: %w", ep, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return res, &HTTPError{Method: "POST", URL: a.url + ep, Status: resp.StatusCode, Body: snippet(data)}
	}
	var text, thinking strings.Builder
	reasoning := 0
	br := bufio.NewReaderSize(limitStream(resp.Body, maxStreamBytes), 64<<10)
	for {
		line, rerr := br.ReadBytes('\n')
		if l := strings.TrimSpace(string(line)); l != "" {
			now := time.Now()
			var ch ollamaChunk
			if err := json.Unmarshal([]byte(l), &ch); err != nil {
				return res, fmt.Errorf("decode ndjson: %w (line: %s)", err, snippet([]byte(l)))
			}
			if ch.Error != "" {
				res.Text = text.String()
				return res, fmt.Errorf("engine error mid-stream: %s", ch.Error)
			}
			content := ch.Response + ch.Message.Content
			think := ch.Thinking + ch.Message.Thinking
			if content != "" || think != "" {
				n := len(ch.Logprobs)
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
					reasoning += n
				}
			}
			text.WriteString(content)
			thinking.WriteString(think)
			for _, lp := range ch.Logprobs {
				tt := TokenTop{Token: lp.Token, Logprob: lp.Logprob}
				for _, t := range lp.TopLogprobs {
					tt.Top = append(tt.Top, schema.TokenLogprob{T: t.Token, LP: t.Logprob})
				}
				res.Logprobs = append(res.Logprobs, tt)
			}
			if ch.Done {
				res.StreamEnded = true
				res.FinishReason = ch.DoneReason
				res.PromptTokens = ch.PromptEvalCount
				res.CompletionTokens = ch.EvalCount
				res.Native = ollamaTimings(ch)
			}
			if err := checkChunks(len(res.Chunks), req.MaxTokens); err != nil {
				res.Text = text.String()
				return res, err
			}
		}
		if rerr != nil {
			if rerr != io.EOF {
				res.Text = text.String()
				if ctx.Err() != nil {
					return res, fmt.Errorf("stream cancelled: %w", ctx.Err())
				}
				return res, fmt.Errorf("stream: %w", rerr)
			}
			break
		}
	}
	res.Text, res.Reasoning = text.String(), thinking.String()
	res.ReasoningTokens = reasoning
	return res, nil
}

func ollamaTimings(ch ollamaChunk) *NativeTimings {
	nt := &NativeTimings{PromptTokens: ch.PromptEvalCount, GenTokens: ch.EvalCount,
		PromptMs: float64(ch.PromptEvalDuration) / 1e6, GenMs: float64(ch.EvalDuration) / 1e6}
	if ch.PromptEvalDuration > 0 {
		nt.PPTokPerSec = float64(ch.PromptEvalCount) / (float64(ch.PromptEvalDuration) / 1e9)
	}
	if ch.EvalDuration > 0 {
		nt.TGTokPerSec = float64(ch.EvalCount) / (float64(ch.EvalDuration) / 1e9)
	}
	return nt
}

func (a *ollama) Capabilities() Caps {
	return Caps{RawCompletions: true, Logprobs: ollamaHasLogprobs(a.version), NativeTimings: true, JSONSchema: true,
		MaxSlots:         a.slots,
		CacheControl:     "none", // no per-request prompt-cache switch: the runner uses a nonce
		LogprobSemantics: "unknown"}
}

func (a *ollama) ParseFlags(string) (map[string]any, map[string]any) { return nil, nil }

// Load implements LoadReader from GET /api/ps. Ollama exposes no request counters or running-request gauge, only
// the loaded models' expires_at, which moves on every finished request. It is therefore returned as Stamp and used
// for idle detection only; foreign-traffic diffs stay "unavailable" (BENCHMARK_SPEC §6.6).
func (a *ollama) Load(ctx context.Context) (Load, error) {
	var ps struct {
		Models []struct {
			Name      string `json:"name"`
			ExpiresAt string `json:"expires_at"`
		} `json:"models"`
	}
	if err := a.getJSON(ctx, "/api/ps", &ps); err != nil {
		return Load{}, fmt.Errorf("%w: %v", ErrLoadUnavailable, err)
	}
	var parts []string
	for _, m := range ps.Models {
		parts = append(parts, m.ExpiresAt)
	}
	return Load{Stamp: strings.Join(parts, "|")}, nil
}

var _ LoadReader = (*ollama)(nil)

// ollamaDrafts reads from /api/show whether Ollama drafts with this model (server/routes.go, server/images.go in Ollama 74d2531): a
// model that comes with a draft model does, unless draft_num_predict is 0. Without one it needs draft_num_predict, and
// then drafts only if the model has built-in draft layers, which /api/show does not say (nil).
func ollamaDrafts(modelfile, parameters string) *bool {
	has, n := false, ""
	for _, l := range strings.Split(modelfile, "\n") {
		if f := strings.Fields(l); len(f) > 1 && strings.EqualFold(f[0], "DRAFT") {
			has = true
		}
	}
	for _, l := range strings.Split(parameters, "\n") {
		if f := strings.Fields(l); len(f) > 1 && f[0] == "draft_num_predict" {
			n = f[1]
		}
	}
	yes, no := true, false
	switch {
	case n == "0" || n == "" && !has:
		return &no
	case has:
		return &yes
	}
	return nil
}
