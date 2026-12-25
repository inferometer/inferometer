// Package prompt builds benchmark prompts with exact token targets (BENCHMARK_SPEC §5).
package prompt

import (
	"context"
	"fmt"
	"hash/fnv"
	"math"
	"sync"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/suite/corpus"
)

// SystemPrompt is the minimal system prompt used when chat must be used for perf tests.
const SystemPrompt = "You are a helpful assistant."

// Tolerance is the accepted relative error when hitting a token target via Tokenize.
const Tolerance = 0.01

// NonceLine formats the cache-busting first line of every perf prompt.
func NonceLine(runID string, item int) string { return fmt.Sprintf("[run %s item %d]", runID, item) }

// UseRaw reports whether perf prompts go to /v1/completions (SPEC §5).
func UseRaw(a adapters.Adapter) bool { return a.Capabilities().RawCompletions }

// Request wraps a built prompt into a GenRequest following the raw-vs-chat rule.
// Fixed decode length: MaxTokens plus MinTokens/IgnoreEOS (adapters apply what they support).
func Request(a adapters.Adapter, promptText string, maxTokens int) adapters.GenRequest {
	req := adapters.GenRequest{
		MaxTokens:   maxTokens,
		MinTokens:   maxTokens,
		IgnoreEOS:   true,
		Temperature: 0,
		TopK:        1,
		NoCache:     true,
		// Under ignore_eos a model may emit special tokens after EOS; engines that strip them stream empty chunks
		// that end t_last early. Adapters apply this only where the engine has the switch (vLLM, SGLang).
		KeepSpecialTokens: true,
	}
	if UseRaw(a) {
		req.Raw = true
		req.Prompt = promptText
	} else {
		req.Messages = []adapters.Message{
			{Role: "system", Content: SystemPrompt},
			{Role: "user", Content: promptText},
		}
	}
	return req
}

// DecodeRequest asks for a story in a chat, greedily. As a raw completion the same words make a model write the same sentence again and
// again, which a drafter guesses far too well; so does text that is forced past its natural end, so ignore_eos stays off.
func DecodeRequest(promptText string, maxTokens int) adapters.GenRequest {
	return adapters.GenRequest{
		Messages:  []adapters.Message{{Role: "user", Content: promptText}},
		MaxTokens: maxTokens, TopK: 1, NoCache: true, KeepSpecialTokens: true,
	}
}

type fit struct{ a, b float64 } // tokens = a + b*chars

// Builder builds prompts and caches per-(engine, kind) chars/token fits.
type Builder struct {
	mu    sync.Mutex
	fits  map[string]fit
	asked map[string]int  // how many prompts of a kind and length were built
	noTok map[string]bool // keys whose tokenize endpoint failed; use calibration instead
}

func New() *Builder { return &Builder{fits: map[string]fit{}} }

// seedFor picks the place in the corpus. It depends on the test and on how often it asked, not on the run, so every run reads the same texts.
func seedFor(kind string, target, n int) uint64 {
	h := fnv.New64a()
	fmt.Fprintf(h, "%s|%d|%d", kind, target, n)
	return h.Sum64()
}

// piece is what a prompt is made of: the nonce line, text from the corpus, and a fixed end.
type piece struct {
	nonce, kind, tail string
	seed              uint64
}

func (p piece) compose(nChars int) string {
	prefix := ""
	if p.nonce != "" {
		prefix = p.nonce + "\n"
	}
	if nChars <= len(prefix)+len(p.tail) {
		return prefix + p.tail
	}
	return prefix + corpus.SliceKind(p.kind, p.seed, nChars-len(prefix)-len(p.tail)) + p.tail
}

// Build returns a prompt of about targetTokens tokens starting with the nonce line.
// With Caps.Tokenize it binary-searches to within ±1% and actualTokens is the tokenizer count.
// Otherwise it calibrates chars/token with two max_tokens:1 probes and actualTokens is an
// estimate; callers must use the engine-reported usage.prompt_tokens for metrics.
func (b *Builder) Build(ctx context.Context, a adapters.Adapter, targetTokens int, nonce string, kind string) (string, int, error) {
	return b.BuildWithTail(ctx, a, targetTokens, nonce, kind, "")
}

// BuildWithTail is Build with a fixed text at the end, which counts towards the target.
func (b *Builder) BuildWithTail(ctx context.Context, a adapters.Adapter, targetTokens int, nonce, kind, tail string) (string, int, error) {
	if targetTokens <= 0 {
		return "", 0, fmt.Errorf("prompt: bad target %d", targetTokens)
	}
	if kind == "" {
		kind = corpus.KindProse
	}
	pc := piece{nonce: nonce, kind: kind, tail: tail, seed: seedFor(kind, targetTokens, b.count(kind, targetTokens))}
	key := a.Name() + "|" + kind
	if a.Capabilities().Tokenize && !b.tokenizeBroken(key) {
		p, n, err := b.buildTokenize(ctx, a, key, targetTokens, pc)
		if err == nil || ctx.Err() != nil {
			return p, n, err
		}
		// Fail soft: an advertised tokenize endpoint that errors (e.g. 404 on a llama.cpp look-alike)
		// falls back to calibration for the rest of the run.
		b.markTokenizeBroken(key)
	}
	f, err := b.calibrate(ctx, a, key, kind)
	if err != nil {
		return "", 0, err
	}
	n := int(math.Round((float64(targetTokens) - f.a) / f.b))
	if n < len(nonce)+2 {
		n = len(nonce) + 2
	}
	p := pc.compose(n)
	return p, int(math.Round(f.a + f.b*float64(len(p)))), nil
}

// count returns how many prompts of this kind and length were built before.
func (b *Builder) count(kind string, target int) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.asked == nil {
		b.asked = map[string]int{}
	}
	key := fmt.Sprintf("%s|%d", kind, target)
	n := b.asked[key]
	b.asked[key]++
	return n
}

func (b *Builder) tokenizeBroken(key string) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.noTok[key]
}

func (b *Builder) markTokenizeBroken(key string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.noTok == nil {
		b.noTok = map[string]bool{}
	}
	b.noTok[key] = true
}

func (b *Builder) getFit(key string) (fit, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	f, ok := b.fits[key]
	return f, ok
}
func (b *Builder) setFit(key string, f fit) {
	b.mu.Lock()
	b.fits[key] = f
	b.mu.Unlock()
}

// Observe refines the chars/token fit from a prompt the engine has just processed, so each longer prompt is sized
// from the previous one instead of from the short calibration probes. Engines with a tokenizer do not need it.
func (b *Builder) Observe(a adapters.Adapter, kind string, chars, tokens int) {
	key := a.Name() + "|" + kind
	if a.Capabilities().Tokenize && !b.tokenizeBroken(key) {
		return
	}
	if f, ok := b.getFit(key); ok && chars > 0 && float64(tokens) > f.a {
		b.setFit(key, fit{a: f.a, b: (float64(tokens) - f.a) / float64(chars)})
	}
}

func (b *Builder) buildTokenize(ctx context.Context, a adapters.Adapter, key string, target int, pc piece) (string, int, error) {
	f, ok := b.getFit(key)
	if !ok {
		f = fit{0, 0.25}
	}
	chars := int(math.Round((float64(target) - f.a) / f.b))
	if chars < 8 {
		chars = 8
	}
	lo, hi := 0, 0 // chars known below / above target (0 = unknown)
	bestP, bestN, bestErr := "", 0, math.MaxFloat64
	for iter := 0; iter < 24; iter++ {
		p := pc.compose(chars)
		n, ok, err := a.Tokenize(ctx, p)
		if err != nil {
			return "", 0, fmt.Errorf("prompt: tokenize: %w", err)
		}
		if !ok {
			return "", 0, fmt.Errorf("prompt: tokenize unsupported despite capability")
		}
		e := math.Abs(float64(n-target)) / float64(target)
		if e < bestErr {
			bestP, bestN, bestErr = p, n, e
		}
		if e <= Tolerance/2 || n == target {
			break
		}
		if n < target {
			lo = chars
		} else {
			hi = chars
		}
		var next int
		if n > 0 {
			next = int(math.Round(float64(chars) * float64(target) / float64(n)))
		}
		if lo > 0 && hi > 0 && (next <= lo || next >= hi) {
			next = (lo + hi) / 2
		}
		if next == chars || (lo > 0 && hi > 0 && hi-lo <= 1) {
			break
		}
		chars = next
	}
	if bestErr > Tolerance && target >= 100 {
		return bestP, bestN, fmt.Errorf("prompt: could not hit %d tokens within 1%% (got %d)", target, bestN)
	}
	if bestN > 0 {
		b.setFit(key, fit{0, float64(bestN) / float64(len(bestP))})
	}
	return bestP, bestN, nil
}

func (b *Builder) calibrate(ctx context.Context, a adapters.Adapter, key, kind string) (fit, error) {
	if f, ok := b.getFit(key); ok {
		return f, nil
	}
	probe := func(chars int) (int, error) {
		p := piece{nonce: "[calibration]", kind: kind, seed: 12345}.compose(chars)
		req := Request(a, p, 1)
		req.MinTokens, req.IgnoreEOS = 0, false
		res, err := a.Complete(ctx, req)
		if err != nil {
			return 0, fmt.Errorf("prompt: calibration probe: %w", err)
		}
		if res.PromptTokens <= 0 {
			return 0, fmt.Errorf("prompt: engine did not report prompt_tokens")
		}
		return res.PromptTokens, nil
	}
	c1, c2 := 1000, 4000
	t1, err := probe(c1)
	if err != nil {
		return fit{}, err
	}
	t2, err := probe(c2)
	if err != nil {
		return fit{}, err
	}
	f := fit{b: float64(t2-t1) / float64(c2-c1)}
	if f.b <= 0 {
		f.b = float64(t2) / float64(c2)
		f.a = 0
	} else {
		f.a = float64(t1) - f.b*float64(c1)
		if f.a < 0 {
			f.a = 0
		}
	}
	b.setFit(key, f)
	return f, nil
}

// CharsPerToken returns the cached fit slope inverse, or 0 when none has been measured.
func (b *Builder) CharsPerToken(a adapters.Adapter, kind string) float64 {
	if kind == "" {
		kind = corpus.KindProse
	}
	f, ok := b.getFit(a.Name() + "|" + kind)
	if !ok || f.b == 0 {
		return 0
	}
	return 1 / f.b
}
