package runner

import (
	"context"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

// simClock is a manually advanced clock; the fake adapter advances it by simulated durations.
type simClock struct {
	mu sync.Mutex
	t  time.Time
}

func newSimClock() *simClock { return &simClock{t: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)} }
func (c *simClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

// Sleep advances simulated time instead of blocking (runner.Sleeper).
func (c *simClock) Sleep(ctx context.Context, d time.Duration) error {
	c.AdvanceTo(c.Now().Add(d))
	return ctx.Err()
}

func (c *simClock) AdvanceTo(t time.Time) {
	c.mu.Lock()
	if t.After(c.t) {
		c.t = t
	}
	c.mu.Unlock()
}

// fakeAdapter simulates an engine: pp/tg speed at depth 0, hyperbolic depth decay per 16k tokens.
type fakeAdapter struct {
	clk      *simClock
	pp, tg   float64
	ppDecay  float64
	tgDecay  float64
	nctx     int
	slots    int
	tokenize bool
	raw      bool
	native   bool
	jsonOK   bool
	tools    bool
	latency  time.Duration
	// cacheControl mirrors adapters.Caps.CacheControl; default "toggle" so existing tests do not take the nonce fallback.
	cacheControl     string
	cacheDisableArgs []string
	cacheBuster      string

	// cached, when set, is the cached-token count the engine reports for a prompt of n tokens (nil = reports none).
	cached func(nPrompt int) *int
	// shortBy makes requests with MaxTokens > 1 generate this many tokens fewer (ignore_eos not honored).
	shortBy int
	// rendezvous makes the members of a concurrent group wait for each other (real time), like requests that
	// are all open on a real engine at once.
	rendezvous bool
	// serial makes the engine serve one request at a time (num_parallel=1): a request signals its first token
	// only once it holds the engine.
	serial   bool
	serialMu sync.Mutex
	// soloSeen counts requests that arrived marked SoloRequest, per phase-agnostic total.
	soloSeen int
	// empty makes Complete return a result with no text, usage or timings (a broken measurement).
	empty bool
	// answer, when set, writes the reply to the requests it knows (nil = the default text).
	answer func(r adapters.GenRequest) (*schema.CheckReply, error)
	// coldFor/coldSpeed model clock ramp: requests that start within coldFor of the first request run at
	// coldSpeed x the steady rate.
	coldFor   time.Duration
	coldSpeed float64
	coldFrom  time.Time
	// speed, when set, scales the rate for one request (call is 1-based).
	speed func(call, nPrompt int, r adapters.GenRequest) float64
	// failCall, when set, makes Complete return its error instead of a result (call is 1-based).
	failCall func(call int) error
	// failReq, when set, can fail a request based on its shape (prompt/max tokens) instead of call order.
	failReq func(adapters.GenRequest) error

	// engineInfo/modelInfo are returned by Probe when set (tests that need model evidence/hardware).
	engineInfo schema.EngineInfo
	modelInfo  schema.ModelInfo

	// Crash simulation for the staircase tests (suite 1.6).
	failPromptOver int // >0: a request with more prompt tokens fails like an OOM
	failConcOver   int // >0: a request in a group larger than this fails like an OOM
	concCalls      map[int]int
	promptCalls    map[int]int
	promptMax      int

	mu           sync.Mutex
	requests     int
	probes       int
	groups       map[time.Time]*rvGroup
	lastMessages []adapters.Message
	lastPrompt   string
}

type rvGroup struct {
	n  int
	ch chan struct{}
}

func (f *fakeAdapter) meet(start time.Time, conc int) {
	if !f.rendezvous || conc < 2 {
		return
	}
	f.mu.Lock()
	if f.groups == nil {
		f.groups = map[time.Time]*rvGroup{}
	}
	g := f.groups[start]
	if g == nil {
		g = &rvGroup{ch: make(chan struct{})}
		f.groups[start] = g
	}
	g.n++
	if g.n == conc {
		close(g.ch)
	}
	f.mu.Unlock()
	select {
	case <-g.ch:
	case <-time.After(2 * time.Second):
	}
}

const fakeCharsPerTok = 3.7

func fakeTokens(s string) int { return int(math.Ceil(float64(len(s)) / fakeCharsPerTok)) }

func (f *fakeAdapter) Name() string                                       { return "fake" }
func (f *fakeAdapter) Detect(context.Context) (int, error)                { return 100, nil }
func (f *fakeAdapter) ParseFlags(string) (map[string]any, map[string]any) { return nil, nil }
func (f *fakeAdapter) Capabilities() adapters.Caps {
	cc := f.cacheControl
	if cc == "" {
		cc = "toggle"
	}
	return adapters.Caps{Tokenize: f.tokenize, RawCompletions: f.raw, NativeTimings: f.native, MaxSlots: f.slots, JSONSchema: f.jsonOK,
		Tools: f.tools, CacheControl: cc, CacheDisableArgs: f.cacheDisableArgs, CacheBuster: f.cacheBuster}
}
func (f *fakeAdapter) Probe(context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	f.probes++
	ei := schema.EngineInfo{Name: "fake", NCtx: f.nctx, Slots: f.slots}
	if f.engineInfo.Name != "" {
		ei = f.engineInfo
		if ei.NCtx == 0 {
			ei.NCtx = f.nctx
		}
		if ei.Slots == 0 {
			ei.Slots = f.slots
		}
	}
	return ei, f.modelInfo, nil
}
func (f *fakeAdapter) Tokenize(_ context.Context, t string) (int, bool, error) {
	if !f.tokenize {
		return 0, false, nil
	}
	return fakeTokens(t), true, nil
}

// promptText is everything a request makes the model read, as a raw completion or a chat.
func promptText(r adapters.GenRequest) string {
	text := r.Prompt
	for _, m := range r.Messages {
		text += m.Content
	}
	return text
}

func (f *fakeAdapter) Complete(ctx context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	txt := r.Prompt
	over := 0
	for _, m := range r.Messages {
		txt += m.Content
		over += 6
	}
	nPrompt := fakeTokens(txt) + over
	if f.nctx > 0 && nPrompt+r.MaxTokens > f.nctx {
		return adapters.GenResult{}, fmt.Errorf("context overflow: %d", nPrompt+r.MaxTokens)
	}
	f.mu.Lock()
	f.requests++
	call := f.requests
	f.lastMessages = append([]adapters.Message(nil), r.Messages...)
	f.lastPrompt = r.Prompt
	if f.promptCalls == nil {
		f.promptCalls = map[int]int{}
		f.concCalls = map[int]int{}
	}
	f.promptCalls[nPrompt]++
	if nPrompt > f.promptMax {
		f.promptMax = nPrompt
	}
	f.mu.Unlock()
	if f.failReq != nil {
		if err := f.failReq(r); err != nil {
			return adapters.GenResult{}, err
		}
	}
	var a *schema.CheckReply
	if f.answer != nil {
		var err error
		if a, err = f.answer(r); err != nil {
			return adapters.GenResult{}, err
		}
	}
	if f.failCall != nil {
		if err := f.failCall(call); err != nil {
			return adapters.GenResult{}, err
		}
	}
	if f.failPromptOver > 0 && nPrompt > f.failPromptOver {
		return adapters.GenResult{}, fmt.Errorf("CUDA error: out of memory at %d prompt tokens", nPrompt)
	}

	start, conc, ok := SimFromContext(ctx)
	if !ok {
		start, conc = f.clk.Now(), 1
	}
	f.mu.Lock()
	if f.concCalls == nil {
		f.concCalls = map[int]int{}
	}
	f.concCalls[conc]++
	f.mu.Unlock()
	if f.failConcOver > 0 && conc > f.failConcOver {
		return adapters.GenResult{}, fmt.Errorf("CUDA error: out of memory at concurrency %d", conc)
	}
	if f.empty {
		return adapters.GenResult{T0: start, TFirst: start, TLast: start}, nil
	}
	if r.SoloRequest {
		f.mu.Lock()
		f.soloSeen++
		f.mu.Unlock()
	}
	if f.serial {
		f.serialMu.Lock()
		// the engine takes the next request only a moment after this one's last byte reaches the client
		defer time.AfterFunc(20*time.Millisecond, f.serialMu.Unlock)
	}
	f.meet(start, conc)
	if r.OnFirstToken != nil {
		r.OnFirstToken()
	}
	f.meet(start.Add(time.Nanosecond), conc) // every stream is being served before any finishes
	d := float64(nPrompt)
	ppEff := f.pp / (1 + f.ppDecay*(d/2)/16384)
	tgEff := f.tg / (1 + f.tgDecay*d/16384) / math.Pow(float64(conc), 0.5)
	factor := 1.0
	if f.speed != nil {
		factor = f.speed(call, nPrompt, r)
	}
	if f.coldFor > 0 && f.coldSpeed > 0 {
		f.mu.Lock()
		if f.coldFrom.IsZero() {
			f.coldFrom = start
		}
		cold := start.Sub(f.coldFrom) < f.coldFor
		f.mu.Unlock()
		if cold {
			factor *= f.coldSpeed
		}
	}
	if factor != 1 {
		ppEff *= factor
		tgEff *= factor
	}
	prefill := float64(conc) * d / ppEff
	ttft := f.latency + time.Duration(prefill*float64(time.Second))
	n := r.MaxTokens
	if n < 1 {
		n = 1
	}
	if a != nil {
		n = 1 + fakeTokens(a.Text)
		for _, c := range a.Calls {
			n += fakeTokens(c.Name + c.Arguments)
		}
	}
	if f.shortBy > 0 && n > 1 {
		n = max(1, n-f.shortBy)
	}
	res := adapters.GenResult{PromptTokens: nPrompt, CompletionTokens: n, FinishReason: "length", Text: "ok"}
	if f.cached != nil {
		res.CachedTokens = f.cached(nPrompt)
	}
	res.T0 = start
	res.TFirst = start.Add(ttft)
	gap := time.Duration(float64(time.Second) / tgEff)
	for i := 0; i < n; i++ {
		res.Chunks = append(res.Chunks, adapters.ChunkMark{At: res.TFirst.Add(time.Duration(i) * gap), Tokens: 1})
	}
	res.TLast = res.Chunks[n-1].At
	if f.native {
		res.Native = &adapters.NativeTimings{PromptTokens: nPrompt, GenTokens: n, PPTokPerSec: ppEff, TGTokPerSec: tgEff}
	}
	if a != nil {
		res.Text, res.FinishReason = a.Text, "stop"
		if a.Cut {
			res.FinishReason = "length"
		}
		for i, c := range a.Calls {
			res.ToolCalls = append(res.ToolCalls, adapters.ToolCall{ID: fmt.Sprintf("call_%d_%d", call, i), Type: "function",
				Function: adapters.ToolFunction{Name: c.Name, Arguments: c.Arguments}})
		}
	}
	f.clk.AdvanceTo(res.TLast)
	return res, nil
}

var _ adapters.Adapter = (*fakeAdapter)(nil)

func newFake(pp, tg float64, nctx, slots int) (*fakeAdapter, *simClock) {
	c := newSimClock()
	return &fakeAdapter{clk: c, pp: pp, tg: tg, ppDecay: 0.4, tgDecay: 0.3, nctx: nctx, slots: slots,
		tokenize: true, raw: true, latency: 50 * time.Millisecond}, c
}

func (f *fakeAdapter) callsAtConc(c int) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.concCalls[c]
}

func (f *fakeAdapter) callsAtPrompt(n int) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.promptCalls[n]
}

func (f *fakeAdapter) maxPrompt() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.promptMax
}
