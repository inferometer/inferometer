package runner

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/prompt"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/passages"
)

// TelemetrySampler is wired by the command layer to the telemetry package.
type TelemetrySampler interface {
	SetPhase(id string)
	SetTokens(phase string, n int)
}

// Event is a progress notification (printed as a live line by the CLI).
type Event struct {
	Kind    string // "start" | "item" | "end" | "note" | "warn"
	Phase   string
	Name    string
	Msg     string
	Done    int
	Total   int
	Elapsed time.Duration // since run start
	Budget  time.Duration // phase budget (incl. rollover)
	// Left is the predicted time to the end of the run; LeftKnown is false until the speeds are measured.
	Left      time.Duration
	LeftKnown bool
	// Step is the predicted length of the single long step that starts now; 0 = no long step.
	Step time.Duration
}

// Phase is a pluggable benchmark phase. P1/P5/P6/P7/P8 are supplied by other packages.
type Phase interface {
	ID() string
	Run(ctx context.Context, env *Env) error
}

// Preparer is implemented by phases that have to try something before their length can be predicted. Prepare runs once, right after P3
// and before the time left is announced.
type Preparer interface {
	Prepare(ctx context.Context, env *Env)
}

// Trial is what a few short questions showed about this model and engine.
type Trial struct {
	Way   string // how to ask the model: schema.Way*
	Block string // the empty thinking block that an opened reply starts with; "" = none
	// Latency is the usual time of one short question while Together of them run at once, at least the time limit when most of them ran into it;
	// 0 = no question was answered.
	Latency  time.Duration
	Together int
	// Thinking is how many tokens one short reply in a normal chat takes when the model thinks although the request says no; 0 = it does not.
	Thinking int
	// InText: the engine leaves that thinking in the text of the reply, and its opening tag is in the prompt, so only the closing tag shows it.
	InText bool
	// PP and TG are rough speeds of one request in tokens per second, for when the speed tests were left out; 0 = not known.
	PP, TG float64
}

// Env is the shared state handed to phases.
type Env struct {
	Adapter  adapters.Adapter
	Prompts  *prompt.Builder
	Clock    Clock
	Run      *schema.Run
	RunID    string
	Planner  *Planner
	Profile  ProfileDef
	Progress func(Event)
	Tele     TelemetrySampler
	// Loader reads the engine's load counters (nil = the engine exposes none: points are stored with
	// contamination_check "unavailable"). Set by the runner from the adapter.
	Loader adapters.LoadReader
	// GPUCheck counts other GPU compute processes (BENCHMARK_SPEC §2.1); nil = not checked.
	GPUCheck func(ctx context.Context, hw *schema.Hardware, when string)

	NCtx, Slots, ModelMax int
	// Sweep restrictions (suite 1.6); zero/empty = profile default.
	MaxConcurrency int
	Concurrency    []int
	MaxContext     int
	Depths         []int
	// AllowOvercommit skips the conservative VRAM fit gate for deep/concurrency tests. The engine may
	// spill to system RAM or be OOM-killed; the caller records the failure if it dies.
	AllowOvercommit bool
	// NoTimeLimit runs the quick questions and the long tasks however long they are predicted to take. It lifts no other limit.
	NoTimeLimit bool
	// ContextHint names the way to give this engine a context of `want` tokens (nil = no advice).
	ContextHint func(nctx, slots, want int) string

	// UploadBy is when the server's upload challenge expires (zero = no challenge). The depth sweep stops in time.
	UploadBy time.Time
	// DepthSwitch ends only the depth sweep when the user asks for it (nil = not possible).
	DepthSwitch *DepthSwitch

	// Trial is what the trial questions showed (phase P7); nil = not asked yet.
	Trial *Trial

	later    []Phase              // phases after the current one
	left     func() time.Duration // predicted rest of the current phase (nil = none)
	step     time.Duration        // predicted length of the step the next event announces
	repStart func(rep int)        // called before each repetition of a perf item
	sweepEnd error                // why the depth sweep must end after the current depth

	busy   *busyAdapter
	engine adapters.Adapter // the adapter itself, for questions that are not requests

	phase string
	seq   atomic.Int64

	// The adapter's cache capabilities are fixed for a run, so decide the fallback once and before any
	// fan-out. Send is called concurrently (e.g. P3 concurrency streams); writing Run.CacheBuster from
	// each request is a data race. sync.Once also keeps directly-constructed Envs (tests, single calls)
	// correct without a separate setup step.
	cacheOnce     sync.Once
	nonceFallback bool
}

// initCachePolicy computes the no-cache fallback once for this run and records it on the run document.
// Call it before fan-out; Send calls it too so an Env used without the full runner is still safe.
func (e *Env) initCachePolicy() {
	e.cacheOnce.Do(func() {
		caps := e.Adapter.Capabilities()
		e.nonceFallback = caps.CacheControl == cacheControlNone || caps.CacheControl == "" ||
			(caps.CacheControl == cacheControlLaunch && caps.CacheBuster == cacheBusterNonce)
		if e.nonceFallback && e.Run != nil {
			e.Run.CacheBuster = cacheBusterNonce
		}
	})
}

func (e *Env) replyOpener() adapters.ReplyOpener {
	engine := e.engine
	if engine == nil {
		engine = e.Adapter
	}
	if o, ok := engine.(adapters.ReplyOpener); ok && o.CanOpenReply() {
		return o
	}
	return nil
}

// CanOpenReply reports whether OpenReply works with this engine.
func (e *Env) CanOpenReply() bool { return e.replyOpener() != nil }

// OpenReply changes a chat request into one with thinking off and the reply already opened (adapters.ReplyOpener).
func (e *Env) OpenReply(ctx context.Context, req *adapters.GenRequest, block string) error {
	o := e.replyOpener()
	if o == nil {
		return errors.New("this engine cannot open a reply")
	}
	return o.OpenReply(ctx, req, e.noEffort(), block)
}

// ThinkingBlock returns the empty thinking block that the model's chat template shows; "" = none seen.
func (e *Env) ThinkingBlock(ctx context.Context, messages []adapters.Message) string {
	if o := e.replyOpener(); o != nil {
		return o.ThinkingBlock(ctx, messages, e.noEffort())
	}
	return ""
}

// noEffort is the chat template's word for no thinking.
func (e *Env) noEffort() string {
	if effort := adapters.ThinkingEffortForModel(e.Run.Model); effort != "" {
		return effort
	}
	return "none"
}

// CurrentPhase is the id of the running phase.
func (e *Env) CurrentPhase() string { return e.phase }

// NextNonce returns a fresh `[run <uuid> item <n>]` line.
func (e *Env) NextNonce() string { return prompt.NonceLine(e.RunID, int(e.seq.Add(1))) }

// Emit reports progress.
func (e *Env) Emit(kind, name, msg string, done, total int) {
	if e.Progress == nil {
		return
	}
	ev := Event{Kind: kind, Phase: e.phase, Name: name, Msg: msg, Done: done, Total: total,
		Elapsed: e.Planner.Elapsed(), Budget: e.Planner.PhaseBudget(), Step: e.step}
	ev.Left, ev.LeftKnown = e.TimeLeft()
	e.Progress(ev)
}

// BuildPrompt builds a prompt of ~tokens with a fresh nonce; also returns the estimated token count.
func (e *Env) BuildPrompt(ctx context.Context, tokens int, kind string) (string, int, error) {
	return e.Prompts.Build(ctx, e.Adapter, tokens, e.NextNonce(), kind)
}

// BuildDecodePrompt builds a prompt of ~tokens that ends in passage n.
func (e *Env) BuildDecodePrompt(ctx context.Context, tokens, n int) (string, int, error) {
	return e.Prompts.BuildWithTail(ctx, e.Adapter, tokens, e.NextNonce(), "prose", "\n\n"+passages.Text(n))
}

// Generate builds a prompt of promptTokens, requests gen tokens and returns the raw result.
func (e *Env) Generate(ctx context.Context, promptTokens, gen int) (adapters.GenResult, int, error) {
	text, est, err := e.BuildPrompt(ctx, promptTokens, "prose")
	if err != nil {
		return adapters.GenResult{}, 0, err
	}
	return e.Send(ctx, text, est, gen)
}

// Cache-control values (BENCHMARK_SPEC §5). "none" needs the nonce fallback; "launch" engines may also
// declare cache_buster: nonce when the launch flag is necessary but not sufficient.
const (
	cacheControlNone   = "none"
	cacheControlLaunch = "launch"
	cacheBusterNonce   = "nonce"
)

// CacheBusterNonce is recorded in the run when the harness had to make prompts uncacheable by construction.
const CacheBusterNonce = cacheBusterNonce

// Send issues a built prompt as a fixed-length generation.
func (e *Env) Send(ctx context.Context, text string, est, gen int) (adapters.GenResult, int, error) {
	res, err := e.sendUncached(ctx, prompt.Request(e.Adapter, text, gen))
	return res, est, err
}

// sendUncached sends one speed request whose prompt must not come from a cache (BENCHMARK_SPEC §5).
func (e *Env) sendUncached(ctx context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	req.NoCache = true
	req.CacheSalt = fmt.Sprintf("%s-%d", e.RunID, e.seq.Add(1)) // unique per request: prefix caches must miss (SPEC §5)
	e.initCachePolicy()
	if e.nonceFallback {
		// The engine has no per-request cache switch, or its launch flag is necessary but not sufficient
		// (RustingStrata still reuses the previous request's prefix). The prompt already starts with a fresh
		// nonce for raw completions; for chat, a shared system prompt would still be a cacheable prefix, so put
		// a fresh nonce at the very start of the system turn. The run-level flag was recorded once by
		// initCachePolicy, before any fan-out.
		if !req.Raw {
			nonce := e.NextNonce()
			if len(req.Messages) > 0 && req.Messages[0].Role == "system" {
				req.Messages[0].Content = nonce + "\n" + req.Messages[0].Content
			} else {
				req.Messages = append([]adapters.Message{{Role: "system", Content: nonce}}, req.Messages...)
			}
		}
	}
	var fl *flight
	if p, ok := ctx.Value(peakKey{}).(*peakTracker); ok {
		fl = &flight{p: p}
		req.OnFirstToken = fl.start
	}
	res, err := e.Adapter.Complete(ctx, req)
	if fl != nil {
		if err == nil {
			fl.start() // engines that never signalled a first chunk: served by the time the reply is complete
		}
		fl.finish()
	}
	if err != nil {
		return res, err
	}
	if e.Tele != nil {
		e.Tele.SetTokens(e.phase, completionTokens(res))
	}
	return res, nil
}

// sleep waits d on the run clock's time base.
func (e *Env) sleep(ctx context.Context, d time.Duration) error {
	if s, ok := e.Clock.(Sleeper); ok {
		return s.Sleep(ctx, d)
	}
	return sleepReal(ctx, d)
}

// SkipTests records skips (Skip entries + placeholder results) for the given result ids of kind.
func (e *Env) SkipTests(kind string, it Item, reason string) {
	r := reason
	for _, t := range it.Tests {
		e.Run.Skips = append(e.Run.Skips, schema.Skip{Test: t, Reason: reason})
	}
	switch kind {
	case "conc":
		e.Run.Concurrency = append(e.Run.Concurrency, schema.ConcurrencyResult{C: it.Conc, Skipped: &r})
	case "scenario":
		e.skipCheck(it, reason)
	default:
		for _, t := range it.Tests {
			e.Run.Perf = append(e.Run.Perf, schema.PerfResult{
				Test: t, Depth: it.Depth, Reps: []schema.Rep{}, TimingSource: "client", Skipped: &r})
		}
	}
}

// skipPhase records the tests of a phase that does not run because the cap was reached (BENCHMARK_SPEC §10 step 6).
func (e *Env) skipPhase(id string) {
	switch id {
	case P4:
		for _, it := range e.concItems() {
			e.SkipTests("conc", it, schema.SkipBudget)
			e.Run.ConcurrencyPlan = append(e.Run.ConcurrencyPlan, schema.ConcurrencyPlan{C: it.Conc,
				Decision: schema.PlanSkip, Reason: schema.SkipBudget, Detail: "time cap reached"})
		}
	case P5:
		for _, it := range scenarioItems(e) {
			e.SkipTests("scenario", it, schema.SkipBudget)
		}
	}
}

// ErrNeedCalibration etc. are not needed; keep errors descriptive.
func wrap(what string, err error) error { return fmt.Errorf("%s: %w", what, err) }
