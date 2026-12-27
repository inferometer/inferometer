package runner

import (
	"context"
	"errors"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/prompt"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/drafting"
)

// StubPhase is a no-op placeholder (P1, P6, P7 until the command layer wires the suite phases).
type StubPhase struct{ Phase string }

func (s StubPhase) ID() string                    { return s.Phase }
func (StubPhase) Run(context.Context, *Env) error { return nil }

// Config configures a Runner.
type Config struct {
	Adapter adapters.Adapter
	Profile schema.Profile
	Mode    schema.Mode
	Clock   Clock // nil = real clock
	RunID   string
	Client  schema.ClientInfo
	// Challenge (optional) is the server challenge this run is bound to; its seed selects seeded task and canary items.
	Challenge *schema.Challenge
	Hardware  schema.Hardware
	Engine    schema.EngineInfo // pre-filled launch cmd / flags (optional)
	Model     schema.ModelInfo  // pre-filled UserConfirmed (optional)
	Phases    map[string]Phase  // overrides/additions keyed by phase id (P1, P5, P6, P7, P8, ...)
	Progress  func(Event)
	Tele      TelemetrySampler
	Prompts   *prompt.Builder
	// GPUCheck counts other GPU compute processes before P2 and before P6 (BENCHMARK_SPEC §2.1). nil = skipped
	// (remote engine, tests).
	GPUCheck func(ctx context.Context, hw *schema.Hardware, when string)
	// PCIeRefresh re-samples each GPU's live PCIe link after every phase and merges the highest observed gen/width
	// into Hardware (BENCHMARK_SPEC §2.1). Optional: nil when the engine is remote, in tests, or unsupported.
	PCIeRefresh func(ctx context.Context, hw *schema.Hardware)
	// Sweep restrictions (suite 1.6). Zero/empty means the profile default.
	MaxConcurrency int   // cap the concurrency sweep at this level
	Concurrency    []int // explicit concurrency levels
	MaxContext     int   // cap the deepest context tested, tokens
	Depths         []int // explicit deep-context levels; 0 is the base marker and is ignored here
	// AllowOvercommit runs deep/concurrency tests even when the VRAM estimate says they will spill.
	AllowOvercommit bool
	// NoTimeLimit runs the quick questions and the long tasks however long they are predicted to take.
	NoTimeLimit bool
	// ContextHint names the way to give the running engine a context of `want` tokens (optional).
	ContextHint func(nctx, slots, want int) string
	// UploadBy is when the challenge expires: the depth sweep stops in time to upload before it. Zero = no limit.
	UploadBy time.Time
	// DepthSwitch lets the caller end only the depth sweep (optional).
	DepthSwitch *DepthSwitch
}

// Runner executes a profile.
type Runner struct{ cfg Config }

func New(cfg Config) *Runner {
	if cfg.Clock == nil {
		cfg.Clock = RealClock
	}
	if cfg.Prompts == nil {
		cfg.Prompts = prompt.New()
	}
	if cfg.Profile == "" {
		cfg.Profile = schema.ProfileStandard
	}
	if cfg.Mode == "" {
		cfg.Mode = schema.ModeRun
	}
	if cfg.RunID == "" {
		cfg.RunID = "local"
	}
	return &Runner{cfg}
}

func (r *Runner) phaseFor(id string) Phase {
	if p, ok := r.cfg.Phases[id]; ok && p != nil {
		return p
	}
	switch id {
	case P0:
		return DetectPhase{}
	case P2:
		return WarmupPhase{}
	case P3:
		return PerfPhase{}
	case P3b:
		return DepthPhase{}
	case P3c:
		return TextSpeedPhase{}
	case P7b:
		return SuspectPhase{}
	case P4:
		return ConcPhase{}
	case P5:
		return ScenarioPhase{}
	}
	return StubPhase{id}
}

// Run executes all enabled phases and returns the (possibly partial) run document.
// The returned *schema.Run is always non-nil; err reports why it is incomplete, if it is.
func (r *Runner) Run(ctx context.Context) (*schema.Run, error) {
	c := r.cfg
	def := Profiles(c.Profile)
	start := c.Clock.Now()
	run := &schema.Run{
		SchemaVersion: schema.SchemaVersion, SuiteVersion: schema.SuiteVersion,
		Client: c.Client, Challenge: c.Challenge, Mode: c.Mode, Profile: def.Name, StartedAt: start,
		Hardware: c.Hardware, Engine: c.Engine, Model: c.Model,
		Perf: []schema.PerfResult{}, Concurrency: []schema.ConcurrencyResult{},
		Scenarios: []schema.ScenarioResult{}, Skips: []schema.Skip{}, Complete: true,
	}
	if run.Hardware.DetectionWarnings == nil {
		run.Hardware.DetectionWarnings = []string{}
	}
	busy := &busyAdapter{Adapter: c.Adapter}
	// P-09: thinking is an adapter-level policy, so it applies to every phase's requests (including
	// retries) without each phase having to know which profile is running. It also makes the benchmark's
	// thinking-off default explicit for every other profile.
	bench := thinkingAdapter{Adapter: busy, reasoning: def.Name == schema.ProfileReasoning, maxTokens: def.MaxGenTokens, effort: adapters.ThinkingEffortForModel(c.Model)}
	env := &Env{
		Adapter: bench, Prompts: c.Prompts, Clock: c.Clock, Run: run, RunID: c.RunID,
		Planner: NewPlanner(c.Clock, def), Profile: def, Progress: c.Progress, Tele: c.Tele,
		GPUCheck: c.GPUCheck, busy: busy, engine: c.Adapter,
		MaxConcurrency: c.MaxConcurrency, Concurrency: c.Concurrency,
		MaxContext: c.MaxContext, Depths: c.Depths, AllowOvercommit: c.AllowOvercommit, NoTimeLimit: c.NoTimeLimit,
		ContextHint: c.ContextHint, UploadBy: c.UploadBy, DepthSwitch: c.DepthSwitch,
	}
	// Hold the risky tail's nominal budget back so earlier phases cannot consume the whole cap.
	var tail time.Duration
	for _, id := range def.Phases {
		if id == P3b || id == P4 {
			tail += def.Budgets[id]
		}
	}
	env.Planner.ReserveTail(tail)
	env.Loader = adapters.LoaderFor(c.Adapter) // nil when the engine has no counters: no idle wait, no contamination diff
	env.initCachePolicy()                      // record the fallback once, before any phase can fan out requests
	var runErr error
	capped := false
loop:
	for i, id := range def.Phases {
		// Past the cap only work with its own time still runs: kinds of text, the depth sweep and the untimed accuracy phases.
		if capped && id != P3b && id != P3c && id != P7b && !untimed(id) {
			env.skipPhase(id)
			continue
		}
		ph := r.phaseFor(id)
		env.phase, env.left, env.later = id, nil, nil
		if est, ok := ph.(Estimator); ok { // until the phase reports its own progress
			env.left = func() time.Duration {
				if pe, known := est.Estimate(env); known {
					return pe.Time
				}
				return -1
			}
		}
		for _, l := range def.Phases[i+1:] {
			if !capped {
				env.later = append(env.later, r.phaseFor(l))
			}
		}
		busy.sequential.Store(id == P3 || id == P3b || id == P3c || id == P7b) // engine-global counters may be attributed to a request only here (§5)
		env.Planner.BeginPhase(id)
		if c.Tele != nil {
			c.Tele.SetPhase(id)
		}
		if (id == P2 || id == P6) && env.GPUCheck != nil {
			env.GPUCheck(ctx, &run.Hardware, "before "+id)
		}
		env.Emit("start", phaseNames[id], "", 0, 0)
		err := ph.Run(ctx, env)
		env.left = nil
		env.Emit("end", phaseNames[id], errString(err), 0, 0)
		env.Planner.EndPhase()
		env.settleDrafting(ctx, id == P3) // P3 wrote enough text for an engine's own draft counters to move
		// The GPU link can take its active generation only while work is running; after every phase the link has
		// been in use (P1 microbench, P2 warmup, P3 perf, ...), so refresh now that the engine is warm.
		if r.cfg.PCIeRefresh != nil && ctx.Err() == nil {
			r.cfg.PCIeRefresh(ctx, &run.Hardware)
		}
		switch {
		case err == nil:
		case errors.Is(err, ErrCap):
			// A machine too slow for the cap still gets the depth sweep and the accuracy phases (SPEC §10 step 5).
			run.Complete, runErr, capped = false, err, true
			continue
		case ctx.Err() != nil:
			run.Complete, runErr = false, ctx.Err()
			run.Failure = &schema.Failure{Class: schema.FailTimeout, LogTail: err.Error()}
			break loop
		case id == P0 || id == P2 || errors.Is(err, ErrEngineDead):
			run.Complete, runErr = false, err
			run.Failure = &schema.Failure{Class: schema.FailCrash, LogTail: err.Error()}
			break loop
		default: // fail soft: later phases still run
			run.Complete = false
			run.Hardware.DetectionWarnings = append(run.Hardware.DetectionWarnings, id+": "+err.Error())
		}
		if id == P3 {
			env.prepareLater(ctx)
			env.announceTime()
		}
	}
	env.settleDrafting(ctx, true)
	drafting.SettleRun(run)
	// A soft phase failure leaves Complete=false but keeps the run uploadable. Return ErrPartial so callers
	// (compare's failure classifier) see that something failed, while the upload path treats it as non-fatal.
	if !run.Complete && runErr == nil {
		runErr = ErrPartial
	}
	run.DurationS = c.Clock.Now().Sub(start).Seconds()
	b := busy.Busy().Seconds()
	run.EngineBusyS = &b
	return run, runErr
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}
