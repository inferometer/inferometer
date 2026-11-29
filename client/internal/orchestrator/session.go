package orchestrator

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/schema"
)

// Launched describes a ready engine handed to the work callback.
type Launched struct {
	Endpoint string   // http://127.0.0.1:port
	PID      int32    // the launched engine process (0 if unknown)
	Cmdline  string   // the expanded launch command (may contain paths; sanitize before storing)
	Argv     []string // the argv that was executed (may contain paths; scrub before storing)
	// Env is the engine's launch environment as KEY=VALUE entries (manifest env expanded), for audit and
	// for limits that are configured only by environment (e.g. OLLAMA_NUM_PARALLEL).
	Env []string
	// Model is the served model id the benchmark must request, set when the engine's setup step created one (Ollama). Empty =
	// the engine serves whatever it was launched with and the adapter's default applies.
	Model string
}

// Session drives one engine configuration through install -> launch -> ready -> work -> stop.
type Session struct {
	Installer *Installer
	Model     string // model path
	Ctx       int    // context size passed to every engine
	GPUVendor string
	Cooldown  time.Duration // after stop (spec: 20 s)
	Log       io.Writer     // progress messages (may be nil)
	// ReadyInterval overrides the readiness poll interval (tests).
	ReadyInterval time.Duration
	// StopGrace overrides the SIGTERM->SIGKILL grace (tests).
	StopGrace time.Duration
	// Sleep is replaceable in tests; default honors ctx.
	Sleep func(ctx context.Context, d time.Duration)
	// LaunchExtra, when set, returns launch arguments the client must add to this engine's command
	// (required profile flags and cache-disable flags). The manifest template stays verbatim; the
	// extra args are appended to the actual argv and therefore appear in engine.launch_cmd_raw and
	// provenance.launch_argv.
	LaunchExtra func(*manifest.Engine) []string
}

// launchArgs returns the variant args plus the engine's client-required args.
func (s *Session) launchArgs(e *manifest.Engine, v Variant) string {
	extra := strings.TrimSpace(v.Args)
	if s.LaunchExtra == nil {
		return extra
	}
	if add := s.LaunchExtra(e); len(add) > 0 {
		if extra != "" {
			extra += " "
		}
		extra += strings.Join(add, " ")
	}
	return extra
}

func (s *Session) logf(format string, a ...any) {
	if s.Log != nil {
		fmt.Fprintf(s.Log, format+"\n", a...)
	}
}

func (s *Session) sleep(ctx context.Context, d time.Duration) {
	if d <= 0 {
		return
	}
	if s.Sleep != nil {
		s.Sleep(ctx, d)
		return
	}
	select {
	case <-ctx.Done():
	case <-time.After(d):
	}
}

// Run installs (cached) and launches e with the variant, calls work(endpoint) once ready, stops the
// engine and cools down. It returns a non-nil Failure when the engine could not be benchmarked; the
// error is non-nil only for cancellation. work's error is classified as a StageRun failure.
func (s *Session) Run(ctx context.Context, e *manifest.Engine, v Variant, work func(ctx context.Context, l Launched) error) (*schema.Failure, error) {
	s.logf("[%s] installing", e.ID)
	inst, err := s.Installer.Install(ctx, e)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return InstallFailure(err), nil
	}
	store, _ := s.Installer.StoreDir(e)
	if store != "" && (e.Setup != nil || len(e.Env) > 0) {
		_ = os.MkdirAll(store, 0o755)
	}
	port, err := FreePort()
	if err != nil {
		return Classify(StageLoad, false, err.Error()), nil
	}
	s.logf("[%s] launching on port %d %s", e.ID, port, v.Label)
	extra := s.launchArgs(e, v)
	proc, err := LaunchEngine(inst, LaunchParams{Model: s.Model, Port: port, Ctx: s.Ctx, ExtraArgs: extra, GPUVendor: s.GPUVendor, Store: store})
	if err != nil {
		return Classify(StageLoad, false, err.Error()), nil
	}
	if s.StopGrace > 0 {
		proc.StopGrace = s.StopGrace
	}
	var cleanup func(context.Context) error // deletes what the setup step created, while the engine still runs
	defer func() {
		cleanupFailed := false
		if cleanup != nil {
			cctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), cleanupTimeout)
			if err := cleanup(cctx); err != nil {
				cleanupFailed = true
				s.logf("[%s] cleanup of the imported model failed: %v", e.ID, err)
			}
			cancel()
		}
		proc.Stop()
		if cleanupFailed && store != "" { // the store is private to us: drop whatever the API could not delete
			_ = os.RemoveAll(store)
		}
		s.logf("[%s] stopped; cooling down %s", e.ID, s.Cooldown)
		s.sleep(ctx, s.Cooldown)
	}()
	endpoint := fmt.Sprintf("http://127.0.0.1:%d", port)
	if err := WaitReady(ctx, proc, endpoint, e.Ready, s.ReadyInterval); err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if errors.Is(err, ErrExitedEarly) {
			<-proc.Done()
		}
		return Classify(StageLoad, errors.Is(err, ErrReadyTimeout), proc.Log.String(), s.Model), nil
	}
	served := ""
	if e.Setup != nil {
		res, err := s.runSetup(ctx, e, endpoint)
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			if e.Setup.Kind != manifest.SetupOllamaImport {
				return InstallFailure(err), nil
			}
			// the server's message goes last so the log tail keeps it; the classifier reads the whole text
			return Classify(StageLoad, false, proc.Log.String()+"\n"+err.Error(), s.Model), nil
		}
		served, cleanup = res.Model, res.Cleanup
		s.logf("[%s] serving model %s", e.ID, served)
	}
	params := LaunchParams{Model: s.Model, Port: port, Ctx: s.Ctx, ExtraArgs: extra, GPUVendor: s.GPUVendor, Store: store}
	argv, _ := BuildCommand(inst, params)
	if err := work(ctx, Launched{Endpoint: endpoint, PID: proc.PID(), Cmdline: strings.Join(argv, " "), Argv: argv,
		Env: BuildEnv(inst, params), Model: served}); err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if proc.Exited() {
			return Classify(StageRun, false, proc.Log.String(), s.Model), nil
		}
		return Classify(StageRun, false, proc.Log.String()+"\n"+err.Error(), s.Model), nil
	}
	return nil, nil
}
