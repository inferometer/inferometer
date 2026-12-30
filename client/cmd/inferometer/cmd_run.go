package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/google/uuid"
	"github.com/spf13/cobra"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/benchinfo"
	"github.com/inferometer/inferometer/client/internal/buildinfo"
	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/client/internal/install"
	"github.com/inferometer/inferometer/client/internal/locality"
	"github.com/inferometer/inferometer/client/internal/maker"
	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/client/internal/model/precision"
	"github.com/inferometer/inferometer/client/internal/modelsize"
	"github.com/inferometer/inferometer/client/internal/orchestrator"
	"github.com/inferometer/inferometer/client/internal/phases"
	"github.com/inferometer/inferometer/client/internal/procinfo"
	"github.com/inferometer/inferometer/client/internal/provenance"
	"github.com/inferometer/inferometer/client/internal/quantdetail"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/client/internal/telemetry"
	"github.com/inferometer/inferometer/client/internal/upload"
	"github.com/inferometer/inferometer/data"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/schema/redact"
	"github.com/inferometer/inferometer/suite/drafting"
)

// Wiring points that wire.go fills with the real implementations (tests leave them nil).
var (
	// detectAdapter picks the adapter serving endpoint. want, when it names a registered adapter, is used
	// as-is; otherwise the best Detect score among registered adapters wins.
	detectAdapter = defaultDetectAdapter
	// hardwareProbe fills schema.Hardware (P0). nil = leave empty with a warning.
	hardwareProbe func(ctx context.Context) schema.Hardware
	// pcieRefresh re-samples the live PCIe link while phases run (idle power saving lowers gen/width). nil = skip.
	pcieRefresh func(ctx context.Context, hw *schema.Hardware)
	// extraPhases supplies P1/P6/P7 (and optionally overrides P5) implementations.
	extraPhases func() map[string]runner.Phase
	// newTelemetry returns a sampler plus a stop func that yields the summary. nil = no telemetry.
	newTelemetry func(ctx context.Context) (runner.TelemetrySampler, func() *schema.TelemetrySummary)
	// telemetrySamples returns the raw samples collected by the sampler from newTelemetry (called
	// after its stop func). If set and non-empty, they are saved as <out>.telemetry.jsonl.zst.
	telemetrySamples func() []telemetry.Sample
)

// adapterFactory resolves an explicit engine id or name to a registered adapter. Compare passes the
// manifest entry's engine (e.g. "rustingstrata"); `run --engine-name` uses the same path when it names a
// registered adapter. A generic name (or an engine without an API profile) falls back to detection.
func adapterFactory(want string) (adapters.Factory, bool) {
	if want == "" {
		return nil, false
	}
	if f, ok := adapters.Get(want); ok {
		return f, true
	}
	for _, n := range adapters.Names() {
		if strings.EqualFold(n, want) {
			return adapters.Get(n)
		}
	}
	return nil, false
}

// defaultDetectAdapter uses want's adapter when the engine was selected explicitly (manifest/catalog or
// --engine-name); otherwise it scores every registered adapter. An explicit selection must not be
// re-detected: engines such as RustingStrata mimic llama.cpp's /props and would otherwise lose.
func defaultDetectAdapter(ctx context.Context, endpoint, model, want string) (adapters.Adapter, error) {
	// The endpoint may need the engine API key for /health and /v1/models too, so detection and
	// probing use the authenticated client; with no key it is a plain client.
	hc := engineHTTPClient(endpoint)
	if f, ok := adapterFactory(want); ok {
		return f(endpoint, model, hc), nil
	}
	var best adapters.Adapter
	bestScore := 0
	for _, name := range adapters.Names() {
		f, ok := adapters.Get(name)
		if !ok {
			continue
		}
		a := f(endpoint, model, hc)
		score, err := a.Detect(ctx)
		if err != nil {
			continue
		}
		if score > bestScore {
			best, bestScore = a, score
		}
	}
	if best == nil {
		return nil, fmt.Errorf("no supported engine detected at %s (registered adapters: %s)", endpoint, strings.Join(adapters.Names(), ", "))
	}
	return best, nil
}

type runOpts struct {
	endpoint, profile, modelID, engineCmd    string
	baseModel, quant, format, quantizer, out string
	yes, noUpload, upload, open              bool
	engineRepo, engineCommit, engineBranch   string
	engineTag                                string
	engineName                               string
	engineLocal, hardwareFile                string
	// partialAsError makes a soft phase failure return ErrPartial to the caller (compare uses it to record
	// a failure); the regular run path uploads the complete=false run instead.
	partialAsError bool
	// adapter, when non-nil, is the already-resolved engine adapter (compare: the manifest entry's catalog
	// profile). Detection is skipped entirely.
	adapter adapters.Adapter
	// manifestBackend is the backend declared by the manifest entry (compare); it wins over probe/flags.
	manifestBackend string
	// compare mode: the argv the client executed (audit trail only; scrubbed into run.provenance)
	launchArgv []string
	// launchContext is the context compare mode launched the engine with, and why; nil for a running endpoint.
	launchContext *schema.LaunchContext
	// launchedModel is the path of the model compare mode launched the engine with. Used to measure it, never recorded.
	launchedModel string
	// launchedPID is the engine process the client started (compare mode), known without process inspection.
	launchedPID int32
	// launchedEnv is the engine's launch environment (compare mode), used for env-configured limits.
	launchedEnv    []string
	inspectProcess bool
	// noTerminal: nobody can answer a question. Set by runBenchmark.
	noTerminal    bool
	engineBackend string
	server        string
	// Sweep restrictions (suite 1.6): recorded in provenance and enforced by the runner.
	maxConcurrency  int
	concurrency     []int
	maxContext      int
	depths          []string
	allowOvercommit bool
	noTimeLimit     bool
	quantDetail     string
	gpus            string
	ngramQuant      string
	runModelCode    bool
	// onStop is called when the user stops the whole run, so that compare mode ends too.
	onStop func()
}

const runModelCodeHelp = "allow Python code written by the model to run on this PC, to score the coding tasks of the full profile (time and memory are limited, but it is not a sandbox); --yes does not include this"

func init() {
	var o runOpts
	cmd := &cobra.Command{
		Use:   "run",
		Short: "Run the benchmark against a running inference endpoint",
		RunE: func(cmd *cobra.Command, args []string) error {
			return runBenchmark(cmd.Context(), cmd.InOrStdin(), cmd.ErrOrStderr(), o)
		},
	}
	f := cmd.Flags()
	f.StringVar(&o.endpoint, "endpoint", "", "base URL of the engine, e.g. http://127.0.0.1:8080 (required)")
	f.StringVar(&o.profile, "profile", "standard", "quick | standard | full | reasoning")
	f.StringVar(&o.modelID, "model-id", "", "served model id (default: engine's)")
	f.StringVar(&o.engineCmd, "engine-cmd", "", "command line the engine was launched with (paths are reduced to file names)")
	f.StringVar(&o.baseModel, "base-model", "", "canonical base model slug, e.g. qwen3.6-35b-a3b")
	f.StringVar(&o.quant, "quant", "", "quantization, e.g. Q4_K_M, AWQ, FP8, BF16")
	f.StringVar(&o.format, "format", "", "gguf | safetensors | exl3 | mlx (default: auto from the engine/model)")
	f.StringVar(&o.quantizer, "quantizer", "", "who quantized it, e.g. unsloth, bartowski, official")
	f.BoolVar(&o.yes, "yes", false, "assume yes for every prompt (install/launch, upload, questions); also skips the post-run engine-repo question")
	f.StringVar(&o.out, "out", "run.json", "output file")
	f.BoolVar(&o.noUpload, "no-upload", false, "do not upload (this is the default; kept for compatibility)")
	_ = cmd.Flags().MarkDeprecated("no-upload", "no longer needed: runs stay local unless --upload is set")
	_ = cmd.Flags().MarkHidden("no-upload")
	f.BoolVar(&o.open, "open", false, "with --upload: open the report page in your browser after a successful upload")
	f.BoolVar(&o.upload, "upload", false, "after the run, show the upload preview and upload (asks first unless --yes)")
	f.StringVar(&phases.ReferencePack, "reference-pack", "", "reference pack (path or URL) for KLD scoring; see refpacks/")
	f.StringVar(&phases.ReferencePackSHA256, "reference-pack-sha256", "", "expected sha256 of --reference-pack (required for URLs)")
	f.StringVar(&phases.ReferencePackSHA256, "reference-sha256", "", "expected sha256 of --reference-pack (deprecated alias)")
	deprecatedFlag(cmd, "reference-sha256", "reference-pack-sha256")
	f.StringVar(&o.engineRepo, "engine-repo", "", "public https URL of the engine source you built/ran (e.g. your fork); asked after the run")
	f.StringVar(&o.engineBranch, "engine-branch", "", "branch of --engine-repo that was built (e.g. a feature branch on your fork)")
	f.StringVar(&o.engineTag, "engine-tag", "", "tag / version of the build (auto: git describe)")
	f.StringVar(&o.engineCommit, "engine-commit", "", "commit of --engine-repo that was built")
	f.StringVar(&o.engineCommit, "engine-ref", "", "commit of --engine-repo that was built (deprecated alias)")
	deprecatedFlag(cmd, "engine-ref", "engine-commit")
	f.StringVar(&o.engineLocal, "engine-local", "auto", "is the engine running on this machine? yes | no | auto (default: yes when the endpoint host is this machine; use no for a tunnel to a remote engine)")
	f.StringVar(&o.hardwareFile, "hardware", "", "`file`: hardware JSON written by detect --json on the engine host (for remote engines)")
	f.BoolVar(&o.inspectProcess, "inspect-process", false, "look up a local engine's process: its backend, its git checkout, and the size of the model files its command names (opt-in; read-only)")
	f.StringVar(&o.engineBackend, "engine-backend", "", "compute backend of the engine build: cuda | rocm | vulkan | metal | sycl | cpu (default: from the engine API or the launch command, or from the local process if you allow --inspect-process)")
	f.StringVar(&o.engineName, "engine-name", "", "override the detected engine name (e.g. polystrata when the API reports strata)")
	f.StringVar(&o.server, "server", "", "Inferometer server base URL for --upload (default: https://api.inferometer.fyi)")
	f.StringVar(&apiKey, "engine-api-key", "", "bearer API key for the engine endpoint (or env INFEROMETER_ENGINE_API_KEY / INFEROMETER_API_KEY); never uploaded")
	f.IntVar(&o.maxConcurrency, "max-concurrency", 0, "cap the concurrency sweep at N, trimming an explicit --concurrency list too (0 = profile default)")
	f.IntSliceVar(&o.concurrency, "concurrency", nil, "explicit concurrency levels, e.g. 1,2,4 (default: profile); --max-concurrency still trims the list")
	f.Var((*tokenCount)(&o.maxContext), "max-context", "deepest context to test, e.g. 32768 or 32k; use it to shorten the depth tests on a slow machine; trims an explicit --depths list too (0 = as deep as the server allows)")
	f.StringSliceVar(&o.depths, "depths", nil, "explicit depth sweep, e.g. 0,4k,16k,256k (default: profile); --max-context still caps it")
	f.BoolVar(&o.allowOvercommit, "allow-overcommit", false, "run deep/concurrency tests even when the VRAM estimate says they will spill to system RAM (slower; the engine may OOM)")
	f.StringVar(&o.quantDetail, "quant-detail", "", "pack composition as JSON or k=v pairs (e.g. tier=Compact,geometry=qwen4exp_q4_lite,ple_bpw=2.5); Strata fills it from /metrics")
	f.StringVar(&o.gpus, "gpus", "", "indices of the GPUs the engine actually used, comma-separated (e.g. 0,1); default: every detected GPU")
	f.StringVar(&o.ngramQuant, "ngram-quant", "", "engram/ngram table dtype the engine loaded (e.g. q8_0, bf16, f16); recorded as engine.flags.ngram_quant")
	f.BoolVar(&o.runModelCode, "run-model-code", false, runModelCodeHelp)
	f.BoolVar(&o.noTimeLimit, taskgrade.NoTimeLimitFlag, false, noTimeLimitHelp)
	_ = cmd.MarkFlagRequired("endpoint")
	rootCmd.AddCommand(cmd)
}

// onInterrupt calls f for every Ctrl-C until the returned function is called.
func onInterrupt(f func()) (stop func()) { return onSignal(f, os.Interrupt) }

// endSignals are the signals that end a program from outside: kill, and a closed terminal unless nohup ignores it.
func endSignals() []os.Signal {
	out := []os.Signal{syscall.SIGTERM}
	if !signal.Ignored(syscall.SIGHUP) {
		out = append(out, syscall.SIGHUP)
	}
	return out
}

// onSignal calls f for every one of the signals until the returned function is called.
func onSignal(f func(), which ...os.Signal) (stop func()) {
	sig, done := make(chan os.Signal, 1), make(chan struct{})
	signal.Notify(sig, which...)
	go func() {
		for {
			select {
			case <-sig:
				f()
			case <-done:
				return
			}
		}
	}()
	return func() {
		signal.Stop(sig)
		close(done)
	}
}

// sanitizeCmd removes secrets and private data from a launch command and reduces path-like tokens to their base
// name (never collect full file paths). Secrets go first, while quoting still shows where a value ends.
func sanitizeCmd(s string) string {
	fs := strings.Fields(redact.Options{Secrets: []string{apiKey}, HideCacheRepos: true}.String(s))
	for i, t := range fs {
		fs[i] = provenance.ScrubArg(t)
	}
	return strings.Join(fs, " ")
}

func ask(r *bufio.Reader, w io.Writer, label, def string) string {
	if def != "" {
		fmt.Fprintf(w, "%s [%s]: ", label, def)
	} else {
		fmt.Fprintf(w, "%s: ", label)
	}
	line, _ := readAnswer(r)
	if line != "" {
		return line
	}
	return def
}

// readAnswer reads one line. ended means that no more answers will come: a closed terminal, or the end of a pipe.
func readAnswer(r *bufio.Reader) (line string, ended bool) {
	line, err := r.ReadString('\n')
	return strings.TrimSpace(line), err != nil
}

const maxWrongAnswers = 3

// askValid asks again after a wrong answer, and gives up with "" after a few of them or when the input ends. check
// returns what is wrong with an answer, or "". A loop around ask would never end on a closed terminal.
func askValid(r *bufio.Reader, w io.Writer, label, def string, check func(string) string) string {
	for range maxWrongAnswers {
		if def != "" {
			fmt.Fprintf(w, "%s [%s]: ", label, def)
		} else {
			fmt.Fprintf(w, "%s: ", label)
		}
		v, ended := readAnswer(r)
		if v == "" {
			v = def
		}
		problem := check(v)
		if problem == "" {
			return v
		}
		fmt.Fprintf(w, "  %s\n", problem)
		if ended {
			break
		}
	}
	fmt.Fprintln(w, "  no usable answer: left empty")
	return ""
}

// parseDepths accepts tokens like "0", "4096", "4k", "16k", "256k" and returns the distinct values in
// ascending order. 0 is kept: it is the base-perf marker in an explicit list.
func parseDepths(in []string) ([]int, error) {
	seen := map[int]bool{}
	var out []int
	for _, s := range in {
		for _, part := range strings.Split(s, ",") {
			part = strings.TrimSpace(strings.ToLower(part))
			if part == "" {
				continue
			}
			mult := 1
			if strings.HasSuffix(part, "k") {
				mult = 1024
				part = strings.TrimSuffix(part, "k")
			}
			n, err := strconv.Atoi(part)
			if err != nil || n < 0 {
				return nil, fmt.Errorf("invalid --depths value %q (use 0, 4096, 4k, 16k, 256k)", part)
			}
			n *= mult
			if !seen[n] {
				seen[n] = true
				out = append(out, n)
			}
		}
	}
	sort.Ints(out)
	return out, nil
}

// slotsFromFlags reads a configured concurrency limit from the engine launch flags the client already
// parsed (BENCHMARK_SPEC §2.4). The engine's API wins when it reports one; this covers endpoint runs
// where the user passed --engine-cmd but the engine exposes no limit.
func slotsFromFlags(flags map[string]any) int {
	for _, k := range []string{"max_num_seqs", "parallel", "conversation_cache_slots", "batch_slots", "max_concurrent_requests"} {
		switch v := flags[k].(type) {
		case int:
			if v > 0 {
				return v
			}
		case int64:
			if v > 0 {
				return int(v)
			}
		case float64:
			if v > 0 {
				return int(v)
			}
		case string:
			if n, err := strconv.Atoi(v); err == nil && n > 0 {
				return n
			}
		}
	}
	return 0
}

// slotsFromEnv reads a concurrency limit configured only by environment (Ollama and llama.cpp both
// accept one). The engine's probe wins when it reports a value.
func slotsFromEnv(env []string) int {
	for _, kv := range env {
		k, v, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		switch k {
		case "OLLAMA_NUM_PARALLEL", "LLAMA_ARG_N_PARALLEL":
			if n, err := strconv.Atoi(v); err == nil && n > 0 {
				return n
			}
		}
	}
	return 0
}

func fmtDur(d time.Duration) string {
	d = d.Round(time.Second)
	return fmt.Sprintf("%d:%02d", int(d.Minutes()), int(d.Seconds())%60)
}

func runBenchmark(ctx context.Context, stdin io.Reader, w io.Writer, o runOpts) error {
	if ctx == nil {
		ctx = context.Background()
	}
	// The first Ctrl-C during the depth tests ends only them; any other one stops the run.
	ctx, stop := context.WithCancel(ctx)
	defer stop()
	depthSwitch := &runner.DepthSwitch{}
	prog := newProgress(w)
	defer onInterrupt(func() {
		if depthSwitch.Stop() {
			prog.line("Ending the depth tests: finished depths are kept and the run goes on. Press Ctrl-C again to stop the whole run.")
			return
		}
		prog.line("Stopping the run ...")
		if o.onStop != nil {
			o.onStop()
		}
		stop()
	})()

	switch schema.Profile(o.profile) {
	case schema.ProfileQuick, schema.ProfileStandard, schema.ProfileFull, schema.ProfileReasoning:
	default:
		return fmt.Errorf("unknown profile %q (quick|standard|full|reasoning)", o.profile)
	}
	var err error
	a := o.adapter
	if a != nil {
		fmt.Fprintf(w, "Engine: %s (selected by the manifest)\n", a.Name())
	} else {
		fmt.Fprintf(w, "Detecting engine at %s ...\n", o.endpoint)
		a, err = detectAdapter(ctx, o.endpoint, o.modelID, o.engineName)
		if err != nil {
			return err
		}
		fmt.Fprintf(w, "Detected: %s\n", a.Name())
	}

	// benchinfo first: an engine that describes itself is more reliable than /props, filenames
	// and launch-command heuristics. The endpoint is optional and fail-soft; all existing
	// probes stay in place when it is absent, unsupported or malformed.
	doc, benchWarnings := benchinfo.Fetch(ctx, engineHTTPClient(o.endpoint), o.endpoint)
	if doc != nil {
		fmt.Fprintf(w, "benchinfo: engine metadata from the endpoint (v%s)\n", doc.Version)
		a = benchinfo.Wrap(a, doc)
	}
	for _, msg := range benchWarnings {
		fmt.Fprintf(w, "warning: %s\n", msg)
	}

	// Fail-soft pre-probe to prefill the confirmation step.
	eng, mod, perr := a.Probe(ctx)
	if perr != nil {
		fmt.Fprintf(w, "warning: engine probe failed: %v\n", perr)
	}
	// Pack composition: a single quant name cannot describe a Strata tier or an EXL3 pack. Strata
	// reports it in /metrics; --quant-detail fills or corrects anything the endpoint does not know.
	var qv *schema.QuantDetail
	if quantdetail.StrataEngines[a.Name()] {
		qv = quantdetail.FromMetrics(ctx, engineHTTPClient(o.endpoint), o.endpoint)
	}
	if parts := benchinfo.QuantDetail(doc); parts != nil {
		qv = quantdetail.Merge(qv, parts)
	}
	if o.quantDetail != "" {
		explicit, err := quantdetail.Parse(o.quantDetail)
		if err != nil {
			return fmt.Errorf("--quant-detail: %w", err)
		}
		qv = quantdetail.Merge(qv, explicit)
	}
	id := schema.ModelIdentity{BaseModel: o.baseModel, Quant: o.quant, Format: o.format, Quantizer: o.quantizer}
	// Explicit --base-model/--quant/--format/--quantizer win: ApplyIdentity only fills empties.
	benchinfo.ApplyIdentity(doc, &id)
	if id.Format == "" && mod.Evidence.GGUF != nil {
		id.Format = "gguf"
	}
	if id.Quant == "" && mod.Evidence.GGUF != nil {
		id.Quant = mod.Evidence.GGUF.FileType
	}
	if id.BaseModel == "" {
		// A served id is not a model name: llama.cpp answers /v1/models with the file path it was
		// started on ("/m/Qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-...-00001-of-00002.gguf"), which no
		// catalog can resolve. The name the GGUF itself declares (general.name) is the model; the
		// served id is only the last resort, with its directory, shard suffix and .gguf removed.
		switch {
		case mod.Evidence.GGUF != nil && strings.TrimSpace(mod.Evidence.GGUF.Name) != "":
			id.BaseModel = servedModelSlug(mod.Evidence.GGUF.Name)
		case len(mod.Evidence.ServedIDs) > 0:
			id.BaseModel = servedModelSlug(mod.Evidence.ServedIDs[0])
		}
	}
	engineCmd := o.engineCmd
	cmdCwd := "" // where the paths in engineCmd start, when it was read from a process
	engineName := o.engineName
	in := bufio.NewReader(stdin)
	o.noTerminal = !canAnswer(stdin)
	local := decideLocal(in, w, o)
	if prec, ok := applyLocalModelPrecision(local, a, &id); ok {
		fmt.Fprintf(w, "Model precision: %s (%s)\n", prec.Quant, precisionSourceLabel(prec.Source))
	}
	// Opt-in: identify a local engine from its serving process (some engines are indistinguishable
	// by API) and the git checkout it runs from. Read-only, fail-soft, never on remote engines.
	var src procinfo.Git
	if !local {
		fmt.Fprintln(w, "Remote engine: this machine's hardware, telemetry and microbenchmarks will not be attached.")
	}
	var tree procinfo.Tree
	haveTree := false
	enginePID, engineRoots = o.launchedPID, nil // never carry a previous engine (compare mode) into this run
	libsBackend := ""
	backendKnown := o.manifestBackend != "" || normalizeBackend(o.engineBackend) != "" || normalizeBackend(eng.Backend) != "" || procinfo.BackendFromCmd(o.engineCmd) != ""
	inspect := local && wantInspect(in, w, o, backendKnown)
	// The client may always look at an engine that it started itself.
	if inspect || local && o.launchedPID != 0 && !backendKnown {
		if tree, haveTree = processForEndpoint(ctx, o.endpoint, inspect); haveTree {
			libsBackend, _ = backendFromLibs(tree.Engine().Exe, tree.Engine().PID)
		} else if inspect {
			fmt.Fprintln(w, "note: no local process found listening on that port")
		}
	}
	if haveTree && inspect {
		ep := tree.Engine()
		enginePID = ep.PID
		engineRoots = []int32{tree.Listener.PID, ep.PID}
		if engineCmd == "" && len(ep.Cmdline) > 0 {
			engineCmd = orchestrator.JoinArgs(ep.Cmdline)
			cmdCwd = procinfo.Cwd(ctx, ep.PID)
		}
		if id := procinfo.MatchEngine(tree, processPatterns()); id != "" && engineName == "" && id != a.Name() {
			engineName = id
			fmt.Fprintf(w, "Local process identifies the engine as %s (its API reports %s)\n", id, a.Name())
		}
		if g, ok := procinfo.GitFor(ctx, execx.Real{}, ep.Exe); ok {
			src = g
		}
	}
	if engineName == "" {
		engineName = a.Name()
		if doc != nil && eng.Name != "" {
			// benchinfo names the serving build; show that in the confirmation prompt.
			engineName = eng.Name
		}
	}
	// Before the questions, so that the file's own metadata can answer one of them, and before the engine is measured: reading headers takes
	// milliseconds, but not during a test.
	var size measuredSize
	lookForModel := func() {
		size = findModelSize(ctx, local, a, modelsize.Request{Launched: o.launchedModel, Cmdline: engineCmd, Engine: engineName,
			Cwd: cmdCwd, HFRepo: engineReportedRepo(doc, mod)})
	}
	lookForModel()
	setMaker(&id, o.quantizer, size.Maker, engineReportedMaker(doc, mod))
	askedCmd, askedEngine, askedMaker := engineCmd, engineName, id.Quantizer
	// The confirmation step is never skipped because benchinfo exists: the user still sees and
	// can correct the detected values. nameDefault distinguishes the heuristic default from a
	// value the user actually typed, so a user edit keeps priority over benchinfo later.
	nameDefault := engineName
	nameEdited := false
	if !o.yes {
		fmt.Fprintln(w, "Confirm what is being benchmarked (Enter keeps the value in brackets):")
		engineName = ask(in, w, "  engine", engineName)
		nameEdited = engineName != nameDefault
		id.BaseModel = ask(in, w, "  base model", id.BaseModel)
		id.Quant = ask(in, w, "  quantization", id.Quant)
		id.Format = ask(in, w, "  format", id.Format)
		id.Quantizer = maker.Typed(ask(in, w, "  quantizer", id.Quantizer))
		engineCmd = ask(in, w, "  engine launch command (optional)", engineCmd)
	}
	if id.Quantizer != askedMaker {
		id.QuantizerSource = schema.MakerUser
	}
	if engineCmd != askedCmd || engineName != askedEngine { // while the command still has its paths
		if lookForModel(); id.Quantizer == "" {
			setMaker(&id, "", size.Maker, "")
		}
	}
	size.print(w)
	fingerprint := size.Fingerprint(ctx)
	if fingerprint != "" {
		fmt.Fprintf(w, "Model file fingerprint: %s\n", fingerprint)
	}
	if id.QuantizerSource == schema.MakerFile || id.QuantizerSource == schema.MakerEngine {
		fmt.Fprintf(w, "Quantizer: %s (%s)\n", id.Quantizer, upload.MakerSource(id.QuantizerSource))
	}
	cacheRepo := size.takeCacheRepo(engineCmd, mod)
	engineCmd = sanitizeCmd(engineCmd)
	backend, backendSource := pickBackend(o.engineBackend, eng.Backend, libsBackend, procinfo.BackendFromCmd(engineCmd))
	if o.manifestBackend != "" {
		// compare launched this exact manifest build: its declared backend is authoritative, not a probe guess.
		backend, backendSource = normalizeBackend(o.manifestBackend), schema.BackendSourceManifest
	}
	if !o.yes && backend != "" {
		if ans := normalizeBackend(ask(in, w, "  backend", backend)); ans != "" && ans != backend {
			backend, backendSource = ans, schema.BackendSourceUser
		}
	} else if !o.yes && !o.noTerminal {
		backend, backendSource = askBackend(in, w, "this run is then not ranked")
	}
	if backend == "" {
		noteUnknownBackend(w, o, local, "this run will not be ranked")
	}

	phases.RunModelCode = allowModelCode(in, w, o)

	var pre schema.EngineInfo
	pre.LaunchCmdRaw = engineCmd
	if engineCmd != "" {
		pre.Flags, pre.FlagsExtra = parseEngineFlags(a, engineName, engineCmd)
		pre.Slots = slotsFromFlags(pre.Flags)
	}
	if pre.Slots == 0 {
		pre.Slots = slotsFromEnv(o.launchedEnv)
	}
	depthLevels, err := parseDepths(o.depths)
	if err != nil {
		return err
	}
	_ = eng
	var hw schema.Hardware
	hw, err = hardwareFor(ctx, local, o, w)
	if err != nil {
		return err
	}
	var gpusUsed []int
	if o.gpus != "" { // checked before the benchmark, not after it
		if gpusUsed, err = parseGPUIndices(o.gpus, len(hw.GPUs)); err != nil {
			return err
		}
		pre.GPUsUsed = gpusUsed
	}
	if len(benchWarnings) > 0 {
		hw.DetectionWarnings = append(hw.DetectionWarnings, benchWarnings...)
	}
	var tele runner.TelemetrySampler
	var teleStop func() *schema.TelemetrySummary
	tele, teleStop = startTelemetry(ctx, local)
	var phaseSet map[string]runner.Phase
	if extraPhases != nil {
		phaseSet = extraPhases()
	}
	if !local && phaseSet != nil {
		delete(phaseSet, "P1") // microbenchmarks would measure this machine, not the engine host
	}

	instID, ierr := install.ID()
	if ierr != nil {
		fmt.Fprintf(w, "warning: install id unavailable: %v\n", ierr)
	}
	client := schema.ClientInfo{Version: version, OS: runtime.GOOS, Arch: runtime.GOARCH, InstallID: instID, BuildHash: buildinfo.Hash()}
	client.Commit, client.Modified, client.GoVersion = buildinfo.VCS()
	if pk, err := install.PublicKey(); err == nil {
		client.Pubkey = pk
	} else {
		fmt.Fprintf(w, "warning: install key unavailable (uploads will be unsigned): %v\n", err)
	}
	var challenge *upload.Challenge
	var runChallenge *schema.Challenge
	challengeServer := explicitServerURL(o.server)
	if o.upload && !o.noUpload {
		challengeServer = serverURL(o.server)
	}
	if srv := challengeServer; srv != "" {
		if ch, err := upload.FetchChallenge(ctx, nil, srv); err != nil {
			fmt.Fprintf(w, "note: no server challenge (%v); this run will be labelled unchallenged\n", err)
		} else {
			challenge, runChallenge = ch, &schema.Challenge{ID: ch.ID(), Seed: ch.Seed}
		}
	} else {
		fmt.Fprintln(w, "note: no server configured; this run is unchallenged")
	}
	var uploadBy time.Time
	if challenge != nil {
		uploadBy = challenge.ExpiresAt
	}
	cfg := runner.Config{
		UploadBy: uploadBy, DepthSwitch: depthSwitch, Progress: prog.event,
		Challenge: runChallenge,
		Adapter:   a, Profile: schema.Profile(o.profile), RunID: uuid.NewString(),
		Client:   client,
		Hardware: hw, Engine: pre,
		Model:  schema.ModelInfo{UserConfirmed: &id, QuantDetail: qv},
		Phases: phaseSet, Tele: tele,
		MaxConcurrency: o.maxConcurrency, Concurrency: o.concurrency,
		MaxContext: o.maxContext, Depths: depthLevels, AllowOvercommit: o.allowOvercommit, NoTimeLimit: o.noTimeLimit,
		GPUCheck:    gpuCheckFor(local, hw),
		PCIeRefresh: pcieRefreshFor(local, hw),
	}
	if o.launchContext == nil { // an engine the client launched itself is not the user's to restart
		cfg.ContextHint = contextHintFor(engineName, intFlag(pre.Flags, "ctx_size"))
	}
	prog.start()
	run, rerr := runner.New(cfg).Run(ctx)
	prog.close()
	if teleStop != nil {
		attachTelemetry(run, teleStop())
	}
	size.apply(&run.Model.Evidence)
	run.Model.Evidence.FileFingerprint = fingerprint
	benchinfo.RecordSize(doc, &run.Model.Evidence)
	// A sampler that never got a GPU reading records why (e.g. WSL2 with no sysfs card and no AMD
	// tool), so the site can explain the empty GPU columns instead of saying "no signal".
	if tw, ok := tele.(interface{ Warnings() []string }); ok {
		run.Hardware.DetectionWarnings = append(run.Hardware.DetectionWarnings, tw.Warnings()...)
	}
	// Runtime settings with an existing home (canonical flags) are merged after the probe; the
	// launch command still wins on conflicts because it describes the exact process.
	benchinfo.MergeRuntime(doc, &run.Engine)
	if engineName != "" && engineName != run.Engine.Name && (doc == nil || o.engineName != "" || nameEdited) {
		// benchinfo names the serving build. A heuristic name (adapter or process detection) does
		// not override it; an explicit --engine-name or a value typed at the prompt does.
		// The protocol adapter stays the same; record the user-facing engine and what it wraps.
		inner := schema.WrapperLink{Name: run.Engine.Name, Version: run.Engine.Version}
		run.Engine.WrapperChain = append([]schema.WrapperLink{{Name: engineName}, inner}, run.Engine.WrapperChain...)
		run.Engine.Name = engineName
		drafting.SettleRun(run) // a launch command is read by the engine's own flags
	}
	if backend != "" {
		if b := reconcileBackendForGPU(backend, hw); b != backend {
			// q4_lite's HIP build reuses the CUDA names; on an AMD card that label is wrong.
			fmt.Fprintf(w, "note: the engine reports backend %s on an AMD card; recording %s\n", backend, b)
			backend, backendSource = b, schema.BackendSourceProbe
		}
		run.Engine.Backend, run.Engine.BackendSource = backend, backendSource
	} else if run.Engine.Backend != "" {
		run.Engine.BackendSource = schema.BackendSourceProbe
	}
	// Fail soft: leave the field empty rather than guessing. An empty backend used to become its own "llama.cpp/"
	// group and be ranked as a different engine build. The user has read this before the test; the run records it.
	if msg := backendUnknownWarning(run.Engine.Backend); msg != "" {
		run.Hardware.DetectionWarnings = append(run.Hardware.DetectionWarnings, msg)
	}
	// Ollama measures residency in Probe; every other engine's rule needs the final backend and launch flags.
	if run.Engine.GPULayersFrac == nil {
		run.Engine.GPULayersFrac = adapters.GPULayersFrac(run.Engine.Name, run.Engine.Backend,
			run.Engine.Flags, run.Engine.FlagsExtra, run.Model.Evidence.GGUF)
	}
	if gpusUsed != nil {
		run.Engine.GPUsUsed = gpusUsed
	} else if len(run.Engine.GPUsUsed) == 0 && local {
		run.Engine.GPUsUsed = benchinfo.GPUsUsed(doc, hw.GPUs)
	}
	applyNgramQuant(&run.Engine, o.ngramQuant)
	askSource(in, w, run, o, src)
	run.Provenance = buildProvenance(run.Engine.Name, o)
	preUploadCheck(run, w)
	data, err := json.MarshalIndent(run, "", "  ")
	if err != nil {
		return fmt.Errorf("encode run: %w", err)
	}
	if err := os.WriteFile(o.out, data, 0o644); err != nil {
		return fmt.Errorf("write %s: %w", o.out, err)
	}
	if err := upload.SaveCacheRepo(o.out, cacheRepo); err != nil {
		fmt.Fprintf(w, "warning: %v\n", err)
	}
	if challenge != nil {
		if err := upload.SaveChallenge(o.out, challenge); err != nil {
			fmt.Fprintf(w, "warning: challenge not saved (upload will be unchallenged): %v\n", err)
		}
	}
	fmt.Fprintf(w, "Wrote %s (%d perf, %d concurrency, %d scenarios, %d skips; complete=%v, %s)\n",
		o.out, len(run.Perf), len(run.Concurrency), len(run.Scenarios), len(run.Skips), run.Complete,
		fmtDur(time.Duration(run.DurationS*float64(time.Second))))
	telPath := ""
	if telemetrySamples != nil && run.Hardware.Source != schema.HardwareRemote {
		if samples := telemetrySamples(); len(samples) > 0 {
			var buf bytes.Buffer
			if err := telemetry.WriteBlob(&buf, samples); err != nil {
				fmt.Fprintf(w, "warning: telemetry blob not written: %v\n", err)
			} else if err := os.WriteFile(telemetryPathFor(o.out), buf.Bytes(), 0o644); err != nil {
				fmt.Fprintf(w, "warning: telemetry blob not written: %v\n", err)
			} else {
				telPath = telemetryPathFor(o.out)
				fmt.Fprintf(w, "Wrote %s\n", telPath)
			}
		}
	}
	if rerr != nil && !errors.Is(rerr, runner.ErrCap) && !errors.Is(rerr, runner.ErrPartial) {
		return rerr
	}
	if errors.Is(rerr, runner.ErrPartial) && o.partialAsError {
		return rerr
	}
	if o.upload && !o.noUpload {
		return uploadRun(ctx, in, w, o.out, uploadOpts{server: o.server, telemetry: telPath, yes: o.yes, open: o.open, endpoint: o.endpoint})
	}
	fmt.Fprintf(w, "Results stay local. To see exactly what would be shared: inferometer upload %s --dry-run\nTo share: inferometer upload %s\n", o.out, o.out)
	return nil
}

// preUploadCheck catches a document the upload path would refuse, before the run is labelled
// complete. It reports the exact field and byte count in the log and in detection_warnings; the
// run is still written, so the data is never lost, but it is marked incomplete and the upload
// command will refuse it loudly.
func preUploadCheck(run *schema.Run, w io.Writer) {
	if err := run.CheckSizes(); err != nil {
		run.Complete = false
		run.Hardware.DetectionWarnings = append(run.Hardware.DetectionWarnings, "not uploadable: "+err.Error())
		fmt.Fprintf(w, "warning: run would be rejected on upload: %v\n", err)
	}
	if err := run.Validate(); err != nil {
		run.Complete = false
		run.Hardware.DetectionWarnings = append(run.Hardware.DetectionWarnings, "not uploadable: "+err.Error())
		fmt.Fprintf(w, "warning: run would be rejected on upload: %v\n", err)
	}
	doc, err := json.Marshal(run)
	if err != nil {
		return
	}
	if err := schema.CheckDocSize(len(doc)); err != nil {
		run.Complete = false
		run.Hardware.DetectionWarnings = append(run.Hardware.DetectionWarnings, "not uploadable: "+err.Error())
		fmt.Fprintf(w, "warning: run would be rejected on upload: %v\n", err)
	}
}

// askSource records which source tree the engine was built from (forks and feature branches are common).
// Defaults: flags; else (interactive only) the git checkout of the local engine binary; else the catalog upstream repo.
// With --yes, git-detected values are used only with --engine-repo auto (never upload unconfirmed data).
func askSource(in *bufio.Reader, w io.Writer, run *schema.Run, o runOpts, g procinfo.Git) {
	repo, branch, commit, tag := o.engineRepo, o.engineBranch, o.engineCommit, o.engineTag
	dirty := false
	useGit := !o.yes || repo == "auto"
	if repo == "auto" {
		repo = ""
	}
	// benchinfo's self-reported source is a better default than a git checkout or the catalog
	// upstream, but an explicit --engine-* flag (above) and a value typed at the prompt win.
	if repo == "" {
		repo = run.Engine.SourceURL
	}
	if branch == "" {
		branch = run.Engine.SourceBranch
	}
	if tag == "" {
		tag = run.Engine.SourceTag
	}
	if useGit {
		if repo == "" {
			repo = g.Remote
		}
		if branch == "" {
			branch = g.Branch
		}
		if commit == "" {
			commit = g.Commit
		}
		if tag == "" {
			tag = g.Tag
		}
		dirty = g.Dirty
	} else if g.Remote != "" {
		fmt.Fprintf(w, "note: engine runs from a git checkout (%s); pass --engine-repo auto to record it\n", g.Remote)
	}
	if repo == "" {
		repo = upstreamRepo(run.Engine.Name)
	}
	if commit == "" {
		commit = run.Engine.Commit
	}
	if !o.yes {
		fmt.Fprintln(w, "Engine source (helps tell forks and branches apart; Enter keeps the value, '-' clears it):")
		repo = clearable(askValid(in, w, "  repository URL (your fork, if any)", repo, func(s string) string {
			if s = clearable(s); s == "" {
				return ""
			}
			return checkRepo(s)
		}))
		branch = clearable(ask(in, w, "  branch", branch))
		tag = clearable(ask(in, w, "  tag / version", tag))
		commit = clearable(ask(in, w, "  commit", commit))
		if dirty {
			fmt.Fprintln(w, "  note: the engine's checkout has uncommitted changes; recorded as source_dirty")
		}
	} else if repo != "" && checkRepo(repo) != "" {
		fmt.Fprintf(w, "warning: ignoring --engine-repo: %s\n", checkRepo(repo))
		repo = ""
	}
	run.Engine.SourceURL, run.Engine.SourceBranch, run.Engine.SourceTag, run.Engine.SourceRef = repo, branch, tag, commit
	run.Engine.SourceDirty = dirty && repo != ""
	if cat, err := data.Load(); err == nil {
		run.Engine.Name = cat.EngineOf(run.Engine.Name, repo) // a fork that answers with the name of its original
	}
}

func clearable(s string) string {
	if s == "-" {
		return ""
	}
	return s
}

// checkRepo validates via the schema rules by round-tripping a minimal check.
func checkRepo(u string) string {
	r := schema.Run{Engine: schema.EngineInfo{SourceURL: u}}
	if err := r.Validate(); err != nil {
		var ve schema.ValidationErrors
		if errors.As(err, &ve) {
			for _, fe := range ve {
				if fe.Field == "engine.source_url" {
					return "repository URL " + fe.Msg
				}
			}
		}
	}
	return ""
}

// applyLocalModelPrecision fills id.Quant from a local safetensors directory
// reported by the adapter probe. It never runs for a remote engine, never
// overrides an explicit --quant, and never records the path. A container-internal
// path that does not exist on this host simply fails the shape check.
func applyLocalModelPrecision(local bool, a adapters.Adapter, id *schema.ModelIdentity) (precision.Result, bool) {
	if !local || a == nil || id == nil || id.Quant != "" {
		return precision.Result{}, false
	}
	p, ok := a.(adapters.LocalModelPathProvider)
	if !ok {
		return precision.Result{}, false
	}
	dir := p.LocalModelPath()
	// IsSafetensorsDir also enforces that the path is a directory with shards, so
	// a GGUF file path or a nonexistent container path is ignored before any read.
	if !precision.IsSafetensorsDir(dir) {
		return precision.Result{}, false
	}
	prec, err := precision.Detect(dir)
	if err != nil || prec.Quant == "" {
		return precision.Result{}, false
	}
	id.Quant = prec.Quant
	if id.Format == "" {
		id.Format = "safetensors"
	}
	return prec, true
}

// precisionSourceLabel makes the reader's source human-readable without exposing paths.
func precisionSourceLabel(src string) string {
	switch src {
	case "config.torch_dtype", "config.quantization_config":
		return "config.json"
	case "header":
		return "safetensors header"
	default:
		return src
	}
}

// decideLocal answers "does the engine run on this machine?".
//
// The rule is host-based: an endpoint that is loopback (127.0.0.1, ::1, localhost) or one of this
// machine's own interface addresses is this machine, so the common "benchmark an already-running
// server" case records local hardware and telemetry. Only a genuinely different host is remote.
// A tunnel that forwards a remote engine onto a loopback port is the exception, and nothing in the endpoint shows it.
// So an interactive run asks; otherwise the user says it with --engine-local no.
func decideLocal(in *bufio.Reader, w io.Writer, o runOpts) bool {
	switch strings.ToLower(o.engineLocal) {
	case "yes", "y", "true":
		return true
	case "no", "n", "false":
		return false
	}
	if !locality.HostIsThisMachine(o.endpoint) {
		fmt.Fprintln(w, "Engine host is another machine: RUN REMOTELY (this machine's hardware is not recorded).")
		return false
	}
	if o.launchedPID == 0 && !o.yes {
		switch strings.ToLower(ask(in, w, "Does the engine run on this PC? Answer n if this address is an SSH tunnel or port forward to another machine. Y/n", "y")) {
		case "n", "no":
			fmt.Fprintln(w, "RUN REMOTELY: this machine's hardware is not recorded.")
			return false
		}
	}
	fmt.Fprintln(w, "Engine host is this machine (loopback or own address): recording local hardware and telemetry.")
	if o.launchedPID == 0 && o.yes {
		fmt.Fprintln(w, "If it is a tunnel to another machine, stop and add --engine-local no.")
	}
	return true
}

// hardwareFor returns the hardware block a run may attach: this machine's probe for a local engine,
// an imported detect file when one was given, or a remote placeholder that carries no GPU facts.
func hardwareFor(ctx context.Context, local bool, o runOpts, w io.Writer) (schema.Hardware, error) {
	switch {
	case o.hardwareFile != "":
		return loadHardware(o.hardwareFile)
	case local && hardwareProbe != nil:
		hw := hardwareProbe(ctx)
		hw.Source = schema.HardwareLocal
		return hw, nil
	case local:
		return schema.Hardware{DetectionWarnings: []string{"hardware probe not wired"}}, nil
	default:
		fmt.Fprintln(w, "tip: run `inferometer detect --json > hw.json` on the engine host and pass --hardware hw.json; without it the run is excluded from hardware rankings")
		return schema.Hardware{Source: schema.HardwareRemote, GPUs: []schema.GPU{},
			DetectionWarnings: []string{"remote engine: run `inferometer detect --json > hw.json` on the engine host and pass --hardware hw.json"}}, nil
	}
}

// startTelemetry starts the local sampler only for a local engine. For a remote engine the GPUs
// belong to another machine, so per-phase util/VRAM/power cannot be attributed to the engine.
func startTelemetry(ctx context.Context, local bool) (runner.TelemetrySampler, func() *schema.TelemetrySummary) {
	if !local || newTelemetry == nil {
		return nil, nil
	}
	return newTelemetry(ctx)
}

// attachTelemetry records the per-phase summary only when the hardware block describes this
// machine. A remote run carries no engine-side GPU telemetry; a summary a stale sampler left
// behind is dropped rather than uploaded as if it described the engine host.
func attachTelemetry(run *schema.Run, sum *schema.TelemetrySummary) {
	if run.Hardware.Source == schema.HardwareRemote {
		sum = nil
	}
	run.TelemetrySummary = sum
}

// allowModelCode asks before the coding tasks run Python that the model wrote. --yes is not an answer to this question.
func allowModelCode(in *bufio.Reader, w io.Writer, o runOpts) bool {
	if schema.Profile(o.profile) != schema.ProfileFull {
		return false
	}
	if o.runModelCode {
		return true
	}
	if o.yes {
		fmt.Fprintln(w, "note: the coding tasks will not run. They need --run-model-code, because they run code written by the model on this PC.")
		return false
	}
	ans := strings.ToLower(ask(in, w,
		"Run the coding tasks? Python code written by the model will then run on this PC, with your user account's rights. Time and memory are limited, but this is not a sandbox. Without a yes these tasks are skipped, not counted as wrong. y/N", "n"))
	return ans == "y" || ans == "yes"
}

// loadHardware reads `inferometer detect --json` output (plain Hardware or {hardware, microbench}).
func loadHardware(path string) (schema.Hardware, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return schema.Hardware{}, fmt.Errorf("--hardware: %w", err)
	}
	var wrapped struct {
		Hardware *schema.Hardware `json:"hardware"`
	}
	var hw schema.Hardware
	if json.Unmarshal(b, &wrapped) == nil && wrapped.Hardware != nil {
		hw = *wrapped.Hardware
	} else if err := json.Unmarshal(b, &hw); err != nil {
		return schema.Hardware{}, fmt.Errorf("--hardware: not detect output: %w", err)
	}
	if hw.CPU.Model == "" {
		return schema.Hardware{}, fmt.Errorf("--hardware: missing cpu model; generate it with `inferometer detect --json`")
	}
	hw.Source = schema.HardwareImported
	return hw, nil
}

// pickBackend chooses the engine backend and records where it came from. Precedence: an explicit
// --engine-backend, then what the engine API reported, then the ggml libraries of the serving
// process (opt-in), then the launch command.
func pickBackend(flag, probe, libs, cmd string) (name, source string) {
	switch {
	case normalizeBackend(flag) != "":
		return normalizeBackend(flag), schema.BackendSourceFlag
	case normalizeBackend(probe) != "":
		return normalizeBackend(probe), schema.BackendSourceProbe
	case libs != "":
		return libs, schema.BackendSourceLibs
	case cmd != "":
		return cmd, schema.BackendSourceFlag
	}
	return "", ""
}

// reconcileBackendForGPU corrects a backend label the installed card cannot run: CUDA only exists
// on NVIDIA, so an engine that self-reports "cuda" while serving through HIP on an AMD card is a
// ROCm run (Strata's q4_lite build does this).
func reconcileBackendForGPU(backend string, hw schema.Hardware) string {
	if backend != "cuda" {
		return backend
	}
	for _, g := range hw.GPUs {
		if strings.EqualFold(strings.TrimSpace(g.Vendor), "amd") {
			return "rocm"
		}
	}
	return backend
}

func normalizeBackend(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	switch s {
	case "hip", "hipblas", "amd":
		return "rocm"
	case "vk":
		return "vulkan"
	}
	return s
}

// backendUnknownWarning is the detection warning a run carries when nothing identified its compute backend:
// the engine API stayed silent, and neither the user, the launch command nor a permitted look at the engine's process did.
// An empty backend must not silently become a "llama.cpp/" ranking group, so the run says so instead.
func backendUnknownWarning(backend string) string {
	if backend != "" {
		return ""
	}
	return "engine backend unknown: the engine API did not report it and nothing else named it, so this run is not ranked; pass --engine-backend " + strings.Join(knownBackends, "|") + ", or --inspect-process to look it up in the local engine process"
}

// gpuCheckFor returns the other-GPU-work check for a local engine on locally detected hardware, else nil
// (imported or remote hardware describes another machine's GPUs).
func gpuCheckFor(local bool, hw schema.Hardware) func(context.Context, *schema.Hardware, string) {
	if !local || hw.Source != schema.HardwareLocal {
		return nil
	}
	return gpuWorkCheck
}

// pcieRefreshFor returns the live PCIe link sampler for a local engine on locally detected hardware, else nil.
func pcieRefreshFor(local bool, hw schema.Hardware) func(context.Context, *schema.Hardware) {
	if !local || hw.Source != schema.HardwareLocal || pcieRefresh == nil {
		return nil
	}
	return pcieRefresh
}

// buildProvenance assembles run.provenance (audit trail, never aggregated): the embedded engine profile
// that matched, and in compare mode the verified manifest entry and the scrubbed argv that was executed.
// applyNgramQuant records the engram/ngram shard's dtype in engine.flags. It is engine configuration rather
// than a launch flag (some engines have no flag for it), so it travels with the run document and the gallery.
// Empty input leaves the field absent instead of guessing.
func applyNgramQuant(e *schema.EngineInfo, v string) {
	v = strings.ToLower(strings.TrimSpace(v))
	if v == "" {
		return
	}
	if e.Flags == nil {
		e.Flags = map[string]any{}
	}
	e.Flags["ngram_quant"] = v
}

// parseGPUIndices reads the --gpus value ("0,1") into the indices of hardware.gpus the engine used.
// An empty value means "every detected GPU" and yields nil, the historical behaviour.
func parseGPUIndices(s string, n int) ([]int, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	seen := make(map[int]bool)
	var out []int
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		idx, err := strconv.Atoi(part)
		if err != nil {
			return nil, fmt.Errorf("--gpus: %q is not an index", part)
		}
		if idx < 0 || idx >= n {
			return nil, fmt.Errorf("--gpus: %d is not a detected GPU (this machine reports %d)", idx, n)
		}
		if seen[idx] {
			return nil, fmt.Errorf("--gpus: %d is listed twice", idx)
		}
		seen[idx] = true
		out = append(out, idx)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("--gpus: no indices given")
	}
	return out, nil
}

const noTimeLimitHelp = "run the quick questions and the long tasks however long they are predicted to take (default: left out above 60 and 30 minutes)"

func buildProvenance(engineName string, o runOpts) *schema.Provenance {
	p := &schema.Provenance{LaunchArgv: provenance.ScrubArgv(o.launchArgv), LaunchContext: o.launchContext}
	if cat, err := data.Load(); err == nil {
		p.EngineProfile = provenance.Profile(cat, engineName)
	}
	if levels, err := parseDepths(o.depths); err == nil && (o.maxConcurrency > 0 || len(o.concurrency) > 0 || o.maxContext > 0 || len(levels) > 0) {
		p.Restrictions = &schema.Restrictions{MaxConcurrency: o.maxConcurrency, Concurrency: o.concurrency,
			MaxContext: o.maxContext, Depths: levels}
	}
	if p.EngineProfile == nil && p.LaunchArgv == nil && p.Restrictions == nil && p.LaunchContext == nil {
		return nil
	}
	return p
}

// servedModelSlug shapes a model name or served id into a catalog slug: the last path element, no
// .gguf, no "-00001-of-00002" shard suffix, lower case with single dashes.
func servedModelSlug(id string) string {
	s := strings.TrimSpace(id)
	if i := strings.LastIndexAny(s, `\/`); i >= 0 {
		s = s[i+1:]
	}
	s = strings.TrimSuffix(s, ".gguf")
	if i := strings.Index(strings.ToLower(s), "-00001-of-"); i > 0 {
		s = s[:i]
	}
	return manifest.NormalizeBaseModel(s)
}
