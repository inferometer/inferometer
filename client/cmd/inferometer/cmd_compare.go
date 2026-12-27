package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync/atomic"
	"text/tabwriter"
	"time"

	"github.com/google/uuid"
	"github.com/spf13/cobra"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/client/internal/model/precision"
	"github.com/inferometer/inferometer/client/internal/orchestrator"
	"github.com/inferometer/inferometer/client/internal/phases"
	"github.com/inferometer/inferometer/client/internal/provenance"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/schema"
)

type compareOpts struct {
	model, engines, profile, manifestSrc, outDir string
	sweep, yes                                   bool
	engineBin                                    map[string]string
	cooldown                                     time.Duration
	cacheDir                                     string
	ctxSize                                      int
	// engineChannel selects the engine version channel for every GitHub-release engine ("latest" or
	// "pinned"); engineRelease resolves every engine to one exact release tag (implies pinned). engineChannelSet
	// records whether the user passed the flag explicitly, so the manifest's per-engine channel wins
	// by default while an explicit flag overrides it.
	engineChannel    string
	engineChannelSet bool
	engineRelease    string
	// Pre-built reference pack (set by `refpack build --compare`). refPack is a local pack file; refKind is
	// "file" (scored only when refFileSHA matches the model file) or "base"; refPackID, when set, replaces
	// fidelity.reference.pack in the written runs (e.g. "local:<sha>"; the server relabels after consensus).
	refPack, refKind, refPackID, refFileSHA string
	// pick lets the user choose a subset of the eligible engines (interactive, ignored with --yes).
	pick bool
	// Sweep restrictions (suite 1.6), applied to every engine and recorded in provenance.
	maxConcurrency int
	noTimeLimit    bool
	concurrency    []int
	maxContext     int
	depths         []string
	runModelCode   bool
	// test hooks
	key           []byte
	readyInterval time.Duration
}

// manifestAdapter resolves a manifest engine to its catalog adapter without probing the endpoint.
// Compare launched the engine itself, so it knows the engine and must not run detection.
var manifestAdapter = adapters.ForEngine

// launchExtraArgs returns the catalog launch arguments the client must append to a compare launch:
// cache-disable flags (cache_control: launch) and required profile flags (e.g. --jinja for a model chat
// template). Args already present in the manifest template are omitted. The template stays verbatim in
// provenance; the appended args appear in engine.launch_cmd_raw, engine.flags and provenance.launch_argv.
func launchExtraArgs(e *manifest.Engine) []string {
	want := adapters.LaunchArgsForEngine(e.Engine)
	if len(want) == 0 {
		return nil
	}
	return runner.MissingLaunchArgs(e.Launch, want)
}

func init() {
	var o compareOpts
	cmd := &cobra.Command{
		Use:   "compare",
		Short: "Install, launch and benchmark several engines on one model (comparative mode)",
		Long: "Runs every eligible engine from the signed manifest sequentially on the same model and context size,\n" +
			"writes one run.json per engine/config (failures included, as data) and prints a comparison table.\n" +
			"All runs share a session_id.",
		RunE: func(cmd *cobra.Command, args []string) error {
			o.engineChannelSet = cmd.Flags().Changed("engine-channel") || o.engineRelease != ""
			return runCompare(cmd.Context(), cmd.InOrStdin(), cmd.OutOrStdout(), o)
		},
	}
	f := cmd.Flags()
	f.StringVar(&o.model, "model", "", "model file (GGUF) or directory (safetensors) (required)")
	f.StringVar(&o.engines, "engines", "", "comma-separated engine ids or engine names (default: all eligible)")
	f.StringVar(&o.profile, "profile", "standard", "quick | standard | full | reasoning")
	f.BoolVar(&o.sweep, "flag-sweep", false, "also run the manifest's flag grid (quick profile) for llama.cpp-family engines")
	f.BoolVar(&o.sweep, "sweep", false, "also run the manifest's flag grid (deprecated alias)")
	deprecatedFlag(cmd, "sweep", "flag-sweep")
	f.StringVar(&o.manifestSrc, "manifest", "", "signed manifest URL or file (default: <server>/manifest.json)")
	f.StringVar(&o.outDir, "out-dir", "inferometer-compare", "directory for run.json files")
	f.BoolVar(&o.yes, "yes", false, "assume yes for every prompt (install/launch, upload, questions)")
	f.StringToStringVar(&o.engineBin, "engine-bin", nil, "binary path for user-installed engines: id=/path (repeatable)")
	f.DurationVar(&o.cooldown, "cooldown", 20*time.Second, "pause between engines")
	f.StringVar(&o.cacheDir, "cache-dir", "", "engine cache directory (default: user cache dir)")
	f.IntVar(&o.ctxSize, "engine-ctx-size", 0, "context size for every engine (default: derived from the profile)")
	f.IntVar(&o.ctxSize, "ctx", 0, "context size for every engine (deprecated alias)")
	deprecatedFlag(cmd, "ctx", "engine-ctx-size")
	f.StringVar(&o.engineChannel, "engine-channel", "latest", "engine version channel: latest (newest stable release; default for manifest entries without a channel) | pinned (manifest pin)")
	f.StringVar(&o.engineRelease, "engine-release", "", "resolve every GitHub-release engine to this exact release tag (implies --engine-channel pinned)")
	f.StringVar(&o.engineRelease, "engine-ref", "", "resolve every GitHub-release engine to this exact release tag (deprecated alias)")
	deprecatedFlag(cmd, "engine-ref", "engine-release")
	f.IntVar(&o.maxConcurrency, "max-concurrency", 0, "cap the concurrency sweep at N, trimming an explicit --concurrency list too (0 = profile default)")
	f.IntSliceVar(&o.concurrency, "concurrency", nil, "explicit concurrency levels, e.g. 1,2,4 (default: profile); --max-concurrency still trims the list")
	f.Var((*tokenCount)(&o.maxContext), "max-context", "deepest context to test, e.g. 32768 or 32k; use it to shorten the depth tests on a slow machine; trims an explicit --depths list too (0 = as deep as the server allows)")
	f.StringSliceVar(&o.depths, "depths", nil, "explicit depth sweep, e.g. 0,4k,16k,256k (default: profile); --max-context still caps it")
	f.BoolVar(&o.runModelCode, "run-model-code", false, runModelCodeHelp)
	f.BoolVar(&o.noTimeLimit, taskgrade.NoTimeLimitFlag, false, noTimeLimitHelp)
	_ = cmd.MarkFlagRequired("model")
	rootCmd.AddCommand(cmd)
}

var slugRe = regexp.MustCompile(`[^a-zA-Z0-9._-]+`)

func fileSlug(s string) string { return strings.Trim(slugRe.ReplaceAllString(s, "_"), "_") }

func modelSlug(path string) string {
	b := filepath.Base(path)
	b = strings.TrimSuffix(b, filepath.Ext(b))
	return b
}

type compareRow struct {
	label, backend                string
	pp2048, pp512, tg128, tgd, st string
}

func runCompare(ctx context.Context, stdin io.Reader, w io.Writer, o compareOpts) error {
	if ctx == nil {
		ctx = context.Background()
	}
	br := bufio.NewReader(stdin)
	prof := schema.Profile(o.profile)
	switch prof {
	case schema.ProfileQuick, schema.ProfileStandard, schema.ProfileFull, schema.ProfileReasoning:
	default:
		return fmt.Errorf("unknown profile %q (quick|standard|full|reasoning)", o.profile)
	}
	format, err := orchestrator.DetectFormat(o.model)
	if err != nil {
		return fmt.Errorf("model: %w", err)
	}
	if format == orchestrator.FormatUnknown {
		return fmt.Errorf("cannot determine the model format of %s (expected a GGUF file or a safetensors directory)", filepath.Base(o.model))
	}
	// A local safetensors directory lets us read the real weight precision even
	// when the engine reports dtype "auto" and no quantization. Unknown stays
	// empty: the run then honestly says the precision was not recorded.
	quant := ""
	if format == orchestrator.FormatSafetensors {
		if prec, err := precision.Detect(o.model); err != nil {
			fmt.Fprintf(w, "warning: model precision: %v\n", err)
		} else if prec.Quant != "" {
			quant = prec.Quant
			fmt.Fprintf(w, "Model precision: %s (%s)\n", prec.Quant, prec.Source)
		}
	}
	channel := o.engineChannel
	if channel == "" {
		channel = manifest.ChannelLatest
	}
	if o.engineRelease != "" {
		channel = manifest.ChannelPinned
	}
	if channel != manifest.ChannelLatest && channel != manifest.ChannelPinned {
		return fmt.Errorf("unknown engine channel %q (latest|pinned)", channel)
	}
	src := manifestSource(o.manifestSrc, "")
	fo := manifest.FetchOptions{ClientVersion: version}
	if o.key != nil {
		fo.Key = o.key
	}
	m, err := manifest.Fetch(ctx, src, fo)
	if err != nil {
		return fmt.Errorf("manifest: %w", err)
	}
	var hw schema.Hardware
	if hardwareProbe != nil {
		hw = hardwareProbe(ctx)
	}
	var vendors []string
	minDriver, vramGB := "", 0.0
	for _, g := range hw.GPUs {
		vendors = append(vendors, g.Vendor)
		if g.Vendor == "nvidia" && g.Driver != "" && (minDriver == "" || manifest.CompareVersions(g.Driver, minDriver) < 0) {
			minDriver = g.Driver
		}
		if vramGB == 0 || g.VRAMGB < vramGB {
			vramGB = g.VRAMGB
		}
	}
	gpuVendor := ""
	if len(vendors) > 0 {
		gpuVendor = vendors[0]
	}
	lowVRAM := vramGB > 0 && fileOrDirSizeGB(o.model) > vramGB*0.8

	// select engines
	want := map[string]bool{}
	for _, s := range strings.Split(o.engines, ",") {
		if s = strings.TrimSpace(s); s != "" {
			want[strings.ToLower(s)] = true
		}
	}
	var chosen []*manifest.Engine
	for i := range m.Engines {
		e := &m.Engines[i]
		if len(want) > 0 && !want[strings.ToLower(e.ID)] && !want[strings.ToLower(e.Engine)] {
			continue
		}
		if ok, why := orchestrator.Eligible(e, format, orchestrator.Platform(), vendors, minDriver); !ok {
			if len(want) > 0 {
				fmt.Fprintf(w, "skip %s: %s\n", e.ID, why)
			}
			continue
		}
		if e.Install.Kind == manifest.KindSystem && o.engineBin[e.ID] == "" {
			fmt.Fprintf(w, "skip %s: user-installed engine; pass --engine-bin %s=/path/to/binary\n", e.ID, e.ID)
			continue
		}
		chosen = append(chosen, e)
	}
	if len(chosen) == 0 {
		return fmt.Errorf("no eligible engines for a %s model on %s", format, orchestrator.Platform())
	}
	if o.pick && !o.yes && len(chosen) > 1 {
		chosen, err = pickEngines(br, w, chosen)
		if err != nil {
			return err
		}
	}
	if o.refPack != "" {
		oldF, oldB := phases.ReferenceFilePack, phases.ReferencePack
		defer func() { phases.ReferenceFilePack, phases.ReferencePack = oldF, oldB }()
		if o.refKind == "file" {
			phases.ReferenceFilePack, phases.ReferenceFilePackSHA256 = o.refPack, ""
		} else {
			phases.ReferencePack = o.refPack
		}
	}
	depthLevels, err := parseDepths(o.depths)
	if err != nil {
		return err
	}
	launchCtx := schema.LaunchContext{Tokens: o.ctxSize, Reason: "--engine-ctx-size"}
	if o.ctxSize == 0 {
		launchCtx = chooseLaunchContext(prof, o.model, depthLevels, o.maxContext, hw.GPUs)
	} else if o.maxContext > 0 && o.maxContext < o.ctxSize {
		launchCtx = schema.LaunchContext{Tokens: o.maxContext, Reason: "--max-context"}
	}
	ctxSize := launchCtx.Tokens
	type job struct {
		e *manifest.Engine
		v orchestrator.Variant
		p schema.Profile
	}
	var jobs []job
	for _, e := range chosen {
		jobs = append(jobs, job{e, orchestrator.Variant{Label: ""}, prof})
		if o.sweep {
			for _, v := range orchestrator.SweepVariants(e, lowVRAM)[1:] {
				jobs = append(jobs, job{e, v, schema.ProfileQuick})
			}
		}
	}
	fmt.Fprintf(w, "Model: %s (%s), context %d (%s), profile %s\n", filepath.Base(o.model), format, ctxSize, launchCtx.Reason, o.profile)
	if o.engineChannelSet || o.engineRelease != "" {
		fmt.Fprintf(w, "Engine channel: %s%s\n", channel, refNote(o.engineRelease))
	} else {
		fmt.Fprintf(w, "Engine channel: manifest (default %s)\n", manifest.ChannelLatest)
	}
	fmt.Fprintf(w, "Plan: %d runs\n", len(jobs))
	for _, j := range jobs {
		fmt.Fprintf(w, "  %s  [%s]  %s\n", jobLabel(j.e, j.v), j.e.Install.Kind, j.p)
	}
	if !o.yes {
		fmt.Fprint(w, "This downloads engine builds and verifies them against the release's checksums (latest stable release by default). Continue? [y/N]: ")
		line, _ := br.ReadString('\n')
		if l := strings.ToLower(strings.TrimSpace(line)); l != "y" && l != "yes" {
			return errors.New("aborted")
		}
	}
	if prof == schema.ProfileFull {
		o.runModelCode = allowModelCode(br, w, runOpts{profile: o.profile, yes: o.yes, runModelCode: o.runModelCode})
	}
	if err := os.MkdirAll(o.outDir, 0o755); err != nil {
		return err
	}
	// Engines run in their own process group, so a signal reaches only this process: it must stop them itself. From here
	// on a signal ends the comparison, and Session.Run stops its engine on the way out. During a benchmark, Ctrl-C belongs
	// to that run, where it may end just the depth tests; onStop passes a full stop on.
	ctx, stop := context.WithCancel(ctx)
	defer stop()
	var benchmarking atomic.Bool
	defer onInterrupt(func() {
		if !benchmarking.Load() {
			fmt.Fprintln(w, "Stopping the comparison ...")
			stop()
		}
	})()
	defer onSignal(stop, endSignals()...)()
	session := uuid.NewString()
	installer := &orchestrator.Installer{CacheDir: o.cacheDir, SystemBin: o.engineBin, Ref: o.engineRelease,
		DefaultChannel: manifest.ChannelLatest}
	if o.engineChannelSet {
		installer.Channel = channel
	}
	sess := &orchestrator.Session{
		Installer: installer,
		Model:     o.model, Ctx: ctxSize, GPUVendor: gpuVendor, Cooldown: o.cooldown, Log: w,
		ReadyInterval: o.readyInterval, LaunchExtra: launchExtraArgs,
	}
	id := schema.ModelIdentity{BaseModel: modelSlug(o.model), Format: format, Quant: quant}
	var rows []compareRow
	for i, j := range jobs {
		if ctx.Err() != nil {
			break
		}
		label := jobLabel(j.e, j.v)
		out := filepath.Join(o.outDir, fileSlug(label)+".run.json")
		fmt.Fprintf(w, "\n=== [%d/%d] %s ===\n", i+1, len(jobs), label)
		started := time.Now().UTC()
		if i == len(jobs)-1 {
			sess.Cooldown = 0
		}
		lc := launchCtx
		if j.v.Label != "" && lc.BaseTokens > 0 && lc.BaseTokens < lc.Tokens {
			// flag-grid variants change KV types and batch sizes, which the fit estimate does not cover
			lc = schema.LaunchContext{Tokens: lc.BaseTokens, BaseTokens: lc.BaseTokens, Reason: "kept: flag-sweep variant"}
		}
		sess.Ctx = lc.Tokens
		var ran bool
		fail, err := sess.Run(ctx, j.e, j.v, func(ctx context.Context, l orchestrator.Launched) error {
			// compare launched this manifest entry: use its catalog adapter as-is. Never detect here —
			// look-alike engines (RustingStrata mimics llama.cpp's /props) would lose to detection.
			f, ok := manifestAdapter(j.e.Engine)
			if !ok {
				return fmt.Errorf("no catalog adapter for engine %q", j.e.Engine)
			}
			a := f(l.Endpoint, l.Model, engineHTTPClient(l.Endpoint))
			if o.refKind == "file" {
				// the run's model evidence must carry the file hash so kld.SelectPack picks the file pack
				a = &hashedAdapter{Adapter: a, sha: o.refFileSHA}
			}
			ro := runOpts{endpoint: l.Endpoint, profile: string(j.p), engineCmd: l.Cmdline, yes: true,
				adapter: a, engineName: j.e.Engine, manifestBackend: j.e.Backend,
				launchArgv: l.Argv, launchedModel: o.model, launchedPID: l.PID, launchedEnv: l.Env, modelID: l.Model,
				baseModel: id.BaseModel, quant: id.Quant, format: id.Format, out: out,
				maxConcurrency: o.maxConcurrency, concurrency: o.concurrency,
				maxContext: o.maxContext, depths: o.depths, partialAsError: true, launchContext: &lc,
				runModelCode: o.runModelCode, noTimeLimit: o.noTimeLimit, onStop: stop}
			os.Remove(out)
			ran = true
			benchmarking.Store(true)
			defer benchmarking.Store(false)
			return runBenchmark(ctx, nil, w, ro)
		})
		if err != nil {
			fmt.Fprintf(w, "interrupted: %v\n", err)
			break
		}
		res := installer.Resolution(j.e.ID)
		if res != nil && res.Fallback {
			fmt.Fprintf(w, "warning: %s\n", res.FallbackReason)
		} else if res != nil && res.Error != "" {
			fmt.Fprintf(w, "warning: %s: %s\n", j.e.ID, res.Error)
		}
		var run *schema.Run
		if ran && fail == nil {
			run, err = finishRun(out, session, m, j.e, label, res)
			if err != nil {
				fmt.Fprintf(w, "warning: %v\n", err)
				fail = &schema.Failure{Class: schema.FailCrash, LogTail: err.Error()}
			}
		}
		if run != nil && o.refPackID != "" && run.Fidelity != nil && run.Fidelity.Reference != nil {
			run.Fidelity.Reference.Pack = o.refPackID
			if werr := writeJSON(out, run); werr != nil {
				fmt.Fprintf(w, "warning: %v\n", werr)
			}
		}
		if fail != nil {
			// A crash in the last phases (depth/concurrency) still leaves a written partial run with
			// P0-P3/P5-P7. Keep it and attach the failure class instead of replacing it with a bare
			// failure document (suite 1.6): the earlier measurements are uploadable.
			if ran {
				if partial, perr := finishRun(out, session, m, j.e, label, res); perr == nil {
					partial.Complete = false
					partial.Failure = fail
					if werr := writeJSON(out, partial); werr != nil {
						fmt.Fprintf(w, "warning: %v\n", werr)
					}
					run = partial
					fmt.Fprintf(w, "FAILED: %s (partial data kept)\n", fail.Class)
					rows = append(rows, rowOf(label, j.e, run))
					continue
				}
			}
			run = failureRun(session, m, j.p, started, hw, j.e, j.v, id, fail)
			applyRelease(run, m, j.e, res)
			if run.Provenance == nil {
				run.Provenance = &schema.Provenance{}
			}
			run.Provenance.LaunchContext = &lc
			if werr := writeJSON(out, run); werr != nil {
				fmt.Fprintf(w, "warning: %v\n", werr)
			}
			fmt.Fprintf(w, "FAILED: %s\n", fail.Class)
		}
		rows = append(rows, rowOf(label, j.e, run))
	}
	printTable(w, rows)
	fmt.Fprintf(w, "\nsession %s; results in %s\nUpload: for f in %s/*.run.json; do inferometer upload \"$f\"; done  (defaults to https://api.inferometer.fyi)\n", session, o.outDir, o.outDir)
	return ctx.Err()
}

// hashedAdapter adds the locally computed model file hash to the probed model evidence.
type hashedAdapter struct {
	adapters.Adapter
	sha string
}

func (h *hashedAdapter) Probe(ctx context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	e, m, err := h.Adapter.Probe(ctx)
	if m.Evidence.FileSHA256 == "" {
		m.Evidence.FileSHA256 = h.sha
	}
	return e, m, err
}

// ReportsDrafting forwards the engine's answer.
func (h *hashedAdapter) ReportsDrafting(ctx context.Context) *bool {
	if r, ok := h.Adapter.(adapters.DraftingReporter); ok {
		return r.ReportsDrafting(ctx)
	}
	return nil
}

// pickEngines asks which of the eligible engines to run ("all", or numbers like "1,3").
func pickEngines(in *bufio.Reader, w io.Writer, chosen []*manifest.Engine) ([]*manifest.Engine, error) {
	fmt.Fprintln(w, "Eligible engines:")
	for i, e := range chosen {
		fmt.Fprintf(w, "  %d) %s (%s %s)\n", i+1, e.ID, e.Engine, e.Backend)
	}
	fmt.Fprint(w, "Run which? [all]: ")
	line, _ := in.ReadString('\n')
	line = strings.TrimSpace(line)
	if line == "" || strings.EqualFold(line, "all") {
		return chosen, nil
	}
	var out []*manifest.Engine
	for _, f := range strings.Split(line, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || n < 1 || n > len(chosen) {
			return nil, fmt.Errorf("invalid selection %q", f)
		}
		out = append(out, chosen[n-1])
	}
	return out, nil
}

func jobLabel(e *manifest.Engine, v orchestrator.Variant) string {
	if v.Label == "" {
		return e.ID
	}
	return e.ID + " " + v.Label
}

func fileOrDirSizeGB(p string) float64 {
	var n int64
	_ = filepath.Walk(p, func(_ string, fi os.FileInfo, err error) error {
		if err == nil && !fi.IsDir() {
			n += fi.Size()
		}
		return nil
	})
	return float64(n) / (1 << 30)
}

// finishRun marks a completed run as part of the compare session.
func finishRun(path, session string, m *manifest.Manifest, e *manifest.Engine, label string, res *orchestrator.ReleaseResolution) (*schema.Run, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("run output missing: %w", err)
	}
	var r schema.Run
	if err := json.Unmarshal(b, &r); err != nil {
		return nil, err
	}
	r.SessionID, r.Mode = &session, schema.ModeCompare
	if mp := provenance.Manifest(m, e); mp != nil {
		if r.Provenance == nil {
			r.Provenance = &schema.Provenance{}
		}
		r.Provenance.Manifest = mp
	}
	if e.Backend != "" {
		// compare launched this manifest build: its declared backend is authoritative.
		r.Engine.Backend, r.Engine.BackendSource = e.Backend, schema.BackendSourceManifest
	}
	r.Engine.Name = e.Engine
	applyRelease(&r, m, e, res)
	return &r, writeJSON(path, &r)
}

// applyRelease records how the engine version was chosen: the resolved release in engine.version and
// the existing source tag/ref fields, the channel and resolution in audit-only provenance, and any
// fallback in the run's detection warnings.
func applyRelease(r *schema.Run, m *manifest.Manifest, e *manifest.Engine, res *orchestrator.ReleaseResolution) {
	if r == nil || res == nil {
		return
	}
	if r.Provenance == nil {
		r.Provenance = &schema.Provenance{}
	}
	if r.Provenance.Manifest == nil {
		r.Provenance.Manifest = provenance.Manifest(m, e)
	}
	if mp := r.Provenance.Manifest; mp != nil {
		if mp.Engine == nil {
			mp.Engine = &schema.ManifestEngineProvenance{ID: e.ID, Pin: e.Install.Pin, InstallKind: e.Install.Kind,
				LaunchTemplate: e.Launch, ReadyPath: e.Ready.HTTPGet}
		}
		mp.Engine.Channel = res.Channel
		mp.Engine.ResolvedTag = res.Tag
		mp.Engine.ResolvedVersion = res.Version
		mp.Engine.ResolvedCommit = res.Commit
		mp.Engine.ChecksumSource = res.ChecksumSource
		mp.Engine.Fallback = res.Fallback
		mp.Engine.FallbackReason = res.FallbackReason
	}
	if res.OverridesVersion() && res.Version != "" {
		r.Engine.Version = res.Version
	}
	if res.ReleaseDate != "" && r.Engine.ReleaseDate == "" {
		r.Engine.ReleaseDate = res.ReleaseDate
	}
	if res.Tag != "" {
		r.Engine.SourceTag = res.Tag
	}
	if res.Commit != "" {
		if r.Engine.Commit == "" {
			r.Engine.Commit = res.Commit
		}
		if r.Engine.SourceRef == "" {
			r.Engine.SourceRef = res.Commit
		}
	}
	if res.Fallback {
		r.Hardware.DetectionWarnings = append(r.Hardware.DetectionWarnings, "engine "+e.ID+": "+res.FallbackReason)
	} else if res.Error != "" {
		r.Hardware.DetectionWarnings = append(r.Hardware.DetectionWarnings, "engine "+e.ID+": "+res.Error)
	}
}

func refNote(ref string) string {
	if ref == "" {
		return ""
	}
	return " (ref " + ref + ")"
}

func failureRun(session string, m *manifest.Manifest, p schema.Profile, started time.Time, hw schema.Hardware, e *manifest.Engine, v orchestrator.Variant, id schema.ModelIdentity, f *schema.Failure) *schema.Run {
	backendSource := ""
	if e.Backend != "" {
		backendSource = schema.BackendSourceManifest
	}
	return &schema.Run{
		SchemaVersion: schema.SchemaVersion, SuiteVersion: schema.SuiteVersion,
		Client:    schema.ClientInfo{Version: version, OS: runtime.GOOS, Arch: runtime.GOARCH},
		SessionID: &session, Mode: schema.ModeCompare, Profile: p, StartedAt: started,
		DurationS: time.Since(started).Seconds(), Hardware: hw,
		Engine: schema.EngineInfo{Name: e.Engine, Backend: e.Backend, BackendSource: backendSource, WrapperChain: []schema.WrapperLink{}, LaunchCmdRaw: sanitizeCmd(e.Launch + " " + v.Args)},
		Model:  schema.ModelInfo{UserConfirmed: &id},
		Perf:   []schema.PerfResult{}, Concurrency: []schema.ConcurrencyResult{}, Scenarios: []schema.ScenarioResult{},
		Skips: []schema.Skip{}, Failure: f,
		Provenance: manifestOnly(m, e),
	}
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

func rowOf(label string, e *manifest.Engine, r *schema.Run) compareRow {
	row := compareRow{label: label, backend: e.Backend, pp2048: "-", pp512: "-", tg128: "-", tgd: "-", st: "ok"}
	if r == nil {
		row.st = "interrupted"
		return row
	}
	if r.Engine.Backend != "" {
		row.backend = r.Engine.Backend
	}
	if r.Failure != nil {
		row.st = "failed: " + r.Failure.Class
		return row
	}
	if !r.Complete {
		row.st = "partial"
	}
	for _, p := range r.Perf {
		if p.Skipped != nil {
			continue
		}
		switch p.Test {
		case "pp2048":
			if p.PP != nil {
				row.pp2048 = fmt.Sprintf("%.1f", p.PP.Median)
			}
		case "pp512":
			if p.PP != nil {
				row.pp512 = fmt.Sprintf("%.1f", p.PP.Median)
			}
		case "tg128":
			if p.TG != nil {
				row.tg128 = fmt.Sprintf("%.1f", p.TG.Median)
			}
		case "tg128@d4096":
			if p.TG != nil {
				row.tgd = fmt.Sprintf("%.1f", p.TG.Median)
			}
		}
	}
	// Headline prefill is pp2048; mark an older run's pp512 fallback as estimated.
	if row.pp2048 == "-" && row.pp512 != "-" {
		row.pp2048 = row.pp512 + "*"
	}
	return row
}

func printTable(w io.Writer, rows []compareRow) {
	fmt.Fprintln(w, "\nComparison (tokens/s)")
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "engine\tbackend\tpp2048\tpp512\ttg128\ttg@d4096\tstatus")
	estimated := false
	for _, r := range rows {
		estimated = estimated || strings.HasSuffix(r.pp2048, "*")
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\n", r.label, r.backend, r.pp2048, r.pp512, r.tg128, r.tgd, r.st)
	}
	tw.Flush()
	if estimated {
		fmt.Fprintln(w, "* pp2048 was not measured by this run; showing the pp512 result.")
	}
}

// manifestOnly is the provenance of a run that failed before producing a document: just the manifest entry.
func manifestOnly(m *manifest.Manifest, e *manifest.Engine) *schema.Provenance {
	if mp := provenance.Manifest(m, e); mp != nil {
		return &schema.Provenance{Manifest: mp}
	}
	return nil
}
