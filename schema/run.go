// Package schema defines the Inferometer submission document (run.json).
// These structs are the single source of truth (ARCHITECTURE D7); JSON Schema and
// TypeScript types are generated from them. See docs/DATA_MODEL.md §1.
package schema

import (
	"bytes"
	"encoding/json"
	"math"
	"regexp"
	"strings"
	"time"
)

const (
	SchemaVersion = 1
	// 2.0: task suite 2 (BENCHMARK_SPEC §8, §12): new task items, whole replies uploaded and graded, a complete fixed
	// set required for a published score. Perf, oracle and canary prompts are unchanged.
	// 1.10: P8 distributable qbench accuracy suite (accuracy section, BENCHMARK_SPEC §8.5) in
	// the full profile. Additive and optional, so schema_version stays 1. 1.9: trace task grading
	// ignores whitespace from this version on; suite/tasks.GradeAt keeps the strict 1.8 comparison
	// for regrading older runs (BENCHMARK_SPEC §8.3, §12). 1.8: benchinfo engine
	// self-report and task-suite coverage gating. 1.7: task grading records the answer channel and grades
	// reasoning_content when the engine leaves content empty (§8.3, §12). 1.6: the risky deep-context and
	// concurrency sweeps run last, with a VRAM preflight, ascending staircase and engine-configured slot
	// limits (§6.3, §6.4, §12). 1.5: steady-state P2 warmup and the depth-0 / noisy-rep rules (§6.2, §6.3);
	// quick uses 3 base reps. 1.4: prompt-cache prevention is the default (§5, §12): engine cache
	// switches/salts are always set for perf requests, resident engines must be launched with their
	// cache-disable flag, and a nonce is the last-resort fallback. Detection (cache_hit) stays as the
	// self-check. 1.3: measurement-validity fields (other GPU work, cache-miss verification, percentile
	// validity + CIs, repeatability, peak in-flight, foreign-traffic checks, task harness errors, template
	// checks). All additive and optional, so SchemaVersion stays 1. 1.2: canary prompts redesigned around
	// seeded high-entropy content with output validity gates (additive: only fidelity.canaries changes).
	// 1.1: seeded challenge items + canary prompts.
	SuiteVersion = "2.0"
	// MaxDocBytes is the decompressed size cap for a submission.
	MaxDocBytes = 16 << 20
	// MaxOutputBytes caps each oracle, canary, accuracy and task output text.
	MaxOutputBytes = 2048
	// MaxLongReplyBytes caps the reply of one round of a long task. It holds a whole reply at the largest token limit; a
	// longer one keeps its end (LongRound.Clipped).
	MaxLongReplyBytes = 16384
	// MaxCheckTextBytes caps each text of an engine check: a reply, and the arguments of one tool call.
	MaxCheckTextBytes = 4096
)

type Mode string

// Hardware sources.
const (
	HardwareLocal    = "local"
	HardwareImported = "imported"
	HardwareRemote   = "remote"
)

const (
	ModeRun     Mode = "run"
	ModeCompare Mode = "compare"
	// ModePelican is the single-prompt SVG canary. It is a submission so it has an ID, hardware and timing, but
	// it is not a benchmark run: it has no perf/concurrency/task sweep and is excluded from rankings.
	ModePelican Mode = "pelican"
)

type Profile string

const (
	ProfileQuick    Profile = "quick"
	ProfileStandard Profile = "standard"
	ProfileFull     Profile = "full"
	// ProfileReasoning keeps the engine's thinking/reasoning controls enabled (P-09).
	ProfileReasoning Profile = "reasoning"
	// ProfilePelican is the profile of a ModePelican canary.
	ProfilePelican Profile = "pelican"
)

// SkipReason values (BENCHMARK_SPEC §6, §10).
const (
	SkipCtx         = "ctx"
	SkipSlots       = "slots"
	SkipBudget      = "budget"
	SkipUnsupported = "unsupported"
	SkipError       = "error"
	// SkipVRAM marks a concurrency level or depth that a conservative memory preflight says will not fit.
	SkipVRAM = "vram"
	// SkipEngineLimit marks levels/deeper depths after the engine failed at one: the engine's own limit,
	// not a harness failure (BENCHMARK_SPEC §6.3, §6.4).
	SkipEngineLimit = "engine_limit"
	// SkipRestricted marks a level excluded by the user (--max-concurrency, or ending the depth sweep with Ctrl-C).
	SkipRestricted = "restricted"
	// SkipSlowPrefill marks depths early suite 2.0 clients did not run because prefill was below 100 tok/s. It stays
	// readable; clients no longer write it.
	SkipSlowPrefill = "slow_prefill"
	// SkipDepthNotReached marks a depth whose request finished but whose prompt the engine did not process in
	// full (it reported fewer prompt tokens than were sent, or none), so there is no measurement at that depth.
	SkipDepthNotReached = "depth_not_reached"
	// SkipTooShort and SkipThinking mark a kind of text (Run.TextSpeed) whose reply could not be used. SkipThinking also marks the
	// quick questions of a model that always thinks first (Tasks.Skipped).
	SkipTooShort = "too_short"
	SkipThinking = "thinking"
	// SkipTooSlow marks long tasks that would take more than half an hour at the measured speed.
	SkipTooSlow = "too_slow"
)

// Failure classes (BENCHMARK_SPEC §11).
const (
	FailInstall          = "install_failed"
	FailLoad             = "load_failed"
	FailOOM              = "oom"
	FailUnsupportedArch  = "unsupported_arch"
	FailUnsupportedModel = "unsupported_model"
	FailCrash            = "crash"
	FailTimeout          = "timeout"
	// FailHarness marks a run that failed because of the benchmark harness or its configuration, not because
	// the engine is unreliable or unsupported (for example, launching an engine with a flag it does not
	// support, or pairing a model with an engine that cannot run it). It is assigned by server-side curation;
	// clients never emit it. Such runs stay visible on their run page but are excluded from support and
	// reliability verdicts and from engine failure counts.
	FailHarness = "harness_error"
)

// Run is the full submission document.
type Run struct {
	SchemaVersion int        `json:"schema_version"`
	SuiteVersion  string     `json:"suite_version"`
	Client        ClientInfo `json:"client"`
	Challenge     *Challenge `json:"challenge,omitempty"`
	SessionID     *string    `json:"session_id"`
	Mode          Mode       `json:"mode"`
	Profile       Profile    `json:"profile"`
	StartedAt     time.Time  `json:"started_at"`
	DurationS     float64    `json:"duration_s"`
	// EngineBusyS is the wall time during which at least one engine request was in flight (all phases,
	// overlapping requests counted once). Used by the server's duration-consistency check.
	EngineBusyS *float64 `json:"engine_busy_s,omitempty"`
	Complete    bool     `json:"complete"`
	// CacheBuster records how the harness forced prompt-cache misses beyond the engine's own control:
	// "nonce" (a fresh per-request nonce was added). Empty means the engine's own switch/salt or launch
	// flag was enough, or the engine reports no cached tokens. "nonce" can coexist with a launch flag
	// (RustingStrata: --cache-ram 0 is necessary but not sufficient).
	CacheBuster string              `json:"cache_buster,omitempty"`
	Hardware    Hardware            `json:"hardware"`
	Microbench  *Microbench         `json:"microbench,omitempty"`
	Engine      EngineInfo          `json:"engine"`
	Model       ModelInfo           `json:"model"`
	Perf        []PerfResult        `json:"perf"`
	Concurrency []ConcurrencyResult `json:"concurrency"`
	// ConcurrencyPlan and DepthPlan record the memory preflight and the staircase decision for every
	// level/depth, so a skipped or failed sweep is explainable (suite 1.6, BENCHMARK_SPEC §6.3, §6.4).
	ConcurrencyPlan []ConcurrencyPlan `json:"concurrency_plan,omitempty"`
	DepthPlan       []DepthPlan       `json:"depth_plan,omitempty"`
	// DepthStop says why the deep-context sweep ended before its deepest level (suite 2.0). Absent when every
	// level was measured, or the profile has no sweep.
	DepthStop *DepthStop       `json:"depth_stop,omitempty"`
	Scenarios []ScenarioResult `json:"scenarios"`
	Fidelity  *Fidelity        `json:"fidelity,omitempty"`
	Tasks     *Tasks           `json:"tasks,omitempty"`
	LongTasks *LongTasks       `json:"long_tasks,omitempty"` // suite 2.0, BENCHMARK_SPEC §8.2
	// Accuracy is the P8 distributable qbench accuracy phase (BENCHMARK_SPEC §8.5), present in full runs.
	Accuracy *Accuracy `json:"accuracy,omitempty"`
	// TextSpeed is the decode speed of three fixed replies, one per kind of text (suite 2.0, BENCHMARK_SPEC §6.7).
	// Always in full runs; in standard runs only when the engine drafts. The replies themselves are not recorded.
	TextSpeed []TextSpeed `json:"text_speed,omitempty"`
	// EngineChecks are the replies to the graded engine checks (suite 2.0, BENCHMARK_SPEC §6.5). They carry no verdict:
	// client, server and site all grade them with suite/checks.
	EngineChecks []EngineCheck `json:"engine_checks,omitempty"`
	// Pelican is present exactly when mode is pelican: the fixed-prompt SVG canary result.
	Pelican          *PelicanResult    `json:"pelican,omitempty"`
	TelemetrySummary *TelemetrySummary `json:"telemetry_summary,omitempty"`
	Skips            []Skip            `json:"skips"`
	Failure          *Failure          `json:"failure"`
	// Provenance is an audit trail of what the client executed. Never used for aggregation or ranking.
	Provenance *Provenance `json:"provenance,omitempty"`
}

// ---------- Provenance (BENCHMARK_SPEC §11; audit only) ----------

// Provenance records exactly which declarative engine profile, signed manifest entry and launch argv a run
// used. All fields are optional; absent means the client had nothing to record (e.g. no profile matched, or
// plain `run` mode, which executes no engine). It is additive to schema v1 and never aggregated.
type Provenance struct {
	EngineProfile *ProfileProvenance  `json:"engine_profile,omitempty"`
	Manifest      *ManifestProvenance `json:"manifest,omitempty"` // compare mode only
	// LaunchArgv is the argv the client executed, with every path reduced to its base name (as launch_cmd_raw).
	LaunchArgv []string `json:"launch_argv,omitempty"`
	// LaunchContext records the context size compare mode launched the engine with and why (suite 2.0, §11).
	LaunchContext *LaunchContext `json:"launch_context,omitempty"`
	// Restrictions records user caps on the sweeps (--max-concurrency, --concurrency, --max-context,
	// --depths). A restricted run is valid for the levels it ran; absent levels are not failures.
	Restrictions *Restrictions `json:"restrictions,omitempty"`
}

// LaunchContext is the context size compare mode chose for an engine launch.
type LaunchContext struct {
	Tokens     int     `json:"tokens"`                // what the engine was launched with
	BaseTokens int     `json:"base_tokens,omitempty"` // the profile's value before any raise
	EstGB      float64 `json:"est_gb,omitempty"`      // estimated VRAM need at the largest context considered
	BudgetGB   float64 `json:"budget_gb,omitempty"`   // VRAM the estimate was compared with
	Reason     string  `json:"reason"`
}

// Restrictions are the user-imposed sweep limits recorded in provenance (suite 1.6).
type Restrictions struct {
	MaxConcurrency int   `json:"max_concurrency,omitempty"`
	Concurrency    []int `json:"concurrency,omitempty"`
	MaxContext     int   `json:"max_context,omitempty"`
	Depths         []int `json:"depths,omitempty"`
}

// ProfileProvenance identifies the data/engines/<id>.yaml profile (embedded in the client) that drove the run.
type ProfileProvenance struct {
	ID     string `json:"id"`
	SHA256 string `json:"sha256"` // lowercase hex sha256 of the exact YAML bytes
}

// ManifestProvenance identifies the signed manifest that verified and the entry that was used (compare mode).
type ManifestProvenance struct {
	SHA256       string                    `json:"sha256"`                  // sha256 of the manifest bytes as verified
	KeyID        string                    `json:"key_id"`                  // first 16 hex of sha256(public key) that verified it
	SuiteVersion string                    `json:"suite_version,omitempty"` // as stated by the manifest
	Engine       *ManifestEngineProvenance `json:"engine,omitempty"`
}

// ManifestEngineProvenance is the manifest engine entry as used (public release facts).
type ManifestEngineProvenance struct {
	ID             string                    `json:"id"`
	Pin            string                    `json:"pin,omitempty"`
	InstallKind    string                    `json:"install_kind,omitempty"`
	Assets         []ManifestAssetProvenance `json:"assets,omitempty"`
	LaunchTemplate string                    `json:"launch_template,omitempty"` // with {bin}/{model} placeholders, not resolved
	ReadyPath      string                    `json:"ready_path,omitempty"`
	// Version resolution (compare mode, github_release). Channel is "latest" or "pinned"; ResolvedTag
	// is the release actually installed (the manifest pin when Fallback is true). These are audit-only
	// and additive: they never change what is measured.
	Channel         string `json:"channel,omitempty"`
	ResolvedTag     string `json:"resolved_tag,omitempty"`
	ResolvedVersion string `json:"resolved_version,omitempty"`
	ResolvedCommit  string `json:"resolved_commit,omitempty"`
	ChecksumSource  string `json:"checksum_source,omitempty"`
	Fallback        bool   `json:"fallback,omitempty"`
	FallbackReason  string `json:"fallback_reason,omitempty"`
}

type ManifestAssetProvenance struct {
	Name   string `json:"name"`
	SHA256 string `json:"sha256"`
}

// Limits for Provenance.LaunchArgv.
const (
	MaxLaunchArgv    = 256
	MaxLaunchArgvLen = 1024
)

type ClientInfo struct {
	Version   string `json:"version"`
	OS        string `json:"os"`
	Arch      string `json:"arch"`
	InstallID string `json:"install_id"`
	// BuildHash is the hex sha256 of the client executable; Pubkey is the install's base64 ed25519
	// public key. Both are self-reported labels, not proof (ARCHITECTURE §6, upload signing).
	BuildHash string `json:"build_hash,omitempty"`
	Pubkey    string `json:"pubkey,omitempty"`
	// Commit/Modified/GoVersion come from the binary's embedded Go build info (vcs.revision,
	// vcs.modified, runtime version). Self-reported like BuildHash.
	Commit    string `json:"commit,omitempty"`
	Modified  bool   `json:"modified,omitempty"`
	GoVersion string `json:"go_version,omitempty"`
}

// Challenge binds a run to a server challenge (POST /v1/challenges). Seed selects the run's
// randomized task items (suite/tasks SeededItems). Absent = "unchallenged".
type Challenge struct {
	ID   string `json:"id"`
	Seed uint64 `json:"seed"`
}

// MaxChallengeSeed keeps seeds exactly representable in JSON numbers (JS clients, the web UI).
const MaxChallengeSeed = 1<<53 - 1

// ---------- Hardware ----------

type Hardware struct {
	// Source says where these facts come from: "local" (engine runs on the benchmarking machine),
	// "imported" (`inferometer detect --json` run on the engine host, passed with --hardware), or
	// "remote" (engine ran on another machine and no hardware was supplied: shown as "run remotely",
	// excluded from hardware rankings).
	Source            string            `json:"source,omitempty"`
	Fingerprint       string            `json:"fingerprint"`
	CPU               CPU               `json:"cpu"`
	RAM               RAM               `json:"ram"`
	GPUs              []GPU             `json:"gpus"`
	OS                OSInfo            `json:"os"`
	Runtimes          map[string]string `json:"runtimes,omitempty"` // cuda_driver (max CUDA the driver supports), cuda_toolkit, rocm, vulkan, metal, oneapi
	Laptop            *bool             `json:"laptop,omitempty"`
	DetectionWarnings []string          `json:"detection_warnings"`
}

type CPU struct {
	Vendor    string   `json:"vendor"`
	Model     string   `json:"model"`
	Cores     int      `json:"cores"`
	Threads   int      `json:"threads"`
	BaseMHz   int      `json:"base_mhz,omitempty"`
	BoostMHz  int      `json:"boost_mhz,omitempty"`
	L3MB      float64  `json:"l3_mb,omitempty"`
	ISA       []string `json:"isa,omitempty"`        // avx2, avx512f, amx, neon, sve...
	Sockets   int      `json:"sockets,omitempty"`    // physical CPU packages (multi-socket servers); Model is per socket
	NUMANodes int      `json:"numa_nodes,omitempty"` // NUMA nodes visible to the OS
	PCores    int      `json:"p_cores,omitempty"`    // hybrid CPUs: performance cores (Intel P / Apple P)
	ECores    int      `json:"e_cores,omitempty"`    // hybrid CPUs: efficiency cores
	// CPUID is the stable silicon identity (CPUID leaf-1 family/model/stepping on x86). Model above is the
	// marketing name and stays the human label; CPUID is the key the server matches on. nil/zero on parts
	// that do not expose it (e.g. Apple silicon) and on runs that predate this field, which fall back to
	// the normalized name. omitempty keeps old run documents valid.
	CPUID *CPUID `json:"cpuid,omitempty"`
}

// CPUID is the per-vendor silicon identifier. Family/Model/Stepping are the raw decimal CPUID leaf-1
// values (e.g. AMD Zen 2 "Matisse" = family 23, model 49). All zero means unknown.
type CPUID struct {
	Family   int `json:"family"`
	Model    int `json:"model"`
	Stepping int `json:"stepping"`
}

type RAM struct {
	TotalGB  float64 `json:"total_gb"`
	Type     string  `json:"type,omitempty"` // DDR4, DDR5, LPDDR5X, unified
	SpeedMTs int     `json:"speed_mts,omitempty"`
	Channels int     `json:"channels,omitempty"`
	DIMMs    int     `json:"dimms,omitempty"`
}

type GPU struct {
	Index       int       `json:"index"`
	Vendor      string    `json:"vendor"` // nvidia, amd, intel, apple
	Name        string    `json:"name"`
	PCIID       string    `json:"pci_id,omitempty"`    // "10de:2684" lowercase hex
	SubsysID    string    `json:"subsys_id,omitempty"` // "1043:88e2"
	VRAMGB      float64   `json:"vram_gb"`
	Driver      string    `json:"driver,omitempty"`
	Compute     string    `json:"compute,omitempty"` // CUDA cc "8.9", AMD gfx target "gfx1201", Apple family
	PCIe        *PCIeLink `json:"pcie,omitempty"`
	PowerLimitW float64   `json:"power_limit_w,omitempty"`
	Integrated  bool      `json:"integrated,omitempty"`
	// OtherComputeProcesses is the number of compute processes on this GPU other than the engine's own
	// (BENCHMARK_SPEC §2.1, suite 1.3): the highest count seen before P2 and before P6. Only a count, never
	// names, ids or paths. Absent = not measured (see detection_warnings); 0 = measured, none.
	OtherComputeProcesses *int `json:"other_compute_processes,omitempty"`
}

type PCIeLink struct {
	GenCur   int `json:"gen_cur,omitempty"`
	WidthCur int `json:"width_cur,omitempty"`
	GenMax   int `json:"gen_max,omitempty"`
	WidthMax int `json:"width_max,omitempty"`
}

type OSInfo struct {
	Name      string `json:"name"`
	Version   string `json:"version,omitempty"`
	Kernel    string `json:"kernel,omitempty"`
	WSL       bool   `json:"wsl"`
	Container bool   `json:"container"`
}

// ---------- Microbench (BENCHMARK_SPEC §3) ----------

type Microbench struct {
	RAMReadGBs     *float64 `json:"ram_read_gbs,omitempty"`
	RAMWriteGBs    *float64 `json:"ram_write_gbs,omitempty"`
	RAMCopyGBs     *float64 `json:"ram_copy_gbs,omitempty"`
	RAMLatencyNs   *float64 `json:"ram_latency_ns,omitempty"`
	VRAMReadGBs    *float64 `json:"vram_read_gbs,omitempty"`
	VRAMCopyGBs    *float64 `json:"vram_copy_gbs,omitempty"`
	H2DGBs         *float64 `json:"h2d_gbs,omitempty"`
	D2HGBs         *float64 `json:"d2h_gbs,omitempty"`
	FP16TFLOPS     *float64 `json:"fp16_tflops,omitempty"`
	Tool           string   `json:"tool,omitempty"`
	GPUMicroSource string   `json:"gpu_micro_source,omitempty"` // "ibgpu" | "" (missing)
}

// ---------- Engine (BENCHMARK_SPEC §2.2, §2.4) ----------

type EngineInfo struct {
	Name    string `json:"name"`
	Version string `json:"version,omitempty"`
	Commit  string `json:"commit,omitempty"`
	// ReleaseDate is the upstream release's publication date (RFC3339 date, YYYY-MM-DD) when the engine was
	// installed from a resolved GitHub release (latest channel, --engine-release, or a fallback). It is empty for
	// pure manifest-pinned installs and local builds, where no release was resolved. Additive metadata: it
	// does not change schema_version or suite_version.
	ReleaseDate string `json:"release_date,omitempty"`
	Backend     string `json:"backend,omitempty"` // cuda, rocm, vulkan, metal, sycl, cpu
	// BackendSource records how Backend was determined: probe (engine API), libs (names of the
	// ggml-<backend> libraries next to the serving executable, read only with the user's permission or for an
	// engine that compare started), flag (--engine-backend or the launch command), user (typed in
	// the confirm step) or manifest (compare: the launched entry's declared backend). Empty when Backend
	// is empty or the run predates this field.
	BackendSource string        `json:"backend_source,omitempty"`
	WrapperChain  []WrapperLink `json:"wrapper_chain"` // outermost first, e.g. ollama -> llama.cpp
	DetectedBy    string        `json:"detected_by,omitempty"`
	NCtx          int           `json:"n_ctx,omitempty"`
	Slots         int           `json:"slots,omitempty"`
	// GPULayersFrac is the fraction of the model's weights resident in GPU memory, in 0..1. It is nil when the
	// engine cannot report it without guessing, and 0 means nothing is on the GPU (CPU-only decode) — not
	// "fully offloaded". Additive metadata: it does not change schema_version or suite_version.
	GPULayersFrac *float64 `json:"gpu_layers_frac,omitempty"`
	// GPUsUsed lists the indices (Hardware.GPUs[].Index) of the GPUs the engine actually used for inference.
	// Empty means every detected GPU, the historical assumption; set it when a multi-GPU machine runs a
	// single-card engine, so the run is not grouped with (or given the summed VRAM of) cards it never touched.
	// Additive metadata: it does not change schema_version or suite_version.
	GPUsUsed     []int          `json:"gpus_used,omitempty"`
	LaunchCmdRaw string         `json:"launch_cmd_raw,omitempty"`
	Flags        map[string]any `json:"flags,omitempty"`       // canonical keys (SPEC §2.4)
	FlagsExtra   map[string]any `json:"flags_extra,omitempty"` // unknown flags
	SpecDecoding bool           `json:"spec_decoding"`
	// Drafting is how the client knows whether the engine drafted. Readers must not use it in place of SpecDecoding, which
	// is the answer; package suite/drafting has the one rule that turns evidence into that answer.
	Drafting         *Drafting `json:"drafting,omitempty"`
	LogprobSemantics string    `json:"logprob_semantics,omitempty"` // raw | post_sampling | unknown
	// Runtimes the engine itself uses (vs Hardware.Runtimes = what the system/driver supports), e.g.
	// cuda_runtime "12.9.79", cublas "12.9.1.4", hip "6.4.1". From --engine-runtime or opt-in process inspection.
	Runtimes map[string]string `json:"runtimes,omitempty"`
	// SourceURL is the public repository (often a fork) the engine was built from, as given by the user.
	SourceURL string `json:"source_url,omitempty"`
	// SourceBranch is the branch of SourceURL that was built (e.g. a feature branch on a fork).
	SourceBranch string `json:"source_branch,omitempty"`
	// SourceTag is the tag of the build: exact tag if HEAD is tagged, else `git describe` form
	// (e.g. "v0.2.22-5-g6e61054"), so fork builds have a readable version.
	SourceTag string `json:"source_tag,omitempty"`
	// SourceRef is the commit of SourceURL that was built.
	SourceRef string `json:"source_ref,omitempty"`
	// SourceDirty: the build tree had uncommitted changes (only known when auto-detected).
	SourceDirty bool `json:"source_dirty,omitempty"`
}

// Drafting is the evidence about speculative decoding in one run.
type Drafting struct {
	State string `json:"state"`        // on | off | unknown
	By    string `json:"by,omitempty"` // counts | engine | command, what settled it; empty when unknown
	// Reported is what the engine's own API or /benchinfo says; absent when it says nothing.
	Reported *bool `json:"reported,omitempty"`
	// Counts adds up the draft counts of every reply that had them, also when they are 0; absent when none had.
	Counts *DraftCounts `json:"counts,omitempty"`
	// Suspected is set when drafting is not known and the decode speed followed the kind of text, as it does with
	// drafting. It is a hint for readers and never makes a run count as drafting.
	Suspected *DraftingSuspicion `json:"suspected,omitempty"`
}

// DraftingSuspicion is what was seen: the same direction of speeds in the long tasks and in the fixed test.
type DraftingSuspicion struct {
	Tasks SpeedGap `json:"tasks"` // fastest and slowest long task, at the same number of replies at once
	Texts SpeedGap `json:"texts"` // fastest and slowest kind of text in the fixed test
}

// SpeedGap is the decode speed, in tokens per second, of the fastest and the slowest kind of text.
type SpeedGap struct {
	Fast   string  `json:"fast"`
	FastTG float64 `json:"fast_tg"`
	Slow   string  `json:"slow"`
	SlowTG float64 `json:"slow_tg"`
}

// Values of Drafting.State and Drafting.By.
const (
	DraftingOn      = "on"
	DraftingOff     = "off"
	DraftingUnknown = "unknown"

	DraftingByCounts  = "counts"  // the engine counted drafted tokens in its replies
	DraftingByEngine  = "engine"  // its API or /benchinfo says so
	DraftingByCommand = "command" // its launch command, together with what the engine does by default
)

// Values of EngineInfo.BackendSource.
const (
	BackendSourceProbe    = "probe"
	BackendSourceLibs     = "libs"
	BackendSourceFlag     = "flag"
	BackendSourceUser     = "user"
	BackendSourceManifest = "manifest" // compare: the manifest entry declares the build's backend
)

type WrapperLink struct {
	Name    string `json:"name"`
	Version string `json:"version,omitempty"`
}

// ---------- Model (BENCHMARK_SPEC §2.3) ----------

type ModelInfo struct {
	Evidence      ModelEvidence  `json:"evidence"`
	UserConfirmed *ModelIdentity `json:"user_confirmed,omitempty"`
	// QuantDetail describes an engine-specific pack that does not map to a single standard quant
	// name (for example a Strata Compact/Balanced/Ultra tier). Optional: absent on classic GGUF runs.
	QuantDetail *QuantDetail `json:"quant_detail,omitempty"`
}

// QuantDetail records how an engine-specific pack is composed. The values are optional because an
// engine may expose only some of them; consumers must not assume a missing field means zero.
type QuantDetail struct {
	Format       string     `json:"format,omitempty"`        // e.g. strata, exl3
	Tier         string     `json:"tier,omitempty"`          // engine-reported tier, e.g. Compact or a q4_lite letter
	Geometry     string     `json:"geometry,omitempty"`      // engine layout, e.g. qwen4exp_q4_lite
	EffectiveBPW *float64   `json:"effective_bpw,omitempty"` // whole pack, from size/params
	Experts      *QuantPart `json:"experts,omitempty"`
	Trunk        *QuantPart `json:"trunk,omitempty"`
	PLE          *QuantPart `json:"ple,omitempty"`
	MTP          *QuantPart `json:"mtp,omitempty"`
	Vision       *QuantPart `json:"vision,omitempty"`
	KV           string     `json:"kv,omitempty"`
	Spec         string     `json:"spec,omitempty"` // e.g. mtp
	Layers       int        `json:"layers,omitempty"`
	Vocab        int        `json:"vocab,omitempty"`
	EmbedOnHost  bool       `json:"embed_on_host,omitempty"`
	Source       string     `json:"source,omitempty"` // metrics | log | user | benchinfo
}

// QuantPart is one component of a mixed-precision pack. Count, VRAM and Host count the component's
// units (experts, tensors, rows) and where they live; Bytes is the component's size in bytes. VRAMBytes, HostBytes and
// DiskBytes say where those bytes are while the model is loaded; a copy kept in two places counts in both.
type QuantPart struct {
	Format    string   `json:"format,omitempty"`
	BPW       *float64 `json:"bpw,omitempty"`
	Bytes     int64    `json:"bytes,omitempty"`
	Count     int64    `json:"count,omitempty"`
	Ranks     int      `json:"ranks,omitempty"`
	VRAM      int64    `json:"vram,omitempty"`
	Host      int64    `json:"host,omitempty"`
	VRAMBytes *int64   `json:"vram_bytes,omitempty"`
	HostBytes *int64   `json:"host_bytes,omitempty"`
	DiskBytes *int64   `json:"disk_bytes,omitempty"`
	Rows      int64    `json:"rows,omitempty"`
	Precision string   `json:"precision,omitempty"`
}

type ModelEvidence struct {
	ServedIDs  []string `json:"served_ids,omitempty"`
	FileName   string   `json:"file_name,omitempty"` // basename only, never a full path
	FileSHA256 string   `json:"file_sha256,omitempty"`
	// FileFingerprint is a fast hash of a local GGUF model: the header and size of every file and samples of the data (BENCHMARK_SPEC §2.3),
	// as "gguf1:" and 64 hex digits. Two files with different values are different; equal values are almost certainly the same file.
	FileFingerprint string    `json:"file_fingerprint,omitempty"`
	GGUF            *GGUFInfo `json:"gguf,omitempty"`
	OllamaDigest    string    `json:"ollama_digest,omitempty"`
	LMStudioQuant   string    `json:"lmstudio_quant,omitempty"`
	HFRepo          string    `json:"hf_repo,omitempty"`
	// Size is the exact size of the model files that were benchmarked. Set it with SetSize.
	Size *ModelSize     `json:"size,omitempty"`
	Raw  map[string]any `json:"raw,omitempty"` // other adapter-reported metadata
}

// ModelSize is the exact size in bytes of the model files that were benchmarked. It is never estimated: when the
// size is not known, the whole object is absent. gguf.weight_bytes is not a substitute: it covers the tensors of one
// file only, and for Ollama it is the memory the loaded model takes.
type ModelSize struct {
	// WeightBytes is the size of the main weights: every part of a split model, without the engram table and without
	// separate draft-head and vision-projector files.
	WeightBytes int64 `json:"weight_bytes"`
	// EngramBytes is the size of the engram table (n-gram, per-layer embedding), whether it is its own file or part of
	// the main one. Absent when the model has none.
	EngramBytes int64 `json:"engram_bytes,omitempty"`
	// Source says who measured it: "file" (the client read the files), "ollama" (Ollama's API) or "engine" (the engine
	// reported it about itself).
	Source string `json:"source"`
}

// ModelSize.Source values.
const (
	SizeSourceFile   = "file"
	SizeSourceOllama = "ollama"
	SizeSourceEngine = "engine"
)

// sizeSourceRank orders the sources by how directly they saw the files.
var sizeSourceRank = map[string]int{SizeSourceEngine: 1, SizeSourceOllama: 2, SizeSourceFile: 3}

var hfRepoRE = regexp.MustCompile(`^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$`)

// SetSize records the size of the benchmarked model files, and the file name and Hugging Face repo that go with it
// (either may be empty). It is the only place that decides between two sources: a size read from the files wins over
// Ollama's, which wins over one the engine reports, in whatever order they arrive. It returns false and changes
// nothing when weightBytes is not positive, the source is unknown, or a better source was already recorded.
//
// Only the base name of fileName is kept, and hfRepo is ignored unless it has the form "org/name". A name read from
// the files replaces the one the engine reported; otherwise values that are already there stay.
func (e *ModelEvidence) SetSize(weightBytes, engramBytes int64, fileName, hfRepo, source string) bool {
	rank := sizeSourceRank[source]
	if weightBytes <= 0 || rank == 0 || e.Size != nil && sizeSourceRank[e.Size.Source] > rank {
		return false
	}
	e.Size = &ModelSize{WeightBytes: weightBytes, EngramBytes: max(engramBytes, 0), Source: source}
	if i := strings.LastIndexAny(fileName, `/\`); i >= 0 {
		fileName = fileName[i+1:]
	}
	if fileName != "" && (e.FileName == "" || source == SizeSourceFile) {
		e.FileName = fileName
	}
	if e.HFRepo == "" && hfRepoRE.MatchString(hfRepo) {
		e.HFRepo = hfRepo
	}
	return true
}

type GGUFInfo struct {
	Architecture  string `json:"architecture"`
	Name          string `json:"name,omitempty"`          // general.name, e.g. "Ornith-1.5-9B"
	Basename      string `json:"basename,omitempty"`      // general.basename, e.g. "ornith-1.5"
	SizeLabel     string `json:"size_label,omitempty"`    // general.size_label, e.g. "9B"
	QuantVersion  int    `json:"quant_version,omitempty"` // general.quantization_version
	FileType      string `json:"file_type,omitempty"`     // e.g. Q4_K_M
	WeightBytes   int64  `json:"weight_bytes"`
	ParamsTotal   int64  `json:"params_total"`
	ParamsActive  int64  `json:"params_active"`
	ExpertsTotal  *int   `json:"experts_total,omitempty"`
	ExpertsActive *int   `json:"experts_active,omitempty"`
	ContextLength int    `json:"context_length,omitempty"`
	// BlockCount is <arch>.block_count from the GGUF header (the number of transformer layers), 0 when absent.
	// The client divides a llama.cpp-style -ngl value by it to report EngineInfo.GPULayersFrac.
	BlockCount  int              `json:"block_count,omitempty"`
	TensorTypes map[string]int64 `json:"tensor_types,omitempty"` // ggml type name -> total bytes
	// KVBytesPerToken is the KV-cache bytes stored per context token at f16, derived from the GGUF attention
	// geometry (suite 1.6). It is the input to the memory preflight; absent means geometry was unknown. Layers
	// without an attention cache (recurrent layers of hybrid models) are not counted (suite 2.0).
	KVBytesPerToken int64 `json:"kv_bytes_per_token,omitempty"`
	// KVSlidingBytesPerToken is the part of KVBytesPerToken held by sliding-window layers, whose cache stops
	// growing at KVSlidingWindow tokens. Both are absent when no layer slides (suite 2.0).
	KVSlidingBytesPerToken int64 `json:"kv_sliding_bytes_per_token,omitempty"`
	KVSlidingWindow        int   `json:"kv_sliding_window,omitempty"`
}

type ModelIdentity struct {
	BaseModel string `json:"base_model"`          // canonical slug, e.g. "qwen3.6-35b-a3b"
	Quant     string `json:"quant"`               // Q4_K_M, AWQ, FP8, MXFP4, BF16...
	Format    string `json:"format"`              // gguf, safetensors, exl3, mlx
	Quantizer string `json:"quantizer,omitempty"` // unsloth, bartowski, official...
	// QuantizerSource says where Quantizer comes from: MakerUser, MakerFile or MakerEngine. Absent in runs of older clients.
	QuantizerSource string `json:"quantizer_source,omitempty"`
}

// ModelIdentity.QuantizerSource values, best first.
const (
	MakerUser   = "user"   // typed by the user
	MakerFile   = "file"   // the model file's own metadata, read by the client
	MakerEngine = "engine" // reported by the engine: a name, a publisher or the account of a Hugging Face repo
)

// ---------- Performance (BENCHMARK_SPEC §6) ----------

type PerfResult struct {
	// Test is the test id: pp512, pp2048, tg128, tg128@d16384, and pp@d16384 (whole-prompt prefill of a prompt
	// that long, suite 2.0). Suite 1.x documents carry pp512@dN instead, which is not the same quantity.
	Test string `json:"test"`
	// Depth is the nominal level (4096, 16384, ...), the key results are compared on. DepthActual is the prompt
	// length the engine reported processing, which is a little shorter when the prompt and the generation have
	// to share a context exactly as large as the level (suite 2.0).
	Depth        int      `json:"depth"`
	DepthActual  int      `json:"depth_actual,omitempty"`
	PromptTokens int      `json:"prompt_tokens"`
	GenTokens    int      `json:"gen_tokens"`
	Concurrency  int      `json:"concurrency"`
	Reps         []Rep    `json:"reps"`
	PP           *Stat    `json:"pp"`
	TG           *Stat    `json:"tg"`
	TTFTms       *Stat    `json:"ttft_ms"`
	ITLp50ms     *float64 `json:"itl_p50_ms,omitempty"`
	ITLp99ms     *float64 `json:"itl_p99_ms,omitempty"`
	TimingSource string   `json:"timing_source"` // native | client
	Skipped      *string  `json:"skipped"`

	// ---- Suite 1.3 validity fields (BENCHMARK_SPEC §5, §6.1, §6.3, §6.6). All optional. ----

	// ITLp50/ITLp99 are the per-token ITL percentiles pooled over all reps, in ms, with validity and a block
	// bootstrap CI (blocks = requests). ITLChunkP50/ITLChunkP99 are the same for the plain inter-chunk gap.
	ITLp50      *Pctl `json:"itl_p50,omitempty"`
	ITLp99      *Pctl `json:"itl_p99,omitempty"`
	ITLChunkP50 *Pctl `json:"itl_chunk_p50,omitempty"`
	ITLChunkP99 *Pctl `json:"itl_chunk_p99,omitempty"`
	// CachedTokens is the median engine-reported cached prompt tokens over reps; absent = unverified.
	CachedTokens *int `json:"cached_tokens,omitempty"`
	// CacheHit is true when CachedTokens exceeds 5% of the prompt (excluded from rankings); absent = unverified.
	CacheHit *bool `json:"cache_hit,omitempty"`
	// IgnoreEOSHonored is the fraction of reps that reached the requested max_tokens (0..1).
	IgnoreEOSHonored *float64 `json:"ignore_eos_honored,omitempty"`
	// CV is stdev/mean of the test's primary rate (pp for pp tests, tg for tg tests) for tests with >= 2 reps;
	// Repeatability is the advisory verdict: stable (<=5%), noisy (<=10%) or unstable.
	CV            *float64 `json:"cv,omitempty"`
	Repeatability string   `json:"repeatability,omitempty"`
	// Contaminated is true when foreign traffic was seen on the engine and a re-measure did not clear it
	// (kept out of rankings). ContaminationCheck: ok | remeasured | contaminated | unavailable.
	Contaminated       bool   `json:"contaminated,omitempty"`
	ContaminationCheck string `json:"contamination_check,omitempty"`

	// PrefillInterval (pp@dN only, suite 2.0) is the prefill rate between the previous measured prompt length
	// and this one, derived from the difference of the two whole-prompt times.
	PrefillInterval *PrefillInterval `json:"prefill_interval,omitempty"`
}

// PrefillInterval is a derived prefill rate over the tokens between two measured prompts (BENCHMARK_SPEC §6.3).
type PrefillInterval struct {
	FromTokens int     `json:"from_tokens"`
	ToTokens   int     `json:"to_tokens"`
	Seconds    float64 `json:"seconds"`
	PP         float64 `json:"pp"`
}

// TextSpeed is the decode speed of the fixed reply of one kind of text. Drafting engines guess the next tokens, so
// their speed depends on how predictable the text is.
type TextSpeed struct {
	Kind         string `json:"kind"` // prose | code | json
	PromptTokens int    `json:"prompt_tokens"`
	GenTokens    int    `json:"gen_tokens"`
	Reps         []Rep  `json:"reps"`
	TG           *Stat  `json:"tg"`
	TimingSource string `json:"timing_source"` // native | client
	// Draft is absent when the engine reports no drafting counts, which does not mean that it did not draft.
	Draft *DraftCounts `json:"draft,omitempty"`
	// The cache and foreign-traffic checks of PerfResult, with the same meaning.
	CachedTokens       *int   `json:"cached_tokens,omitempty"`
	CacheHit           *bool  `json:"cache_hit,omitempty"`
	Contaminated       bool   `json:"contaminated,omitempty"`
	ContaminationCheck string `json:"contamination_check,omitempty"`
	// Skipped is why there is no speed. "too_short": the model stopped before MinTimedTokens. "thinking": it wrote
	// reasoning first although thinking was off, so the tokens are not this kind of text.
	Skipped *string `json:"skipped"`
}

// Kinds of text (TextSpeed.Kind).
const (
	TextProse = "prose"
	TextCode  = "code"
	TextJSON  = "json"
)

// DraftCounts are the engine's own speculative decoding counts for one reply.
type DraftCounts struct {
	Offered  int `json:"offered"`  // tokens the drafter proposed
	Accepted int `json:"accepted"` // of those, tokens the model kept
}

// ReplyTiming is how fast one reply was written, from its first token to its last on the client's clock. The speed is
// (gen_tokens - 1) / decode_ms. Replies under MinTimedTokens have none: they are too short to time (§6.7).
type ReplyTiming struct {
	GenTokens int     `json:"gen_tokens"` // as counted by the engine, never estimated
	DecodeMs  float64 `json:"decode_ms"`
	// InFlight is the most requests the client had open at once while this one ran. Above 1 the replies shared the
	// engine, so the speed is not comparable with a single-stream decode speed.
	InFlight int          `json:"in_flight"`
	Draft    *DraftCounts `json:"draft,omitempty"`
}

// MinTimedTokens is the shortest reply whose decode speed is recorded (BENCHMARK_SPEC §6.7 has the measurements).
const MinTimedTokens = 64

// Pctl is a percentile value with its validity and 95% bootstrap interval (BENCHMARK_SPEC §6.6).
// Valid is false ("low confidence") when fewer than 10 samples lie beyond the percentile.
type Pctl struct {
	Value float64  `json:"value"`
	Valid bool     `json:"valid"`
	N     int      `json:"n"`               // samples the percentile was computed from
	CILo  *float64 `json:"ci_lo,omitempty"` // 95% bootstrap interval; absent when fewer than 2 resampling blocks
	CIHi  *float64 `json:"ci_hi,omitempty"`
}

// Contamination check values (PerfResult/ConcurrencyResult.ContaminationCheck).
const (
	ContamOK           = "ok"
	ContamRemeasured   = "remeasured"
	ContamContaminated = "contaminated"
	ContamUnavailable  = "unavailable"
)

// Repeatability verdicts (BENCHMARK_SPEC §6.6).
const (
	RepStable   = "stable"
	RepNoisy    = "noisy"
	RepUnstable = "unstable"
)

// Rep is one measured request.
type Rep struct {
	PromptTokens int      `json:"prompt_tokens"`
	GenTokens    int      `json:"gen_tokens"`
	TTFTms       float64  `json:"ttft_ms"`
	E2Ems        float64  `json:"e2e_ms"`
	PPClient     float64  `json:"pp_client"`
	TGClient     float64  `json:"tg_client"`
	PPNative     *float64 `json:"pp_native,omitempty"`
	TGNative     *float64 `json:"tg_native,omitempty"`
	ITLp50ms     float64  `json:"itl_p50_ms"`
	ITLp99ms     float64  `json:"itl_p99_ms"`
	// Suite 1.3: inter-chunk gap percentiles of this request (ms) and the engine-reported cached prompt tokens.
	ITLChunkP50ms *float64 `json:"itl_chunk_p50_ms,omitempty"`
	ITLChunkP99ms *float64 `json:"itl_chunk_p99_ms,omitempty"`
	CachedTokens  *int     `json:"cached_tokens,omitempty"`
}

// Stat summarizes the reps of one test. Stdev is JSON null (never 0) when N < 2 (see MarshalJSON);
// readers of the Go struct see 0 there.
type Stat struct {
	Median float64 `json:"median"`
	Min    float64 `json:"min"`
	Max    float64 `json:"max"`
	Stdev  float64 `json:"stdev" jsonschema:"oneof_type=number;null"`
	N      int     `json:"n"`
}

// MarshalJSON writes stdev as null for a single sample: one rep has no spread (BENCHMARK_SPEC §6.6).
func (s Stat) MarshalJSON() ([]byte, error) {
	var sd *float64
	if s.N >= 2 {
		sd = &s.Stdev
	}
	return json.Marshal(struct {
		Median float64  `json:"median"`
		Min    float64  `json:"min"`
		Max    float64  `json:"max"`
		Stdev  *float64 `json:"stdev"`
		N      int      `json:"n"`
	}{s.Median, s.Min, s.Max, sd, s.N})
}

type ConcurrencyResult struct {
	C           int     `json:"c"`
	AggTG       float64 `json:"agg_tg"`
	StreamTGP50 float64 `json:"stream_tg_p50"`
	TTFTP50ms   float64 `json:"ttft_p50_ms"`
	TTFTP99ms   float64 `json:"ttft_p99_ms"`
	Skipped     *string `json:"skipped"`

	// ---- Suite 1.3 (BENCHMARK_SPEC §6.4, §6.6). All optional. ----

	// TTFTP50/TTFTP99 are the TTFT percentiles (ms) with validity and bootstrap CI; p99 is normally low confidence.
	TTFTP50 *Pctl `json:"ttft_p50,omitempty"`
	TTFTP99 *Pctl `json:"ttft_p99,omitempty"`
	// PeakInFlight is the most requests the client had open at once; EnginePeakRunning is the highest
	// running-requests gauge sampled from the engine (absent when the engine exposes none).
	PeakInFlight      *int `json:"peak_in_flight,omitempty"`
	EnginePeakRunning *int `json:"engine_peak_running,omitempty"`
	// ConcurrencyNotReached: PeakInFlight < C. Kept out of concurrency rankings.
	ConcurrencyNotReached bool   `json:"concurrency_not_reached,omitempty"`
	Contaminated          bool   `json:"contaminated,omitempty"`
	ContaminationCheck    string `json:"contamination_check,omitempty"`
}

// Plan decisions (ConcurrencyPlan.Decision, DepthPlan.Decision).
const (
	PlanRun    = "run"
	PlanSkip   = "skip"
	PlanFailed = "failed"
)

// ConcurrencyPlan is the preflight verdict for one concurrency level (suite 1.6, BENCHMARK_SPEC §6.4).
type ConcurrencyPlan struct {
	C        int     `json:"c"`
	EstGB    float64 `json:"est_gb,omitempty"`
	Decision string  `json:"decision"` // run | skip | failed
	Reason   string  `json:"reason,omitempty"`
	Detail   string  `json:"detail,omitempty"`
}

// DepthPlan is the preflight verdict for one deep-context level (suite 1.6, BENCHMARK_SPEC §6.3).
type DepthPlan struct {
	Depth    int     `json:"depth"`
	EstGB    float64 `json:"est_gb,omitempty"`
	Decision string  `json:"decision"` // run | skip | failed
	Reason   string  `json:"reason,omitempty"`
	Detail   string  `json:"detail,omitempty"`
	// PromptTokens is the prompt length planned for this level and PredictedS its predicted time (suite 2.0).
	PromptTokens int     `json:"prompt_tokens,omitempty"`
	PredictedS   float64 `json:"predicted_s,omitempty"`
}

// Reasons the depth sweep ended early (DepthStop.Reason).
const (
	StopServerContext  = "server_context"    // the server's per-request context is too small
	StopModelContext   = "model_context"     // the model was not trained for more
	StopRestricted     = "restricted"        // --max-context
	StopUser           = "user_stopped"      // the user ended the depth sweep (Ctrl-C)
	StopUploadDeadline = "upload_deadline"   // deeper levels would end after the upload challenge expires
	StopSlowPrefill    = "slow_prefill"      // early suite 2.0 clients stopped below 100 tok/s; no longer written
	StopSafetyCeiling  = "safety_ceiling"    // a request took many times its predicted time: the engine hung
	StopMemory         = "memory_estimate"   // context unknown and the level is not expected to fit
	StopNotReached     = "depth_not_reached" // the engine did not process the whole prompt
	StopError          = "error"             // the engine failed at this level
)

// DepthStop is why no deeper level was measured.
type DepthStop struct {
	Reason string `json:"reason"`
	// Depth is the first nominal level that was not measured.
	Depth  int    `json:"depth"`
	Detail string `json:"detail,omitempty"`
	// SetContext is the per-request context (tokens) the server needs for the deepest level this run would then
	// measure. Only with reason server_context.
	SetContext int `json:"set_context,omitempty"`
}

type ScenarioResult struct {
	ID      string               `json:"id"`
	Metrics map[string]float64   `json:"metrics"`
	Series  map[string][]float64 `json:"series,omitempty"` // e.g. ttft_ms_by_turn
	Skipped *string              `json:"skipped"`
}

// ---------- Fidelity (BENCHMARK_SPEC §7) ----------

type Fidelity struct {
	Oracle        []OracleOutput `json:"oracle"`
	SelfMatchRate *float64       `json:"self_match_rate,omitempty"`
	Reference     *ReferenceKLD  `json:"reference,omitempty"`
	// Canaries are the challenge-selected canary prompt outputs (suite/oracle CanaryPrompt); the
	// server compares them with other runs of the same model variant.
	Canaries []CanaryOutput `json:"canaries,omitempty"`
}

type CanaryOutput struct {
	Index  int    `json:"index"` // canary pool index
	Text   string `json:"text"`
	SHA256 string `json:"sha256"`
	// CompletionTokens (optional) is the engine-reported token count; the server's minimum-length gate uses it,
	// else approximates with len(text)/4.
	CompletionTokens int `json:"completion_tokens,omitempty"`
}

type OracleOutput struct {
	PromptID         string           `json:"prompt_id"`
	Mode             string           `json:"mode"` // raw | chat
	Text             string           `json:"text"`
	SHA256           string           `json:"sha256"`
	CompletionTokens int              `json:"completion_tokens"`
	TopLogprobs      [][]TokenLogprob `json:"top_logprobs,omitempty"` // per position, top-5
}

type TokenLogprob struct {
	T  string  `json:"t"`
	LP float64 `json:"lp"`
}

type ReferenceKLD struct {
	Pack            string  `json:"pack"` // e.g. "qwen3.6-35b-a3b@1"
	KLDMean         float64 `json:"kld_mean"`
	KLDP99          float64 `json:"kld_p99"`
	Top1Agree       float64 `json:"top1_agree"`
	RefInTop5       float64 `json:"ref_in_top5"`
	PositionsScored int     `json:"positions_scored"`
	Coverage        float64 `json:"coverage"`
	Method          string  `json:"method"` // prompt_logprobs | echo | stepwise | greedy_probe_est | greedy_probe_prefill_est
	// Estimated is true when KLDMean is a noise-model estimate from greedy probes, not a measured KL
	// (BENCHMARK_SPEC §7.2b). Top1Agree is then the teacher-forced agreement; KLDP99 is the p99 of the
	// per-position expected KL under the fitted noise; RefInTop5 is 0 (not measured).
	Estimated bool `json:"estimated,omitempty"`
	// KLDCI is the 95% bootstrap (over prompts) interval [lo, hi] of KLDMean when Estimated.
	KLDCI []float64 `json:"kld_ci,omitempty"`
}

// ---------- Tasks (BENCHMARK_SPEC §8) ----------

// Tasks are the replies to the task items: the quick questions from suite 2.0 (§8.1), eight task families in suite 1.
type Tasks struct {
	// Way is how the quick questions were asked (suite 2.0): "chat" or "opened_reply". A "chat" run is compared with both.
	Way string `json:"way,omitempty"`
	// OpenedWith is the empty thinking block that every opened reply started with (way "opened_reply"); absent = none. Two runs
	// with opened replies are compared only when it is equal.
	OpenedWith string `json:"opened_with,omitempty"`
	// Skipped is why the quick questions were not asked: "thinking" for a model that always thinks first, "too_slow" when they were predicted to
	// take more than an hour.
	Skipped *string `json:"skipped,omitempty"`
	// PredictedS is how many seconds they would have taken, when Skipped is "too_slow".
	PredictedS float64 `json:"predicted_s,omitempty"`
	// Retries is how many requests had to be sent again after an error (suite 2.0).
	Retries int                    `json:"retries,omitempty"`
	Items   []TaskItem             `json:"items"`
	Summary map[string]TaskSummary `json:"summary"`
	// ForbiddenTokens are the model's chat-template control tokens that every item of suite 1 forbids (BENCHMARK_SPEC §8.3c),
	// read from the engine's /props or the GGUF header. Absent = unknown.
	ForbiddenTokens []string `json:"forbidden_tokens,omitempty"`
	// TemplateChecks is the per-structure pass matrix of the chat-template pairs (§8.4); not part of the score.
	TemplateChecks []TemplateCheck `json:"template_checks,omitempty"`
}

type TaskItem struct {
	Family          string `json:"family"`
	Index           int    `json:"index"`
	Difficulty      int    `json:"difficulty"`
	Output          string `json:"output"`
	ClientCorrect   bool   `json:"client_correct"`
	ReasoningTokens int    `json:"reasoning_tokens,omitempty"`

	// ---- Suite 1.3 (BENCHMARK_SPEC §8.3, §8.3c). All optional. ----

	// Errored marks a harness error (HTTP error, timeout, truncated stream): the item is excluded from N and counted in
	// TaskSummary.Errors, never scored as wrong. ErrorKind is a short class (http, timeout, truncated).
	Errored   bool   `json:"errored,omitempty"`
	ErrorKind string `json:"error_kind,omitempty"`
	// AnswerInReasoning: the reasoning field was non-empty but the content was empty.
	AnswerInReasoning bool `json:"answer_in_reasoning,omitempty"`
	// AnswerChannel is which engine field the graded answer came from (suite 1.7): absent means the
	// normal content field; "reasoning" means the client graded reasoning_content because content was
	// empty. The mode is recorded so a reasoning-channel score is never silently mixed with content.
	AnswerChannel string `json:"answer_channel,omitempty"`
	// TruncatedRetry is true when the answer hit the token budget before a Final answer line and the
	// client retried the item once with +1024 tokens (suite 1.7). The retry is task-only.
	TruncatedRetry bool `json:"truncated_retry,omitempty"`
	// Truncated (suite 2.0): the reply used all its tokens. Its answer counts only when the line with the answer had ended.
	Truncated bool `json:"truncated,omitempty"`
	// OffForm (suite 2.0): the reply does not have the asked form, or it was cut off before its answer was complete. It is wrong.
	OffForm bool `json:"off_form,omitempty"`
	// Forbidden are the item's own forbidden strings (two-sided grading); ForbiddenHit lists those that appeared
	// in the output, including template control tokens from Tasks.ForbiddenTokens.
	Forbidden    []string `json:"forbidden,omitempty"`
	ForbiddenHit []string `json:"forbidden_hit,omitempty"`
}

// Task answer channels (suite 1.7, BENCHMARK_SPEC §8.3c).
const (
	AnswerChannelContent   = "content"
	AnswerChannelReasoning = "reasoning"
)

// How a model was asked (Tasks.Way, LongTasks.Way).
const (
	WayChat     = "chat"         // a chat request with thinking off
	WayOpened   = "opened_reply" // the engine's own chat template with effort none, and the reply already opened
	WayThinking = "thinking"     // a chat request with the model's normal thinking; long tasks only
)

// TaskSummary is one family's tally. From suite 2.0 it covers the fixed items only; the challenge-seeded extras are in
// Tasks.Items but not in any count here.
type TaskSummary struct {
	N       int `json:"n"`
	Correct int `json:"correct"`
	// Suite 1.3: Errors are harness errors excluded from N; AnswerInReasoning counts replies whose answer
	// stayed in the reasoning field. Suite 1.7: ReasoningChannel counts items whose answer was graded from
	// reasoning_content (a subset of AnswerInReasoning) and TruncatedRetry counts items retried once after
	// hitting the token budget without a Final answer; all are included in N and Accuracy. Accuracy is
	// Correct/N, or JSON null ("withheld") when no item was scorable (N == 0); see MarshalJSON.
	// Suite 2.0: OffForm counts the replies with TaskItem.OffForm.
	Errors            int      `json:"errors,omitempty"`
	AnswerInReasoning int      `json:"answer_in_reasoning,omitempty"`
	ReasoningChannel  int      `json:"reasoning_channel,omitempty"`
	TruncatedRetry    int      `json:"truncated_retry,omitempty"`
	OffForm           int      `json:"off_form,omitempty"`
	Accuracy          *float64 `json:"accuracy" jsonschema:"oneof_type=number;null"`
}

// UnmarshalJSON drops an accuracy that is just Correct/N, so documents round-trip with Accuracy nil.
func (t *TaskSummary) UnmarshalJSON(b []byte) error {
	var a struct {
		N                 int      `json:"n"`
		Correct           int      `json:"correct"`
		Errors            int      `json:"errors"`
		AnswerInReasoning int      `json:"answer_in_reasoning"`
		ReasoningChannel  int      `json:"reasoning_channel"`
		TruncatedRetry    int      `json:"truncated_retry"`
		OffForm           int      `json:"off_form"`
		Accuracy          *float64 `json:"accuracy"`
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&a); err != nil {
		return err
	}
	*t = TaskSummary{N: a.N, Correct: a.Correct, Errors: a.Errors, AnswerInReasoning: a.AnswerInReasoning,
		ReasoningChannel: a.ReasoningChannel, TruncatedRetry: a.TruncatedRetry,
		OffForm: a.OffForm, Accuracy: a.Accuracy}
	if a.Accuracy != nil && a.N > 0 && math.Abs(*a.Accuracy-float64(a.Correct)/float64(a.N)) < 1e-9 {
		t.Accuracy = nil
	}
	return nil
}

// MarshalJSON always writes accuracy: Correct/N when a value is set or N > 0, else null ("withheld", never 0).
func (t TaskSummary) MarshalJSON() ([]byte, error) {
	acc := t.Accuracy
	if acc == nil && t.N > 0 {
		a := float64(t.Correct) / float64(t.N)
		acc = &a
	}
	if t.N == 0 {
		acc = nil
	}
	return json.Marshal(struct {
		N                 int      `json:"n"`
		Correct           int      `json:"correct"`
		Errors            int      `json:"errors,omitempty"`
		AnswerInReasoning int      `json:"answer_in_reasoning,omitempty"`
		ReasoningChannel  int      `json:"reasoning_channel,omitempty"`
		TruncatedRetry    int      `json:"truncated_retry,omitempty"`
		OffForm           int      `json:"off_form,omitempty"`
		Accuracy          *float64 `json:"accuracy"`
	}{t.N, t.Correct, t.Errors, t.AnswerInReasoning, t.ReasoningChannel, t.TruncatedRetry, t.OffForm, acc})
}

// TemplateCheck is one row of the chat-template check matrix (BENCHMARK_SPEC §8.4): the same seeded code is
// delivered through real chat structure (Structured) and as one plain user message (Plain).
type TemplateCheck struct {
	Structure       string `json:"structure"` // system | assistant_turn | tool_call
	N               int    `json:"n"`         // scorable pairs
	StructuredPass  int    `json:"structured_pass"`
	PlainPass       int    `json:"plain_pass"`
	StructuredLeaks int    `json:"structured_leaks,omitempty"` // template control tokens seen in structured replies
	PlainLeaks      int    `json:"plain_leaks,omitempty"`
	Errors          int    `json:"errors,omitempty"` // harness errors excluded from N
}

// ---------- Long tasks (BENCHMARK_SPEC §8.2) ----------

// LongTasks are the replies to the three long tasks, or why they did not run.
type LongTasks struct {
	Way   string     `json:"way,omitempty"` // chat | opened_reply | thinking
	Tasks []LongTask `json:"tasks"`
	// ClientScore is the mean of the three tasks, 0 to 100; null when one of them has no score. The server grades the replies itself.
	ClientScore *float64 `json:"client_score" jsonschema:"oneof_type=number;null"`
	Retries     int      `json:"retries,omitempty"` // requests that were sent again after an error
	Skipped     *string  `json:"skipped"`           // too_slow | ctx
	// PredictedS is how many seconds they would have taken, when Skipped is "too_slow".
	PredictedS float64 `json:"predicted_s,omitempty"`
	// NeedsCtx is the context in tokens that the longest conversation needs, when Skipped is "ctx".
	NeedsCtx int `json:"needs_ctx,omitempty"`
}

// LongTask is one task: a fixed number of rounds in one chat.
type LongTask struct {
	ID          string      `json:"id"` // faults | boxes | cheaper
	Rounds      []LongRound `json:"rounds"`
	ClientScore *float64    `json:"client_score" jsonschema:"oneof_type=number;null"` // 0 to 100; null when more than one round is missing
}

// Long task ids (LongTask.ID).
const (
	LongFaults  = "faults"
	LongBoxes   = "boxes"
	LongCheaper = "cheaper"
)

// LongRound is what came back for one round.
type LongRound struct {
	Reply   string `json:"reply"`             // without the thinking
	Cut     bool   `json:"cut,omitempty"`     // used all its tokens
	Clipped bool   `json:"clipped,omitempty"` // Reply is only the last MaxLongReplyBytes
	// Error is set when there was no complete reply: http, timeout, truncated, or context (it did not fit the served context).
	// Such a round is missing, not wrong.
	Error           string `json:"error,omitempty"`
	PromptTokens    int    `json:"prompt_tokens"`
	GenTokens       int    `json:"gen_tokens"`
	ReasoningTokens int    `json:"reasoning_tokens,omitempty"`
	// Timing is how fast the reply was written (§6.7). Absent when it could not be timed.
	Timing *ReplyTiming `json:"timing,omitempty"`
}

// LongErrContext is the LongRound.Error of a round that did not fit the served context. The others are those of CheckReply.
const LongErrContext = "context"

// ---------- Engine checks (BENCHMARK_SPEC §6.5) ----------

// EngineCheck holds the replies of one check, or why it did not run.
type EngineCheck struct {
	ID      string      `json:"id"` // dialog | tool_calls | json_schema
	Items   []CheckItem `json:"items"`
	Skipped *string     `json:"skipped"`
}

// Engine check ids (EngineCheck.ID).
const (
	CheckDialog     = "dialog"      // questions after a chat of several turns
	CheckToolCalls  = "tool_calls"  // the right tool with the right arguments, or no call when no tool fits
	CheckJSONSchema = "json_schema" // facts put into JSON of a fixed form (response_format)
)

// CheckItem is one case. Index is its number in suite/checks.
type CheckItem struct {
	Index int        `json:"index"`
	Reply CheckReply `json:"reply"`
	// Plain is the reply to the same case as one plain text message. It is only asked for when Reply is wrong: a model that
	// gets it right this way was let down by the engine.
	Plain *CheckReply `json:"plain,omitempty"`
}

// CheckReply is what came back for one request.
type CheckReply struct {
	Text  string      `json:"text"`
	Calls []CheckCall `json:"calls,omitempty"`
	// Cut: the reply stopped on the token limit.
	Cut bool `json:"cut,omitempty"`
	// Error is set when there was no complete reply. "http": the engine refused the request, which counts as a wrong
	// answer. "timeout" and "truncated" (the stream broke off) do not count.
	Error string `json:"error,omitempty"`
}

// CheckCall is a tool call as the engine returned it. Arguments should be a JSON object, but may be any text.
type CheckCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// CheckReply.Error values.
const (
	CheckErrHTTP      = "http"
	CheckErrTimeout   = "timeout"
	CheckErrTruncated = "truncated"
)

// ---------- Telemetry (BENCHMARK_SPEC §4) ----------

type TelemetrySummary struct {
	SampleHz float64                   `json:"sample_hz"`
	Phases   map[string]PhaseTelemetry `json:"phases"` // keyed by phase id P0..P7
}

// PhaseTelemetry: per-GPU slices are indexed like Hardware.GPUs.
type PhaseTelemetry struct {
	DurationS  float64   `json:"duration_s"`
	GPUUtilAvg []float64 `json:"gpu_util_avg,omitempty"`
	GPUUtilP95 []float64 `json:"gpu_util_p95,omitempty"`
	VRAMPeakGB []float64 `json:"vram_peak_gb,omitempty"`
	PowerAvgW  []float64 `json:"power_avg_w,omitempty"`
	// TempAvgC/TempMaxC are per-GPU averages/maxima over samples with a temperature reading.
	// They are omitted when no GPU in the phase reported one; a zero entry means that GPU had
	// no source, matching GPUSample.TempC's zero sentinel.
	TempAvgC   []float64 `json:"temp_avg_c,omitempty"`
	TempMaxC   []float64 `json:"temp_max_c,omitempty"`
	CPUUtilAvg float64   `json:"cpu_util_avg"`
	RAMPeakGB  float64   `json:"ram_peak_gb"`
	// RAMAvgGB is the mean system RAM used over the phase's samples. It is omitted when the phase
	// has no RAM readings (NoSystem tests, or an old client), so consumers can distinguish
	// "not recorded" from a real zero.
	RAMAvgGB  float64  `json:"ram_avg_gb,omitempty"`
	EnergyJ   *float64 `json:"energy_j,omitempty"`
	JPerToken *float64 `json:"j_per_token,omitempty"`
	Throttled bool     `json:"throttled"`
}

// ---------- Misc ----------

type Skip struct {
	Test   string `json:"test"`
	Reason string `json:"reason"`
}

type Failure struct {
	Class   string `json:"class"`
	LogTail string `json:"log_tail,omitempty"`
}
