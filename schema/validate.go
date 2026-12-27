package schema

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/url"
	"regexp"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// Enum lists, exported for docs, JSON Schema and other modules.
var (
	ValidModes       = []Mode{ModeRun, ModeCompare, ModePelican}
	ValidProfiles    = []Profile{ProfileQuick, ProfileStandard, ProfileFull, ProfileReasoning, ProfilePelican}
	ValidSkipReasons = []string{SkipCtx, SkipSlots, SkipBudget, SkipUnsupported, SkipError, SkipVRAM, SkipEngineLimit, SkipRestricted, SkipSlowPrefill, SkipDepthNotReached, SkipTooShort, SkipThinking, SkipTooSlow}
	// TextKinds are the kinds of the fixed text-speed test, in the order it runs them.
	TextKinds           = []string{TextProse, TextCode, TextJSON}
	ValidEngineChecks   = []string{CheckDialog, CheckToolCalls, CheckJSONSchema}
	ValidLongTasks      = []string{LongFaults, LongBoxes, LongCheaper}
	ValidDepthStops     = []string{StopServerContext, StopModelContext, StopRestricted, StopUser, StopUploadDeadline, StopSlowPrefill, StopSafetyCeiling, StopMemory, StopNotReached, StopError}
	ValidFailureClasses = []string{FailInstall, FailLoad, FailOOM, FailUnsupportedArch, FailUnsupportedModel, FailCrash, FailTimeout, FailHarness}
)

const (
	maxTokPerSec = 1e7
	maxDepth     = 2_000_000
	// MaxLogTail caps failure.log_tail in bytes.
	MaxLogTail      = 8192
	maxTaskItems    = 10000 // per family; far above any suite, and the server stores the count as int32
	maxForbidden    = 64
	maxForbiddenLen = 128
	maxOpenedWith   = 128
	maxCheckItems   = 64 // per engine check; the suite has at most 12
	maxCheckName    = 128
	maxLongRounds   = 64      // per long task; the suite has at most 16
	maxModelBytes   = 1 << 50 // 1 PiB; catches a wrong unit, not a large model
)

// MinDepthReached is the smallest share of a nominal depth that still counts as a measurement at it.
const MinDepthReached = 0.9

var (
	buildHashRe   = regexp.MustCompile(`^[0-9a-f]{64}$`)
	challengeIDRe = regexp.MustCompile(`^[0-9a-f]{16,64}$`)
)

var suiteVersionRe = regexp.MustCompile(`^[0-9]+\.[0-9]+$`)

// FieldError is one validation problem at a JSON-style field path.
type FieldError struct {
	Field string `json:"field"`
	Msg   string `json:"msg"`
}

// ValidationErrors is the error returned by Validate.
type ValidationErrors []FieldError

func (v ValidationErrors) Error() string {
	parts := make([]string, len(v))
	for i, e := range v {
		parts[i] = e.Field + ": " + e.Msg
	}
	return "invalid run document: " + strings.Join(parts, "; ")
}

// Has reports whether any error is at exactly the given field path.
func (v ValidationErrors) Has(field string) bool {
	for _, e := range v {
		if e.Field == field {
			return true
		}
	}
	return false
}

type validator struct{ errs ValidationErrors }

func (v *validator) add(field, format string, a ...any) {
	v.errs = append(v.errs, FieldError{Field: field, Msg: fmt.Sprintf(format, a...)})
}

func (v *validator) num(field string, x float64, max float64) {
	switch {
	case math.IsNaN(x) || math.IsInf(x, 0):
		v.add(field, "must be a finite number")
	case x < 0:
		v.add(field, "must not be negative")
	case max > 0 && x > max:
		v.add(field, "must be <= %g", max)
	}
}

func (v *validator) nump(field string, x *float64, max float64) {
	if x != nil {
		v.num(field, *x, max)
	}
}

func (v *validator) nonNeg(field string, x int, max int) {
	if x < 0 {
		v.add(field, "must not be negative")
	} else if max > 0 && x > max {
		v.add(field, "must be <= %d", max)
	}
}

func (v *validator) stat(field string, s *Stat) {
	if s == nil {
		return
	}
	v.num(field+".median", s.Median, maxTokPerSec)
	v.num(field+".min", s.Min, maxTokPerSec)
	v.num(field+".max", s.Max, maxTokPerSec)
	v.num(field+".stdev", s.Stdev, maxTokPerSec)
	v.nonNeg(field+".n", s.N, 0)
}

// pctl checks a suite 1.3 percentile value (BENCHMARK_SPEC §6.6).
func (v *validator) pctl(field string, p *Pctl) {
	if p == nil {
		return
	}
	v.num(field+".value", p.Value, 0)
	v.nonNeg(field+".n", p.N, 0)
	v.nump(field+".ci_lo", p.CILo, 0)
	v.nump(field+".ci_hi", p.CIHi, 0)
	if (p.CILo == nil) != (p.CIHi == nil) {
		v.add(field, "ci_lo and ci_hi must be set together")
	} else if p.CILo != nil && *p.CILo > *p.CIHi {
		v.add(field, "ci_lo must be <= ci_hi")
	}
}

func (v *validator) unit(field string, x *float64) {
	if x != nil && (math.IsNaN(*x) || *x < 0 || *x > 1) {
		v.add(field, "must be within 0..1")
	}
}

func (v *validator) contam(field, check string) {
	switch check {
	case "", ContamOK, ContamRemeasured, ContamContaminated, ContamUnavailable:
	default:
		v.add(field+".contamination_check", "must be ok, remeasured, contaminated or unavailable")
	}
}

// planDecision validates a concurrency/depth plan verdict and its reason.
func planDecision(v *validator, field, decision, reason string) {
	switch decision {
	case PlanRun, PlanSkip, PlanFailed:
	default:
		v.add(field+".decision", "must be run, skip or failed")
	}
	if reason != "" && !inStrings(ValidSkipReasons, reason) {
		v.add(field+".reason", "unknown skip reason %q", reason)
	}
}

func (v *validator) reps(f string, reps []Rep) {
	for j, rep := range reps {
		rp := fmt.Sprintf("%s.reps[%d]", f, j)
		v.nonNeg(rp+".prompt_tokens", rep.PromptTokens, maxDepth*2)
		v.nonNeg(rp+".gen_tokens", rep.GenTokens, maxDepth)
		v.num(rp+".ttft_ms", rep.TTFTms, 0)
		v.num(rp+".e2e_ms", rep.E2Ems, 0)
		v.num(rp+".pp_client", rep.PPClient, maxTokPerSec)
		v.num(rp+".tg_client", rep.TGClient, maxTokPerSec)
		v.nump(rp+".pp_native", rep.PPNative, maxTokPerSec)
		v.nump(rp+".tg_native", rep.TGNative, maxTokPerSec)
		v.num(rp+".itl_p50_ms", rep.ITLp50ms, 0)
		v.num(rp+".itl_p99_ms", rep.ITLp99ms, 0)
		v.nump(rp+".itl_chunk_p50_ms", rep.ITLChunkP50ms, 0)
		v.nump(rp+".itl_chunk_p99_ms", rep.ITLChunkP99ms, 0)
		if rep.CachedTokens != nil {
			v.nonNeg(rp+".cached_tokens", *rep.CachedTokens, maxDepth*2)
		}
	}
}

func (v *validator) draft(field string, d *DraftCounts) {
	if d == nil {
		return
	}
	v.nonNeg(field+".offered", d.Offered, maxDepth)
	if d.Accepted < 0 || d.Accepted > d.Offered {
		v.add(field+".accepted", "must be within 0..offered")
	}
}

// drafting checks the evidence about speculative decoding against the answer the run gives.
func (v *validator) drafting(e *EngineInfo) {
	d := e.Drafting
	if d == nil {
		return
	}
	const f = "engine.drafting"
	if !inStrings([]string{DraftingOn, DraftingOff, DraftingUnknown}, d.State) {
		v.add(f+".state", "must be on, off or unknown")
	}
	if !inStrings([]string{"", DraftingByCounts, DraftingByEngine, DraftingByCommand}, d.By) {
		v.add(f+".by", "must be counts, engine or command")
	}
	if e.SpecDecoding != (d.State == DraftingOn) {
		v.add(f+".state", "contradicts engine.spec_decoding")
	}
	v.draft(f+".counts", d.Counts)
	if s := d.Suspected; s != nil {
		if d.State == DraftingOn {
			v.add(f+".suspected", "only when drafting is not known")
		}
		for name, g := range map[string]SpeedGap{"tasks": s.Tasks, "texts": s.Texts} {
			v.capTextAt(f+".suspected."+name+".fast", g.Fast, 64)
			v.capTextAt(f+".suspected."+name+".slow", g.Slow, 64)
			v.num(f+".suspected."+name+".fast_tg", g.FastTG, 0)
			v.num(f+".suspected."+name+".slow_tg", g.SlowTG, 0)
		}
	}
}

// textSpeed checks the fixed replies per kind of text (BENCHMARK_SPEC §6.7).
func (v *validator) textSpeed(list []TextSpeed) {
	seen := map[string]bool{}
	for i, t := range list {
		f := fmt.Sprintf("text_speed[%d]", i)
		if !inStrings(TextKinds, t.Kind) {
			v.add(f+".kind", "must be prose, code or json")
		} else if seen[t.Kind] {
			v.add(f+".kind", "%s is listed twice", t.Kind)
		}
		seen[t.Kind] = true
		v.nonNeg(f+".prompt_tokens", t.PromptTokens, maxDepth)
		v.nonNeg(f+".gen_tokens", t.GenTokens, maxDepth)
		v.stat(f+".tg", t.TG)
		if t.Skipped == nil {
			if t.TG == nil || t.TG.Median <= 0 {
				v.add(f+".tg", "required unless skipped")
			}
			if t.TimingSource != "native" && t.TimingSource != "client" {
				v.add(f+".timing_source", "must be native or client")
			}
		}
		v.skip(f+".skipped", t.Skipped)
		v.draft(f+".draft", t.Draft)
		if t.CachedTokens != nil {
			v.nonNeg(f+".cached_tokens", *t.CachedTokens, maxDepth*2)
		}
		v.contam(f, t.ContaminationCheck)
		if t.Contaminated && t.ContaminationCheck != ContamContaminated {
			v.add(f+".contaminated", "requires contamination_check %q", ContamContaminated)
		}
		v.reps(f, t.Reps)
	}
}

// MaxCheckCalls caps the tool calls kept from one reply; more than one is already wrong.
const MaxCheckCalls = 8

// timing checks how fast a reply was written (BENCHMARK_SPEC §6.7).
func (v *validator) timing(f string, tm *ReplyTiming) {
	if tm == nil {
		return
	}
	v.nonNeg(f+".gen_tokens", tm.GenTokens, maxDepth)
	v.num(f+".decode_ms", tm.DecodeMs, 0)
	if tm.GenTokens < 2 || tm.DecodeMs <= 0 {
		v.add(f, "needs at least 2 tokens and a positive time")
	}
	if tm.InFlight < 1 || tm.InFlight > 100000 {
		v.add(f+".in_flight", "must be within 1..100000")
	}
	v.draft(f+".draft", tm.Draft)
}

func (v *validator) longScore(f string, s *float64) {
	if s != nil && !(*s >= 0 && *s <= 100) {
		v.add(f, "must be null or within 0..100")
	}
}

var fingerprintRE = regexp.MustCompile(`^[a-z][a-z0-9]{0,15}:[0-9a-f]{64}$`)

// maxMaker is the longest name of who quantized a model, in characters.
const maxMaker = 64

// plainText refuses text that a database or a page can't hold: invalid UTF-8 and control characters, except those in allowed.
func (v *validator) plainText(field, s, allowed string) {
	switch {
	case !utf8.ValidString(s):
		v.add(field, "must be valid UTF-8")
	case strings.ContainsFunc(s, func(r rune) bool { return unicode.IsControl(r) && !strings.ContainsRune(allowed, r) }):
		v.add(field, "must not contain control characters")
	}
}

// modelText refuses only what can't be stored. A damaged engine may write any other character.
func (v *validator) modelText(field, s string) {
	if !utf8.ValidString(s) || strings.Contains(s, "\x00") {
		v.add(field, "must be valid UTF-8 without the character NUL")
	}
}

func (v *validator) openedWith(field, way, block string) {
	v.plainText(field, block, "\n\r\t")
	if block != "" && way != WayOpened {
		v.add(field, "only with way opened_reply")
	}
	if len(block) > maxOpenedWith {
		v.add(field, "must be <= %d bytes", maxOpenedWith)
	}
}

func (v *validator) predicted(field string, s float64, skipped *string) {
	if !(s >= 0 && s <= 1e8) || s > 0 && (skipped == nil || *skipped != SkipTooSlow) {
		v.add(field, "the predicted seconds, only when skipped as too slow")
	}
}

func (v *validator) longTasks(l *LongTasks) {
	if l == nil {
		return
	}
	v.skip("long_tasks.skipped", l.Skipped)
	if (l.Skipped == nil) != (len(l.Tasks) > 0) {
		v.add("long_tasks.tasks", "required unless skipped, and empty when skipped")
	}
	if l.Skipped == nil && l.Way != WayChat && l.Way != WayOpened && l.Way != WayThinking {
		v.add("long_tasks.way", "must be chat, opened_reply or thinking")
	}
	v.predicted("long_tasks.predicted_s", l.PredictedS, l.Skipped)
	if l.NeedsCtx < 0 || l.NeedsCtx > maxDepth || l.NeedsCtx > 0 && (l.Skipped == nil || *l.Skipped != SkipCtx) {
		v.add("long_tasks.needs_ctx", "the needed context in tokens, only when skipped for the context")
	}
	v.nonNeg("long_tasks.retries", l.Retries, 0)
	v.longScore("long_tasks.client_score", l.ClientScore)
	seen := map[string]bool{}
	for i, t := range l.Tasks {
		f := fmt.Sprintf("long_tasks.tasks[%d]", i)
		if !inStrings(ValidLongTasks, t.ID) {
			v.add(f+".id", "must be faults, boxes or cheaper")
			continue
		}
		if seen[t.ID] {
			v.add(f+".id", "%s is listed twice", t.ID)
			continue
		}
		seen[t.ID] = true
		v.longScore(f+".client_score", t.ClientScore)
		if len(t.Rounds) > maxLongRounds {
			v.add(f+".rounds", "at most %d", maxLongRounds)
			continue
		}
		for j, r := range t.Rounds {
			g := fmt.Sprintf("%s.rounds[%d]", f, j)
			v.capTextAt(g+".reply", r.Reply, MaxLongReplyBytes)
			v.modelText(g+".reply", r.Reply)
			switch r.Error {
			case "", CheckErrHTTP, CheckErrTimeout, CheckErrTruncated, LongErrContext:
			default:
				v.add(g+".error", "must be http, timeout, truncated or context")
			}
			if r.Error != "" && r.Reply != "" {
				v.add(g+".reply", "must be empty when the round has an error")
			}
			v.nonNeg(g+".prompt_tokens", r.PromptTokens, maxDepth)
			v.nonNeg(g+".gen_tokens", r.GenTokens, maxDepth)
			v.nonNeg(g+".reasoning_tokens", r.ReasoningTokens, maxDepth)
			v.timing(g+".timing", r.Timing)
		}
	}
}

// engineChecks checks the form of the replies (BENCHMARK_SPEC §6.5). Whether they are right is up to suite/checks.
func (v *validator) engineChecks(list []EngineCheck) {
	seen := map[string]bool{}
	for i, c := range list {
		f := fmt.Sprintf("engine_checks[%d]", i)
		if !inStrings(ValidEngineChecks, c.ID) {
			v.add(f+".id", "must be dialog, tool_calls or json_schema")
		} else if seen[c.ID] {
			v.add(f+".id", "%s is listed twice", c.ID)
		}
		seen[c.ID] = true
		v.skip(f+".skipped", c.Skipped)
		if (c.Skipped == nil) != (len(c.Items) > 0) {
			v.add(f+".items", "required unless skipped, and empty when skipped")
		}
		if len(c.Items) > maxCheckItems {
			v.add(f+".items", "at most %d", maxCheckItems)
			continue
		}
		index := map[int]bool{}
		for j, it := range c.Items {
			g := fmt.Sprintf("%s.items[%d]", f, j)
			v.nonNeg(g+".index", it.Index, maxCheckItems)
			if index[it.Index] {
				v.add(g+".index", "%d is listed twice", it.Index)
			}
			index[it.Index] = true
			v.checkReply(g+".reply", it.Reply)
			if it.Plain != nil {
				v.checkReply(g+".plain", *it.Plain)
			}
		}
	}
}

func (v *validator) checkReply(f string, r CheckReply) {
	v.capTextAt(f+".text", r.Text, MaxCheckTextBytes)
	v.modelText(f+".text", r.Text)
	if len(r.Calls) > MaxCheckCalls {
		v.add(f+".calls", "at most %d", MaxCheckCalls)
	}
	for i, c := range r.Calls {
		v.capTextAt(fmt.Sprintf("%s.calls[%d].name", f, i), c.Name, maxCheckName)
		v.capTextAt(fmt.Sprintf("%s.calls[%d].arguments", f, i), c.Arguments, MaxCheckTextBytes)
		v.modelText(fmt.Sprintf("%s.calls[%d]", f, i), c.Name+c.Arguments)
	}
	if !inStrings([]string{"", CheckErrHTTP, CheckErrTimeout, CheckErrTruncated}, r.Error) {
		v.add(f+".error", "must be http, timeout or truncated")
	} else if r.Error != "" && (r.Text != "" || len(r.Calls) > 0) {
		v.add(f+".error", "a request that failed has no reply")
	}
}

// Cap shortens the texts of a reply to what a run document may hold. A shortened reply counts as cut.
func (r *CheckReply) Cap() {
	short := func(s string, n int) string {
		if len(s) > n {
			r.Cut = true
		}
		return CapUTF8(s, n)
	}
	r.Text = short(r.Text, MaxCheckTextBytes)
	r.Calls = r.Calls[:min(len(r.Calls), MaxCheckCalls)]
	for i, c := range r.Calls {
		r.Calls[i] = CheckCall{Name: short(c.Name, maxCheckName), Arguments: short(c.Arguments, MaxCheckTextBytes)}
	}
}

func (v *validator) skip(field string, s *string) {
	if s != nil && !inStrings(ValidSkipReasons, *s) {
		v.add(field, "unknown skip reason %q", *s)
	}
}

// capText reports an output text over MaxOutputBytes with the exact byte count, so a rejected
// run names both the field and how far over the cap it is.
func (v *validator) capText(field, s string) { v.capTextAt(field, s, MaxOutputBytes) }

func (v *validator) capTextAt(field, s string, limit int) {
	if len(s) > limit {
		v.add(field, "is %d bytes, over the %d-byte limit", len(s), limit)
	}
}

func inStrings(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

// Validate checks the document against the schema rules in DATA_MODEL §1 and
// BENCHMARK_SPEC §6-§8, §12. It returns ValidationErrors or nil.
func (r *Run) Validate() error {
	v := &validator{}

	if r.SchemaVersion > SchemaVersion || r.SchemaVersion < SchemaVersion-1 || r.SchemaVersion < 1 {
		v.add("schema_version", "unsupported version %d (supported: %d..%d)", r.SchemaVersion, max(SchemaVersion-1, 1), SchemaVersion)
	}
	if !suiteVersionRe.MatchString(r.SuiteVersion) {
		v.add("suite_version", "must be MAJOR.MINOR, got %q", r.SuiteVersion)
	}
	switch r.CacheBuster {
	case "", "nonce":
	default:
		v.add("cache_buster", "must be nonce or empty, got %q", r.CacheBuster)
	}
	if !containsMode(r.Mode) {
		v.add("mode", "must be one of run|compare|pelican, got %q", r.Mode)
	}
	if !containsProfile(r.Profile) {
		v.add("profile", "must be one of quick|standard|full|reasoning|pelican, got %q", r.Profile)
	}
	if r.Mode == ModeCompare && (r.SessionID == nil || *r.SessionID == "") {
		v.add("session_id", "required when mode is compare")
	}
	if r.Mode == ModePelican {
		if r.Profile != ProfilePelican {
			v.add("profile", "must be pelican when mode is pelican, got %q", r.Profile)
		}
		if r.Pelican == nil {
			v.add("pelican", "required when mode is pelican")
		} else {
			r.Pelican.validate(v)
		}
		if len(r.Perf) > 0 || len(r.Concurrency) > 0 || len(r.Scenarios) > 0 {
			v.add("mode", "a pelican canary must not carry perf, concurrency or scenarios")
		}
	} else if r.Pelican != nil {
		v.add("pelican", "only allowed when mode is pelican")
	}
	if r.Client.Version == "" {
		v.add("client.version", "required")
	}
	if h := r.Client.BuildHash; h != "" && !buildHashRe.MatchString(h) {
		v.add("client.build_hash", "must be 64 lowercase hex chars (sha256)")
	}
	if pk := r.Client.Pubkey; pk != "" {
		if b, err := base64.StdEncoding.DecodeString(pk); err != nil || len(b) != 32 {
			v.add("client.pubkey", "must be a base64 ed25519 public key (32 bytes)")
		}
	}
	if c := r.Challenge; c != nil {
		if !challengeIDRe.MatchString(c.ID) {
			v.add("challenge.id", "must be 16-64 lowercase hex chars")
		}
		if c.Seed > MaxChallengeSeed {
			v.add("challenge.seed", "must be <= 2^53-1")
		}
	}
	r.Provenance.validate(v)
	if r.StartedAt.IsZero() {
		v.add("started_at", "required")
	}
	v.num("duration_s", r.DurationS, 0)

	// Hardware
	hw := "hardware"
	switch r.Hardware.Source {
	case "", HardwareLocal, HardwareImported, HardwareRemote:
	default:
		v.add(hw+".source", "must be local, imported or remote")
	}
	hwKnown := r.Hardware.Source != HardwareRemote
	if hwKnown && r.Hardware.CPU.Model == "" {
		v.add(hw+".cpu.model", "required")
	}
	v.nonNeg(hw+".cpu.cores", r.Hardware.CPU.Cores, 100000)
	v.nonNeg(hw+".cpu.threads", r.Hardware.CPU.Threads, 100000)
	v.num(hw+".ram.total_gb", r.Hardware.RAM.TotalGB, 1e6)
	if hwKnown && len(r.Hardware.GPUs) == 0 && r.Engine.Backend != "cpu" {
		v.add(hw+".gpus", "at least one gpu required unless engine.backend is cpu")
	}
	for i, g := range r.Hardware.GPUs {
		p := fmt.Sprintf("%s.gpus[%d]", hw, i)
		if g.Name == "" {
			v.add(p+".name", "required")
		}
		v.num(p+".vram_gb", g.VRAMGB, 1e5)
		v.num(p+".power_limit_w", g.PowerLimitW, 1e5)
		if g.OtherComputeProcesses != nil {
			v.nonNeg(p+".other_compute_processes", *g.OtherComputeProcesses, 100000)
		}
	}

	if m := r.Microbench; m != nil {
		for name, x := range map[string]*float64{
			"ram_read_gbs": m.RAMReadGBs, "ram_write_gbs": m.RAMWriteGBs, "ram_copy_gbs": m.RAMCopyGBs,
			"ram_latency_ns": m.RAMLatencyNs, "vram_read_gbs": m.VRAMReadGBs, "vram_copy_gbs": m.VRAMCopyGBs,
			"h2d_gbs": m.H2DGBs, "d2h_gbs": m.D2HGBs, "fp16_tflops": m.FP16TFLOPS,
		} {
			v.nump("microbench."+name, x, 1e9)
		}
	}

	// Engine
	if r.Engine.Name == "" {
		v.add("engine.name", "required")
	}
	if u := r.Engine.SourceURL; u != "" {
		if msg := checkSourceURL(u); msg != "" {
			v.add("engine.source_url", "%s", msg)
		}
	}
	if b := r.Engine.SourceBranch; b != "" && !sourceRefRe.MatchString(b) {
		v.add("engine.source_branch", "must be <= 100 chars of [A-Za-z0-9._/-]")
	}
	if tg := r.Engine.SourceTag; tg != "" && !sourceRefRe.MatchString(tg) {
		v.add("engine.source_tag", "must be <= 100 chars of [A-Za-z0-9._/-]")
	}
	if ref := r.Engine.SourceRef; ref != "" && !sourceRefRe.MatchString(ref) {
		v.add("engine.source_ref", "must be <= 100 chars of [A-Za-z0-9._/-]")
	}
	if d := r.Engine.ReleaseDate; d != "" {
		if _, err := time.Parse("2006-01-02", d); err != nil {
			v.add("engine.release_date", "must be an RFC3339 date (YYYY-MM-DD)")
		}
	}
	v.nonNeg("engine.n_ctx", r.Engine.NCtx, maxDepth*4)
	v.nonNeg("engine.slots", r.Engine.Slots, 100000)
	if f := r.Engine.GPULayersFrac; f != nil && (*f < 0 || *f > 1) {
		v.add("engine.gpu_layers_frac", "must be within 0..1")
	}
	seenGPU := make(map[int]bool, len(r.Engine.GPUsUsed))
	for i, idx := range r.Engine.GPUsUsed {
		p := fmt.Sprintf("engine.gpus_used[%d]", i)
		if idx < 0 || idx >= len(r.Hardware.GPUs) {
			v.add(p, "must be an index into hardware.gpus")
			continue
		}
		if seenGPU[idx] {
			v.add(p, "duplicate GPU index")
		}
		seenGPU[idx] = true
	}

	// Model
	if strings.ContainsAny(r.Model.Evidence.FileName, `/\`) {
		v.add("model.evidence.file_name", "must be a basename, not a path")
	}
	if fp := r.Model.Evidence.FileFingerprint; fp != "" && !fingerprintRE.MatchString(fp) {
		v.add("model.evidence.file_fingerprint", "must be a method name, a colon and 64 hex digits")
	}
	if id := r.Model.UserConfirmed; id != nil {
		switch id.QuantizerSource {
		case "", MakerUser, MakerFile, MakerEngine:
		default:
			v.add("model.user_confirmed.quantizer_source", "must be user, file or engine")
		}
		// Uploads of clients before 0.3 name no source and stay valid as they are.
		if id.QuantizerSource != "" {
			v.plainText("model.user_confirmed.quantizer", id.Quantizer, "")
			if utf8.RuneCountInString(id.Quantizer) > maxMaker {
				v.add("model.user_confirmed.quantizer", "must be at most %d characters", maxMaker)
			}
		} else if strings.Contains(id.Quantizer, "\x00") {
			v.add("model.user_confirmed.quantizer", "must not contain control characters")
		}
		if id.QuantizerSource != "" && id.Quantizer == "" {
			v.add("model.user_confirmed.quantizer_source", "needs a quantizer")
		}
	}
	if sz := r.Model.Evidence.Size; sz != nil {
		if sz.WeightBytes <= 0 || sz.WeightBytes > maxModelBytes {
			v.add("model.evidence.size.weight_bytes", "must be within 1..%d; leave size out when it is unknown", int64(maxModelBytes))
		}
		if sz.EngramBytes < 0 || sz.EngramBytes > maxModelBytes {
			v.add("model.evidence.size.engram_bytes", "must be within 0..%d", int64(maxModelBytes))
		}
		if sizeSourceRank[sz.Source] == 0 {
			v.add("model.evidence.size.source", "must be file, ollama or engine")
		}
	}
	if g := r.Model.Evidence.GGUF; g != nil {
		if g.WeightBytes < 0 {
			v.add("model.evidence.gguf.weight_bytes", "must not be negative")
		}
		if g.ParamsTotal < 0 {
			v.add("model.evidence.gguf.params_total", "must not be negative")
		}
		if g.ParamsActive < 0 || g.ParamsActive > g.ParamsTotal {
			v.add("model.evidence.gguf.params_active", "must be within 0..params_total")
		}
		if g.KVBytesPerToken < 0 || g.KVSlidingBytesPerToken < 0 || g.KVSlidingWindow < 0 {
			v.add("model.evidence.gguf.kv_bytes_per_token", "KV geometry must not be negative")
		}
		if g.BlockCount < 0 {
			v.add("model.evidence.gguf.block_count", "must not be negative")
		}
	}

	// Perf
	for i, p := range r.Perf {
		f := fmt.Sprintf("perf[%d]", i)
		if p.Test == "" {
			v.add(f+".test", "required")
		}
		v.nonNeg(f+".depth", p.Depth, maxDepth)
		v.nonNeg(f+".depth_actual", p.DepthActual, maxDepth*2)
		v.nonNeg(f+".prompt_tokens", p.PromptTokens, maxDepth*2)
		v.nonNeg(f+".gen_tokens", p.GenTokens, maxDepth)
		if p.DepthActual > 0 && float64(p.DepthActual) < MinDepthReached*float64(p.Depth) {
			v.add(f+".depth_actual", "%d tokens is not a measurement at depth %d", p.DepthActual, p.Depth)
		}
		if iv := p.PrefillInterval; iv != nil {
			v.nonNeg(f+".prefill_interval.from_tokens", iv.FromTokens, maxDepth*2)
			v.nonNeg(f+".prefill_interval.to_tokens", iv.ToTokens, maxDepth*2)
			v.num(f+".prefill_interval.seconds", iv.Seconds, 0)
			v.num(f+".prefill_interval.pp", iv.PP, maxTokPerSec)
			if iv.ToTokens <= iv.FromTokens {
				v.add(f+".prefill_interval", "to_tokens must exceed from_tokens")
			}
		}
		v.nonNeg(f+".concurrency", p.Concurrency, 100000)
		v.stat(f+".pp", p.PP)
		v.stat(f+".tg", p.TG)
		v.stat(f+".ttft_ms", p.TTFTms)
		v.nump(f+".itl_p50_ms", p.ITLp50ms, 0)
		v.nump(f+".itl_p99_ms", p.ITLp99ms, 0)
		if p.TimingSource != "native" && p.TimingSource != "client" {
			if p.Skipped == nil {
				v.add(f+".timing_source", "must be native or client")
			}
		}
		v.skip(f+".skipped", p.Skipped)
		v.pctl(f+".itl_p50", p.ITLp50)
		v.pctl(f+".itl_p99", p.ITLp99)
		v.pctl(f+".itl_chunk_p50", p.ITLChunkP50)
		v.pctl(f+".itl_chunk_p99", p.ITLChunkP99)
		if p.CachedTokens != nil {
			v.nonNeg(f+".cached_tokens", *p.CachedTokens, maxDepth*2)
		}
		v.unit(f+".ignore_eos_honored", p.IgnoreEOSHonored)
		v.nump(f+".cv", p.CV, 0)
		switch p.Repeatability {
		case "", RepStable, RepNoisy, RepUnstable:
		default:
			v.add(f+".repeatability", "must be stable, noisy or unstable")
		}
		v.contam(f, p.ContaminationCheck)
		if p.Contaminated && p.ContaminationCheck != ContamContaminated {
			v.add(f+".contaminated", "requires contamination_check %q", ContamContaminated)
		}
		v.reps(f, p.Reps)
	}
	if len(r.Perf) == 0 && r.Failure == nil && r.Mode != ModePelican {
		v.add("perf", "must not be empty unless failure is set")
	}

	for i, c := range r.Concurrency {
		f := fmt.Sprintf("concurrency[%d]", i)
		v.nonNeg(f+".c", c.C, 100000)
		v.num(f+".agg_tg", c.AggTG, maxTokPerSec)
		v.num(f+".stream_tg_p50", c.StreamTGP50, maxTokPerSec)
		v.num(f+".ttft_p50_ms", c.TTFTP50ms, 0)
		v.num(f+".ttft_p99_ms", c.TTFTP99ms, 0)
		v.skip(f+".skipped", c.Skipped)
		v.pctl(f+".ttft_p50", c.TTFTP50)
		v.pctl(f+".ttft_p99", c.TTFTP99)
		if c.PeakInFlight != nil {
			v.nonNeg(f+".peak_in_flight", *c.PeakInFlight, 100000)
		}
		if c.EnginePeakRunning != nil {
			v.nonNeg(f+".engine_peak_running", *c.EnginePeakRunning, 100000)
		}
		v.contam(f, c.ContaminationCheck)
		if c.Contaminated && c.ContaminationCheck != ContamContaminated {
			v.add(f+".contaminated", "requires contamination_check %q", ContamContaminated)
		}
	}
	for i, p := range r.ConcurrencyPlan {
		f := fmt.Sprintf("concurrency_plan[%d]", i)
		v.nonNeg(f+".c", p.C, 100000)
		v.num(f+".est_gb", p.EstGB, 0)
		planDecision(v, f, p.Decision, p.Reason)
	}
	for i, p := range r.DepthPlan {
		f := fmt.Sprintf("depth_plan[%d]", i)
		v.nonNeg(f+".depth", p.Depth, maxDepth)
		v.num(f+".est_gb", p.EstGB, 0)
		v.nonNeg(f+".prompt_tokens", p.PromptTokens, maxDepth*2)
		v.num(f+".predicted_s", p.PredictedS, 0)
		planDecision(v, f, p.Decision, p.Reason)
	}
	if s := r.DepthStop; s != nil {
		if !inStrings(ValidDepthStops, s.Reason) {
			v.add("depth_stop.reason", "unknown reason %q", s.Reason)
		}
		v.nonNeg("depth_stop.depth", s.Depth, maxDepth)
		v.nonNeg("depth_stop.set_context", s.SetContext, maxDepth)
	}
	for i, s := range r.Scenarios {
		f := fmt.Sprintf("scenarios[%d]", i)
		if s.ID == "" {
			v.add(f+".id", "required")
		}
		for k, x := range s.Metrics {
			v.num(f+".metrics."+k, x, 0)
		}
		for k, xs := range s.Series {
			for j, x := range xs {
				v.num(fmt.Sprintf("%s.series.%s[%d]", f, k, j), x, 0)
			}
		}
		v.skip(f+".skipped", s.Skipped)
	}

	// Fidelity
	if fd := r.Fidelity; fd != nil {
		for i, o := range fd.Oracle {
			f := fmt.Sprintf("fidelity.oracle[%d]", i)
			v.capText(f+".text", o.Text)
			if o.Mode != "raw" && o.Mode != "chat" {
				v.add(f+".mode", "must be raw or chat")
			}
			v.nonNeg(f+".completion_tokens", o.CompletionTokens, 0)
			for j, pos := range o.TopLogprobs {
				for k, t := range pos {
					if math.IsNaN(t.LP) || t.LP > 0 {
						v.add(fmt.Sprintf("%s.top_logprobs[%d][%d].lp", f, j, k), "must be a number <= 0")
					}
				}
			}
		}
		for i, c := range fd.Canaries {
			f := fmt.Sprintf("fidelity.canaries[%d]", i)
			if c.Index < 0 || c.Index >= 300 {
				v.add(f+".index", "must be within 0..299")
			}
			v.capText(f+".text", c.Text)
		}
		if fd.SelfMatchRate != nil && (math.IsNaN(*fd.SelfMatchRate) || *fd.SelfMatchRate < 0 || *fd.SelfMatchRate > 1) {
			v.add("fidelity.self_match_rate", "must be within 0..1")
		}
		if ref := fd.Reference; ref != nil {
			v.num("fidelity.reference.kld_mean", ref.KLDMean, 0)
			v.num("fidelity.reference.kld_p99", ref.KLDP99, 0)
			for name, x := range map[string]float64{"top1_agree": ref.Top1Agree, "ref_in_top5": ref.RefInTop5, "coverage": ref.Coverage} {
				if math.IsNaN(x) || x < 0 || x > 1 {
					v.add("fidelity.reference."+name, "must be within 0..1")
				}
			}
			// A reference with no scored positions or no coverage cannot have measured a KL divergence:
			// it is either a placeholder or an attempt to claim a comparison that did not happen.
			if ref.PositionsScored <= 0 {
				v.add("fidelity.reference.positions_scored", "must be > 0 when a reference is present")
			}
			if math.IsNaN(ref.Coverage) || ref.Coverage <= 0 {
				v.add("fidelity.reference.coverage", "must be > 0 when a reference is present")
			}
			if ref.KLDMean == 0 && ref.PositionsScored == 0 {
				v.add("fidelity.reference.kld_mean", "cannot be 0 with zero scored positions")
			}
			// A bootstrap interval must bracket the mean and stay non-negative.
			switch len(ref.KLDCI) {
			case 0:
				// absent = the method does not provide an interval
			case 2:
				lo, hi := ref.KLDCI[0], ref.KLDCI[1]
				if math.IsNaN(lo) || math.IsInf(lo, 0) || math.IsNaN(hi) || math.IsInf(hi, 0) {
					v.add("fidelity.reference.kld_ci", "values must be finite")
				} else if lo < 0 || lo > ref.KLDMean || ref.KLDMean > hi || lo > hi {
					v.add("fidelity.reference.kld_ci", "must satisfy 0 <= lo <= kld_mean <= hi")
				}
			default:
				v.add("fidelity.reference.kld_ci", "must have exactly 2 values")
			}
		}
	}

	v.textSpeed(r.TextSpeed)
	v.engineChecks(r.EngineChecks)
	v.drafting(&r.Engine)

	// Tasks
	v.longTasks(r.LongTasks)
	if t := r.Tasks; t != nil {
		if t.Way != "" && t.Way != WayChat && t.Way != WayOpened {
			v.add("tasks.way", "must be chat or opened_reply")
		}
		v.openedWith("tasks.opened_with", t.Way, t.OpenedWith)
		v.nonNeg("tasks.retries", t.Retries, 0)
		v.skip("tasks.skipped", t.Skipped)
		v.predicted("tasks.predicted_s", t.PredictedS, t.Skipped)
		if t.Skipped != nil && len(t.Items) > 0 {
			v.add("tasks.items", "must be empty when skipped")
		}
		for i, it := range t.Items {
			f := fmt.Sprintf("tasks.items[%d]", i)
			v.capText(f+".output", it.Output)
			if !strings.HasPrefix(r.SuiteVersion, "1.") {
				v.modelText(f+".output", it.Output)
			}
			v.nonNeg(f+".index", it.Index, 0)
			v.nonNeg(f+".reasoning_tokens", it.ReasoningTokens, 0)
			if it.OffForm && it.ClientCorrect {
				v.add(f+".off_form", "an answer that does not have the asked form cannot be correct")
			}
			switch it.AnswerChannel {
			case "", AnswerChannelContent, AnswerChannelReasoning:
			default:
				v.add(f+".answer_channel", "must be content or reasoning")
			}
			if len(it.Forbidden) > maxForbidden || len(it.ForbiddenHit) > maxForbidden {
				v.add(f+".forbidden", "at most %d strings", maxForbidden)
			}
			for _, x := range append(append([]string(nil), it.Forbidden...), it.ForbiddenHit...) {
				if len(x) > maxForbiddenLen {
					v.add(f+".forbidden", "strings must be <= %d bytes", maxForbiddenLen)
					break
				}
			}
		}
		for k, s := range t.Summary {
			f := "tasks.summary." + k
			if s.N < 0 || s.Correct < 0 || s.Correct > s.N {
				v.add(f, "need 0 <= correct <= n")
			}
			if s.N > maxTaskItems || s.Errors > maxTaskItems {
				v.add(f, "at most %d items per family", maxTaskItems)
			}
			v.nonNeg(f+".errors", s.Errors, 0)
			v.nonNeg(f+".answer_in_reasoning", s.AnswerInReasoning, 0)
			if s.AnswerInReasoning > s.N {
				v.add(f+".answer_in_reasoning", "must be <= n")
			}
			v.nonNeg(f+".reasoning_channel", s.ReasoningChannel, 0)
			if s.ReasoningChannel > s.N {
				v.add(f+".reasoning_channel", "must be <= n")
			}
			v.nonNeg(f+".truncated_retry", s.TruncatedRetry, 0)
			if s.TruncatedRetry > s.N {
				v.add(f+".truncated_retry", "must be <= n")
			}
			v.nonNeg(f+".off_form", s.OffForm, 0)
			if s.OffForm > s.N-s.Correct {
				v.add(f+".off_form", "must be <= n - correct")
			}
			v.unit(f+".accuracy", s.Accuracy)
			if s.Accuracy != nil && s.N == 0 {
				v.add(f+".accuracy", "must be null when n is 0")
			}
		}
		if len(t.ForbiddenTokens) > maxForbidden {
			v.add("tasks.forbidden_tokens", "at most %d strings", maxForbidden)
		}
		for _, x := range t.ForbiddenTokens {
			if len(x) > maxForbiddenLen {
				v.add("tasks.forbidden_tokens", "strings must be <= %d bytes", maxForbiddenLen)
				break
			}
		}
		for i, tc := range t.TemplateChecks {
			f := fmt.Sprintf("tasks.template_checks[%d]", i)
			if tc.Structure == "" {
				v.add(f+".structure", "required")
			}
			v.nonNeg(f+".n", tc.N, 0)
			if tc.StructuredPass < 0 || tc.StructuredPass > tc.N || tc.PlainPass < 0 || tc.PlainPass > tc.N {
				v.add(f, "need 0 <= structured_pass, plain_pass <= n")
			}
			v.nonNeg(f+".structured_leaks", tc.StructuredLeaks, 0)
			v.nonNeg(f+".plain_leaks", tc.PlainLeaks, 0)
			v.nonNeg(f+".errors", tc.Errors, 0)
		}
	}

	// Accuracy (P8 qbench distributable suite, BENCHMARK_SPEC §8.5).
	if a := r.Accuracy; a != nil {
		if a.Suite != "qbench" {
			v.add("accuracy.suite", "must be qbench")
		}
		if a.Version == "" {
			v.add("accuracy.version", "required")
		}
		if len(a.Benches) == 0 {
			v.add("accuracy.benches", "must not be empty")
		}
		seenBench := map[string]bool{}
		for i, b := range a.Benches {
			f := fmt.Sprintf("accuracy.benches[%d]", i)
			if !inStrings(ValidAccuracyBenches, b.ID) {
				v.add(f+".id", "unknown bench id %q", b.ID)
			}
			if seenBench[b.ID] {
				v.add(f+".id", "duplicate bench id %q", b.ID)
			}
			seenBench[b.ID] = true
			v.skip(f+".skipped", b.Skipped)
			v.nonNeg(f+".summary.errors", b.Summary.Errors, 0)
			if b.Summary.N < 0 || b.Summary.Correct < 0 || b.Summary.Correct > b.Summary.N {
				v.add(f+".summary", "need 0 <= correct <= n")
			}
			v.unit(f+".summary.accuracy", b.Summary.Accuracy)
			if b.Summary.Accuracy != nil && b.Summary.N == 0 {
				v.add(f+".summary.accuracy", "must be null when n is 0")
			}
			if b.Summary.Accuracy != nil && b.Summary.N > 0 &&
				math.Abs(*b.Summary.Accuracy-float64(b.Summary.Correct)/float64(b.Summary.N)) > 1e-9 {
				v.add(f+".summary.accuracy", "must equal correct/n")
			}
			seenIdx := map[int]bool{}
			n, correct, errors := 0, 0, 0
			for j, it := range b.Items {
				g := fmt.Sprintf("%s.items[%d]", f, j)
				v.nonNeg(g+".index", it.Index, 0)
				if seenIdx[it.Index] {
					v.add(g+".index", "duplicate item index %d", it.Index)
				}
				seenIdx[it.Index] = true
				v.capText(g+".answer", it.Answer)
				v.num(g+".duration_s", it.DurationS, 0)
				v.nonNeg(g+".completion_tokens", it.CompletionTokens, 0)
				if len(it.Name) > 128 {
					v.add(g+".name", "must be <= 128 bytes")
				}
				if len(it.Got) > 512 {
					v.add(g+".got", "must be <= 512 bytes")
				}
				if len(it.Gold) > 512 {
					v.add(g+".gold", "must be <= 512 bytes")
				}
				if len(it.Error) > 1024 {
					v.add(g+".error", "must be <= 1024 bytes")
				}
				if it.Errored {
					if it.OK {
						v.add(g+".ok", "must be false when errored")
					}
					if it.ErrorKind == "" {
						v.add(g+".error_kind", "required when errored")
					} else if !inStrings(ValidAccuracyErrorKinds, it.ErrorKind) {
						v.add(g+".error_kind", "unknown error kind %q", it.ErrorKind)
					}
					errors++
				} else {
					if it.ErrorKind != "" {
						v.add(g+".error_kind", "only allowed when errored")
					}
					n++
					if it.OK {
						correct++
					}
				}
			}
			if b.Summary.N != n || b.Summary.Correct != correct || b.Summary.Errors != errors {
				v.add(f+".summary", "counts must match items (n=%d correct=%d errors=%d)", n, correct, errors)
			}
		}
	}

	if t := r.TelemetrySummary; t != nil {
		v.num("telemetry_summary.sample_hz", t.SampleHz, 0)
		for k, p := range t.Phases {
			f := "telemetry_summary.phases." + k
			v.num(f+".duration_s", p.DurationS, 0)
			v.num(f+".cpu_util_avg", p.CPUUtilAvg, 0)
			v.num(f+".ram_peak_gb", p.RAMPeakGB, 0)
			v.num(f+".ram_avg_gb", p.RAMAvgGB, 0)
			v.nump(f+".energy_j", p.EnergyJ, 0)
			v.nump(f+".j_per_token", p.JPerToken, 0)
			for name, xs := range map[string][]float64{"gpu_util_avg": p.GPUUtilAvg, "gpu_util_p95": p.GPUUtilP95, "vram_peak_gb": p.VRAMPeakGB, "power_avg_w": p.PowerAvgW, "temp_avg_c": p.TempAvgC, "temp_max_c": p.TempMaxC} {
				for j, x := range xs {
					v.num(fmt.Sprintf("%s.%s[%d]", f, name, j), x, 0)
				}
			}
		}
	}

	for i, s := range r.Skips {
		if !inStrings(ValidSkipReasons, s.Reason) {
			v.add(fmt.Sprintf("skips[%d].reason", i), "unknown skip reason %q", s.Reason)
		}
	}
	if r.Failure != nil {
		if !inStrings(ValidFailureClasses, r.Failure.Class) {
			v.add("failure.class", "unknown failure class %q", r.Failure.Class)
		}
		if r.Failure.Class == FailHarness {
			// Curation-only: a client cannot excuse its own failure from support/reliability verdicts.
			v.add("failure.class", "harness_error is assigned by server-side curation, not by clients")
		}
		if len(r.Failure.LogTail) > MaxLogTail {
			v.add("failure.log_tail", "exceeds %d bytes", MaxLogTail)
		}
	}

	if len(v.errs) == 0 {
		return nil
	}
	return v.errs
}

// CapUTF8 returns s truncated to at most n bytes without splitting a UTF-8 rune. It is the one
// cap used for output text: at creation and again after scrubbing, which can lengthen a short
// username or hostname into "<redacted>".
func CapUTF8(s string, n int) string {
	if len(s) <= n {
		return s
	}
	s = s[:n]
	for len(s) > 0 && !utf8.ValidString(s) {
		s = s[:len(s)-1]
	}
	return s
}

// CapLongReply shortens the reply of a long task to its cap. It keeps the end. cut reports whether text was dropped.
func CapLongReply(s string) (out string, cut bool) {
	if len(s) <= MaxLongReplyBytes {
		return s, false
	}
	s = s[len(s)-MaxLongReplyBytes:]
	for len(s) > 0 && !utf8.RuneStart(s[0]) {
		s = s[1:]
	}
	return s, true
}

// CheckSizes reports every output text over MaxOutputBytes, with the exact field path and byte
// count. It is the pre-upload check the client runs when it builds a run: an oversized output is
// caught at creation instead of being discovered when the run is uploaded.
func (r *Run) CheckSizes() error {
	v := &validator{}
	if fd := r.Fidelity; fd != nil {
		for i, o := range fd.Oracle {
			v.capText(fmt.Sprintf("fidelity.oracle[%d].text", i), o.Text)
		}
		for i, c := range fd.Canaries {
			v.capText(fmt.Sprintf("fidelity.canaries[%d].text", i), c.Text)
		}
	}
	if t := r.Tasks; t != nil {
		for i, it := range t.Items {
			v.capText(fmt.Sprintf("tasks.items[%d].output", i), it.Output)
		}
	}
	v.longTasks(r.LongTasks)
	v.engineChecks(r.EngineChecks)
	if a := r.Accuracy; a != nil {
		for i, b := range a.Benches {
			for j, it := range b.Items {
				v.capText(fmt.Sprintf("accuracy.benches[%d].items[%d].answer", i, j), it.Answer)
			}
		}
	}
	if len(v.errs) == 0 {
		return nil
	}
	return v.errs
}

// CheckDocSize reports an encoded run document over MaxDocBytes. n is the size of the JSON that
// will be sent (compact, after scrubbing), not the indented file on disk.
func CheckDocSize(n int) error {
	if n > MaxDocBytes {
		return fmt.Errorf("run document is %d bytes, over the %d-byte (%d MiB) limit", n, MaxDocBytes, MaxDocBytes>>20)
	}
	return nil
}

func containsMode(m Mode) bool {
	for _, x := range ValidModes {
		if x == m {
			return true
		}
	}
	return false
}

func containsProfile(p Profile) bool {
	for _, x := range ValidProfiles {
		if x == p {
			return true
		}
	}
	return false
}

// DecodeAndValidate reads one run document (at most MaxDocBytes), rejects
// unknown fields and trailing data, then validates it.
func DecodeAndValidate(rd io.Reader) (*Run, error) {
	data, err := io.ReadAll(io.LimitReader(rd, MaxDocBytes+1))
	if err != nil {
		return nil, fmt.Errorf("reading run document: %w", err)
	}
	if len(data) > MaxDocBytes {
		return nil, fmt.Errorf("run document exceeds %d bytes (%d MiB)", MaxDocBytes, MaxDocBytes>>20)
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var run Run
	if err := dec.Decode(&run); err != nil {
		return nil, fmt.Errorf("decoding run document: %w", err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, errors.New("decoding run document: trailing data after JSON value")
	}
	if err := run.Validate(); err != nil {
		return &run, err
	}
	return &run, nil
}

var sourceRefRe = regexp.MustCompile(`^[A-Za-z0-9._/\-]{1,100}$`)

// checkSourceURL accepts public https repository URLs only (no credentials, no local hosts).
func checkSourceURL(raw string) string {
	if len(raw) > 300 {
		return "too long (max 300)"
	}
	u, err := url.Parse(raw)
	if err != nil || u.Scheme != "https" || u.Host == "" {
		return "must be an https URL"
	}
	if u.User != nil {
		return "must not contain credentials"
	}
	h := strings.ToLower(u.Hostname())
	if h == "localhost" || !strings.Contains(h, ".") || net.ParseIP(h) != nil {
		return "must be a public host name"
	}
	return ""
}

var (
	sha256HexRe = regexp.MustCompile(`^[0-9a-f]{64}$`)
	keyIDRe     = regexp.MustCompile(`^[0-9a-f]{16}$`)
)

// validate checks the audit-only provenance section (nil is valid).
func (p *Provenance) validate(v *validator) {
	if p == nil {
		return
	}
	if e := p.EngineProfile; e != nil {
		if e.ID == "" {
			v.add("provenance.engine_profile.id", "required")
		}
		if !sha256HexRe.MatchString(e.SHA256) {
			v.add("provenance.engine_profile.sha256", "must be 64 lowercase hex chars (sha256)")
		}
	}
	if m := p.Manifest; m != nil {
		if !sha256HexRe.MatchString(m.SHA256) {
			v.add("provenance.manifest.sha256", "must be 64 lowercase hex chars (sha256)")
		}
		if !keyIDRe.MatchString(m.KeyID) {
			v.add("provenance.manifest.key_id", "must be 16 lowercase hex chars")
		}
		if m.SuiteVersion != "" && !suiteVersionRe.MatchString(m.SuiteVersion) {
			v.add("provenance.manifest.suite_version", "must be MAJOR.MINOR, got %q", m.SuiteVersion)
		}
		if e := m.Engine; e != nil {
			if e.ID == "" {
				v.add("provenance.manifest.engine.id", "required")
			}
			switch e.Channel {
			case "", "latest", "pinned":
			default:
				v.add("provenance.manifest.engine.channel", "must be latest or pinned, got %q", e.Channel)
			}
			if e.Fallback && e.FallbackReason == "" {
				v.add("provenance.manifest.engine.fallback_reason", "required when fallback is true")
			}
			for i, a := range e.Assets {
				if a.Name == "" {
					v.add(fmt.Sprintf("provenance.manifest.engine.assets[%d].name", i), "required")
				}
				if !sha256HexRe.MatchString(a.SHA256) {
					v.add(fmt.Sprintf("provenance.manifest.engine.assets[%d].sha256", i), "must be 64 lowercase hex chars (sha256)")
				}
			}
		}
	}
	if lc := p.LaunchContext; lc != nil {
		v.nonNeg("provenance.launch_context.tokens", lc.Tokens, maxDepth)
		v.nonNeg("provenance.launch_context.base_tokens", lc.BaseTokens, maxDepth)
		v.num("provenance.launch_context.est_gb", lc.EstGB, 0)
		v.num("provenance.launch_context.budget_gb", lc.BudgetGB, 0)
		if len(lc.Reason) > MaxLaunchArgvLen {
			v.add("provenance.launch_context.reason", "longer than %d bytes", MaxLaunchArgvLen)
		}
	}
	if len(p.LaunchArgv) > MaxLaunchArgv {
		v.add("provenance.launch_argv", "at most %d entries", MaxLaunchArgv)
	}
	for i, a := range p.LaunchArgv {
		if len(a) > MaxLaunchArgvLen {
			v.add(fmt.Sprintf("provenance.launch_argv[%d]", i), "longer than %d bytes", MaxLaunchArgvLen)
		}
	}
	if r := p.Restrictions; r != nil {
		if r.MaxConcurrency < 0 || r.MaxConcurrency > 100000 {
			v.add("provenance.restrictions.max_concurrency", "must be within 0..100000")
		}
		if r.MaxContext < 0 || r.MaxContext > maxDepth*4 {
			v.add("provenance.restrictions.max_context", "must be within 0..%d", maxDepth*4)
		}
		for i, c := range r.Concurrency {
			if c < 0 || c > 100000 {
				v.add(fmt.Sprintf("provenance.restrictions.concurrency[%d]", i), "must be within 0..100000")
			}
		}
		for i, d := range r.Depths {
			if d < 0 || d > maxDepth {
				v.add(fmt.Sprintf("provenance.restrictions.depths[%d]", i), "must be within 0..%d", maxDepth)
			}
		}
	}
}
