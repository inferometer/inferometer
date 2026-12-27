package upload

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/checks"
	"github.com/inferometer/inferometer/suite/textspeed"
)

// Encode returns the exact JSON document that Upload sends (before gzip).
func Encode(run *schema.Run) ([]byte, error) {
	return json.MarshalIndent(run, "", "  ")
}

// Sections lists every top-level key of the document with its encoded size in bytes.
func Sections(run *schema.Run) (names []string, sizes map[string]int, err error) {
	raw, err := json.Marshal(run)
	if err != nil {
		return nil, nil, err
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, nil, err
	}
	sizes = map[string]int{}
	for k, v := range m {
		names = append(names, k)
		sizes[k] = len(v)
	}
	sort.Strings(names)
	return names, sizes, nil
}

// Preview renders the human summary of what will be uploaded. telemetryBytes < 0 means no
// telemetry blob accompanies the run. The caller passes the already-scrubbed run.
func Preview(run *schema.Run, telemetryBytes int64) string {
	var b strings.Builder
	p := func(f string, a ...any) { fmt.Fprintf(&b, f+"\n", a...) }
	p("Upload preview")
	p("  Engine:    %s %s (backend %s%s)", run.Engine.Name, run.Engine.Version, orDash(run.Engine.Backend), backendVia(run.Engine.BackendSource))
	if mi := run.Model.UserConfirmed; mi != nil {
		p("  Model:     %s  %s  %s  (quantizer %s%s)", orDash(mi.BaseModel), orDash(mi.Quant), orDash(mi.Format), orDash(mi.Quantizer), makerVia(mi.QuantizerSource))
	} else {
		p("  Model:     (not confirmed)")
	}
	if line := ModelFileLine(run.Model.Evidence); line != "" {
		p("  Model file: %s", line)
	}
	hw := run.Hardware
	gpus := make([]string, 0, len(hw.GPUs))
	for _, g := range hw.GPUs {
		gpus = append(gpus, fmt.Sprintf("%s %.0f GB", g.Name, g.VRAMGB))
	}
	p("  Hardware:  %s | %s | %.0f GB RAM | %s %s", orDash(strings.Join(gpus, ", ")), orDash(hw.CPU.Model), hw.RAM.TotalGB, hw.OS.Name, hw.OS.Version)
	p("  Run:       profile=%s mode=%s complete=%v duration=%.0fs suite=%s client=%s", run.Profile, run.Mode, run.Complete, run.DurationS, run.SuiteVersion, run.Client.Version)
	for _, pr := range run.Perf {
		if pr.Concurrency > 1 || pr.Depth != 0 {
			continue
		}
		switch {
		case pr.PP != nil && strings.HasPrefix(pr.Test, "pp"):
			p("  Key:       %s = %.1f t/s (median of %d)", pr.Test, pr.PP.Median, pr.PP.N)
		case pr.TG != nil && strings.HasPrefix(pr.Test, "tg"):
			p("  Key:       %s = %.1f t/s (median of %d)", pr.Test, pr.TG.Median, pr.TG.N)
		}
	}
	p("  Counts:    %d perf, %d concurrency, %d scenarios, %d skips, %d hardware warnings",
		len(run.Perf), len(run.Concurrency), len(run.Scenarios), len(run.Skips), len(hw.DetectionWarnings))
	for _, line := range ValidityLines(run) {
		p("  Validity:  %s", line)
	}
	for _, line := range TextSpeedLines(run) {
		p("  Text kinds: %s", line)
	}
	for _, line := range CheckLines(run) {
		p("  Engine checks: %s", line)
	}
	for _, line := range TaskLines(run) {
		p("  Tasks:     %s", line)
	}
	for _, line := range AccuracyLines(run) {
		p("  Exam:      %s", line)
	}
	if run.Engine.LaunchCmdRaw != "" {
		p("  Launch:    %s", run.Engine.LaunchCmdRaw)
	}
	for _, line := range ProvenanceLines(run) {
		p("  %s", line)
	}
	p("  Install id: %s (random, per install; not linked to a person)", orDash(run.Client.InstallID))
	p("  Identity:  public key %s; build hash %s (the private key never leaves this machine)", orDash(run.Client.Pubkey), orDash(run.Client.BuildHash))
	p("  Client:    inferometer %s (%s/%s), commit %s%s, %s", orDash(run.Client.Version), run.Client.OS, run.Client.Arch,
		orDash(run.Client.Commit), map[bool]string{true: " (modified)", false: ""}[run.Client.Modified], orDash(run.Client.GoVersion))
	if run.Challenge != nil {
		p("  Challenge: id %s, seed %d (server-issued; selects extra task and canary items)", run.Challenge.ID, run.Challenge.Seed)
	} else {
		p("  Challenge: none (the run will be labelled unchallenged)")
	}

	names, sizes, err := Sections(run)
	if err == nil {
		p("")
		p("Sections that will be sent (top-level keys of the JSON document):")
		for _, n := range names {
			p("  - %-18s %7d bytes", n, sizes[n])
		}
	}
	if raw, err := json.Marshal(run); err == nil {
		var gz bytes.Buffer
		zw := gzip.NewWriter(&gz)
		_, _ = zw.Write(raw)
		_ = zw.Close()
		p("Total: %d bytes JSON, %d bytes gzip", len(raw), gz.Len())
	}
	if telemetryBytes >= 0 {
		p("Plus a telemetry time series (%d bytes, zstd JSON lines: GPU/CPU/RAM samples, timestamps, phase names).", telemetryBytes)
	} else {
		p("No telemetry time series will be sent.")
	}
	p("Never sent: API keys, endpoint URL, hostname, username, IP addresses, full file paths. Use --show-json to see the full document.")
	p("By uploading you agree to the Inferometer data terms (https://inferometer.fyi/privacy): the service may store and publish these results.")
	return b.String()
}

// MakerSource says in words where the name of the quantizer comes from.
func MakerSource(source string) string {
	return map[string]string{schema.MakerUser: "typed by you", schema.MakerFile: "from the model file's own metadata", schema.MakerEngine: "reported by the engine"}[source]
}

func makerVia(source string) string {
	if s := MakerSource(source); s != "" {
		return ", " + s
	}
	return ""
}

// ModelFileLine says what the run records about the model file; "" = nothing.
func ModelFileLine(e schema.ModelEvidence) string {
	var parts []string
	if e.FileName != "" {
		parts = append(parts, e.FileName)
	}
	if e.Size != nil {
		parts = append(parts, fmt.Sprintf("%.1f GB", float64(e.Size.WeightBytes)/1e9))
	}
	if e.HFRepo != "" {
		parts = append(parts, "Hugging Face repo "+e.HFRepo)
	}
	if e.FileFingerprint != "" {
		parts = append(parts, "fingerprint "+e.FileFingerprint)
	}
	if e.FileSHA256 != "" {
		parts = append(parts, "sha256 "+e.FileSHA256)
	}
	return strings.Join(parts, " | ")
}

// ProvenanceLines renders the audit-trail section (run.provenance) as a short "Provenance:" block: profile id
// and short hash, manifest short hash with engine id@pin and asset count, launch argv size. Audit only; the
// full values are in the JSON (--show-json, --dry-run). Nil when the run has no provenance.
func ProvenanceLines(run *schema.Run) []string {
	pv := run.Provenance
	if pv == nil {
		return nil
	}
	short := func(h string) string {
		if len(h) > 12 {
			return h[:12]
		}
		return h
	}
	out := []string{"Provenance (audit trail only, not used for ranking):"}
	if e := pv.EngineProfile; e != nil {
		out = append(out, fmt.Sprintf("  engine profile  %s  sha256 %s", e.ID, short(e.SHA256)))
	}
	if m := pv.Manifest; m != nil {
		line := fmt.Sprintf("  manifest        sha256 %s  key %s", short(m.SHA256), orDash(m.KeyID))
		if e := m.Engine; e != nil {
			line += fmt.Sprintf("  engine %s@%s, %d assets", e.ID, orDash(e.Pin), len(e.Assets))
			if e.Channel != "" {
				line += fmt.Sprintf(", channel %s", e.Channel)
			}
			if e.ResolvedTag != "" && e.ResolvedTag != e.Pin {
				line += fmt.Sprintf(" -> %s", e.ResolvedTag)
			}
			if e.Fallback {
				line += " (fallback to pin)"
			}
		}
		out = append(out, line)
	}
	if n := len(pv.LaunchArgv); n > 0 {
		out = append(out, fmt.Sprintf("  launch argv     %d arguments (paths reduced to file names)", n))
	}
	if len(out) == 1 {
		return nil
	}
	return out
}

// ValidityLines summarizes the suite 1.3 measurement-validity fields that are uploaded, so the user sees what
// they say about the run before confirming. The full values are in the JSON (--show-json).
func ValidityLines(run *schema.Run) []string {
	var out []string
	var cacheHit, cacheUnverified, contaminated, remeasured, unavailable, notReached, lowConf, unstable, measured int
	for _, pr := range run.Perf {
		if pr.Skipped != nil || len(pr.Reps) == 0 {
			continue
		}
		measured++
		switch {
		case pr.CacheHit == nil:
			cacheUnverified++
		case *pr.CacheHit:
			cacheHit++
		}
		switch pr.ContaminationCheck {
		case schema.ContamContaminated:
			contaminated++
		case schema.ContamRemeasured:
			remeasured++
		case schema.ContamUnavailable:
			unavailable++
		}
		if pr.Repeatability == schema.RepUnstable {
			unstable++
		}
		for _, q := range []*schema.Pctl{pr.ITLp50, pr.ITLp99, pr.ITLChunkP50, pr.ITLChunkP99} {
			if q != nil && !q.Valid {
				lowConf++
			}
		}
	}
	for _, c := range run.Concurrency {
		if c.Skipped != nil {
			continue
		}
		switch c.ContaminationCheck {
		case schema.ContamContaminated:
			contaminated++
		case schema.ContamRemeasured:
			remeasured++
		case schema.ContamUnavailable:
			unavailable++
		}
		if c.ConcurrencyNotReached {
			notReached++
		}
	}
	if measured > 0 {
		out = append(out, fmt.Sprintf("cache check: %d of %d perf tests marked cache hit, %d unverified (engine reports no cached tokens)", cacheHit, measured, cacheUnverified))
		if run.CacheBuster != "" {
			out = append(out, fmt.Sprintf("cache control: %s fallback used (a fresh nonce prefixes every perf request; with resident engines this is in addition to the launch flag)", run.CacheBuster))
		}
		out = append(out, fmt.Sprintf("foreign traffic: %d points contaminated, %d re-measured clean, %d unchecked (engine exposes no counters)", contaminated, remeasured, unavailable))
		out = append(out, fmt.Sprintf("percentiles: %d low-confidence ITL percentiles (shown with 95%% intervals); %d tests unstable (cv > 10%%)", lowConf, unstable))
	}
	if notReached > 0 {
		out = append(out, fmt.Sprintf("concurrency: %d levels did not reach their target", notReached))
	}
	var gpus []string
	for i, g := range run.Hardware.GPUs {
		if g.OtherComputeProcesses != nil {
			gpus = append(gpus, fmt.Sprintf("GPU %d: %d", i, *g.OtherComputeProcesses))
		}
	}
	if len(gpus) > 0 {
		out = append(out, "other compute processes on the GPUs (count only): "+strings.Join(gpus, ", "))
	}
	return out
}

// CheckLines summarizes the graded engine checks, one line per check.
func CheckLines(run *schema.Run) []string {
	names := map[string]string{schema.CheckDialog: "chat over several turns", schema.CheckToolCalls: "tool calls", schema.CheckJSONSchema: "JSON output"}
	var out []string
	for _, r := range checks.Summary(run) {
		if r.Skipped != "" {
			out = append(out, fmt.Sprintf("%s not run (%s)", names[r.ID], r.Skipped))
			continue
		}
		line := fmt.Sprintf("%s %d of %d right", names[r.ID], r.Passed, r.Total)
		if r.EngineFaults > 0 {
			line += fmt.Sprintf(", %d wrong because of the engine", r.EngineFaults)
		}
		if r.ModelFaults > 0 {
			line += fmt.Sprintf(", %d wrong because of the model", r.ModelFaults)
		}
		if r.Errors > 0 {
			line += fmt.Sprintf(", %d without an answer", r.Errors)
		}
		out = append(out, line)
	}
	return out
}

// TextSpeedLines summarizes the decode speed by kind of text: the fixed test, then the long tasks.
func TextSpeedLines(run *schema.Run) []string {
	parts := map[string][]string{}
	for _, r := range textspeed.Summary(run) {
		s := fmt.Sprintf("%s %.1f t/s", r.Kind, r.TG)
		if r.InFlight > 1 {
			s += fmt.Sprintf(" (%d at once)", r.InFlight)
		}
		parts[r.Source] = append(parts[r.Source], s)
	}
	var out []string
	for _, src := range []string{textspeed.SourceTest, textspeed.SourceTasks} {
		if len(parts[src]) > 0 {
			out = append(out, src+": "+strings.Join(parts[src], ", "))
		}
	}
	if d := run.Engine.Drafting; d != nil && d.Suspected != nil {
		g := d.Suspected.Texts
		out = append(out, fmt.Sprintf("drafting suspected, not reported: %s %.1f t/s, %s %.1f t/s", g.Fast, g.FastTG, g.Slow, g.SlowTG))
	}
	return out
}

// TaskLines summarizes the questions of a run: the quick questions, the long tasks and the chat-template checks.
func TaskLines(run *schema.Run) []string {
	if run.Tasks == nil && run.LongTasks == nil {
		return nil
	}
	t := run.Tasks
	if t == nil {
		t = &schema.Tasks{}
	}
	var out []string
	if major, _ := taskgrade.Version(run.SuiteVersion); major >= 2 {
		out = taskgrade.QuickLines(t)
	} else {
		n, errs := 0, 0
		for _, s := range t.Summary {
			n, errs = n+s.N, errs+s.Errors
		}
		if n+errs > 0 {
			out = append(out, fmt.Sprintf("%d items scored, %d harness errors excluded from accuracy", n, errs))
		}
	}
	if run.LongTasks != nil {
		out = append(out, taskgrade.LongLines(run.LongTasks)...)
	}
	var parts []string
	for _, c := range t.TemplateChecks {
		if c.N == 0 {
			parts = append(parts, c.Structure+" skipped")
			continue
		}
		parts = append(parts, fmt.Sprintf("%s %d/%d (plain %d/%d, leaks %d)", c.Structure, c.StructuredPass, c.N, c.PlainPass, c.N, c.StructuredLeaks+c.PlainLeaks))
	}
	if len(parts) > 0 {
		out = append(out, "chat-template checks (structured pass / pairs): "+strings.Join(parts, "; "))
	}
	return out
}

// AccuracyLines summarizes the P8 qbench accuracy section (BENCHMARK_SPEC §8.5): overall scored/error
// counts and one line per bench with accuracy and errors. Skipped benches name their reason.
func AccuracyLines(run *schema.Run) []string {
	a := run.Accuracy
	if a == nil {
		return nil
	}
	var n, correct, errs int
	for _, b := range a.Benches {
		n += b.Summary.N
		correct += b.Summary.Correct
		errs += b.Summary.Errors
	}
	out := []string{fmt.Sprintf("%d questions scored, %d correct, %d errors (%s %s)", n, correct, errs, a.Suite, a.Version)}
	for _, b := range a.Benches {
		if b.Skipped != nil {
			out = append(out, fmt.Sprintf("%s skipped (%s)", b.ID, *b.Skipped))
			continue
		}
		acc := "withheld"
		if b.Summary.N > 0 {
			acc = fmt.Sprintf("%.1f%% (%d/%d)", 100*float64(b.Summary.Correct)/float64(b.Summary.N), b.Summary.Correct, b.Summary.N)
		}
		if b.Summary.Errors > 0 {
			acc += fmt.Sprintf(", %d errors", b.Summary.Errors)
		}
		out = append(out, b.ID+" "+acc)
	}
	return out
}

func orDash(s string) string {
	if strings.TrimSpace(s) == "" {
		return "-"
	}
	return s
}

func backendVia(src string) string {
	if src == "" {
		return ""
	}
	return ", via " + src
}
