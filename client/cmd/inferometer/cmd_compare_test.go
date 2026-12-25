package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/client/internal/orchestrator"
	"github.com/inferometer/inferometer/client/internal/phases"
	"github.com/inferometer/inferometer/client/internal/provenance"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
)

// quickAdapter answers instantly with synthetic timing marks.
type quickAdapter struct {
	pp, tg float64
	// Crash simulation for the sweep durability tests.
	failConcOver   int
	failPromptOver int
	slots          int
}

func (q *quickAdapter) Name() string                                       { return "fake" }
func (q *quickAdapter) Detect(context.Context) (int, error)                { return 100, nil }
func (q *quickAdapter) ParseFlags(string) (map[string]any, map[string]any) { return nil, nil }
func (q *quickAdapter) Capabilities() adapters.Caps {
	return adapters.Caps{Tokenize: true, RawCompletions: true, MaxSlots: 4}
}
func (q *quickAdapter) Probe(context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	slots := q.slots
	if slots == 0 {
		slots = 4
	}
	return schema.EngineInfo{Name: "fake", NCtx: 65536, Slots: slots}, schema.ModelInfo{}, nil
}
func tok(s string) int { return int(math.Ceil(float64(len(s)) / 3.7)) }
func (q *quickAdapter) Tokenize(_ context.Context, t string) (int, bool, error) {
	return tok(t), true, nil
}
func (q *quickAdapter) Complete(ctx context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	txt := r.Prompt
	for _, m := range r.Messages {
		txt += m.Content
	}
	n := r.MaxTokens
	if n < 1 {
		n = 1
	}
	np := tok(txt)
	if q.failConcOver > 0 {
		if _, conc, ok := runner.SimFromContext(ctx); ok && conc > q.failConcOver {
			return adapters.GenResult{}, fmt.Errorf("CUDA error: out of memory at concurrency %d", conc)
		}
	}
	if q.failPromptOver > 0 && np > q.failPromptOver {
		return adapters.GenResult{}, fmt.Errorf("CUDA error: out of memory at %d prompt tokens", np)
	}
	t0 := time.Now()
	first := t0.Add(time.Duration(float64(np) / q.pp * float64(time.Second)))
	gap := time.Duration(float64(time.Second) / q.tg)
	res := adapters.GenResult{PromptTokens: np, CompletionTokens: n, FinishReason: "length", Text: "ok", T0: t0, TFirst: first}
	for i := 0; i < n; i++ {
		res.Chunks = append(res.Chunks, adapters.ChunkMark{At: first.Add(time.Duration(i) * gap), Tokens: 1})
	}
	res.TLast = res.Chunks[n-1].At
	return res, nil
}

func TestLaunchExtraArgsFromCatalog(t *testing.T) {
	rs := &manifest.Engine{Engine: "rustingstrata",
		Launch: "{bin}/rustingstrata-linux-x86_64 serve --model {model} --gpu --ctx {ctx} --addr 127.0.0.1:{port}"}
	if got := strings.Join(launchExtraArgs(rs), " "); got != "--cache-ram 0" {
		t.Fatalf("rustingstrata launch extra = %q, want --cache-ram 0", got)
	}
	rs.Launch += " --cache-ram 0"
	if got := launchExtraArgs(rs); len(got) != 0 {
		t.Fatalf("cache flag already present, extra = %q", got)
	}
	kc := &manifest.Engine{Engine: "koboldcpp",
		Launch: "{bin}/koboldcpp --model {model} --port {port} --contextsize {ctx}"}
	if got := strings.Join(launchExtraArgs(kc), " "); got != "--jinja" {
		t.Fatalf("koboldcpp launch extra = %q, want --jinja", got)
	}
	kc.Launch += " --jinja"
	if got := launchExtraArgs(kc); len(got) != 0 {
		t.Fatalf("jinja already present, extra = %q", got)
	}
}

func TestCompareEndToEnd(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip()
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "fakeengine")
	build := exec.Command("go", "build", "-o", bin, "../../internal/orchestrator/testdata/fakeengine")
	if b, err := build.CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, b)
	}
	model := filepath.Join(dir, "tiny-model.gguf")
	os.WriteFile(model, []byte("GGUF\x03\x00\x00\x00"), 0o644)

	mf := manifest.Manifest{Version: 1, SuiteVersion: "1.0", Engines: []manifest.Engine{
		{ID: "good", Engine: "fakeng", Backend: "cpu", Install: manifest.Install{Kind: manifest.KindSystem},
			Launch: "{exe} --port {port} --model {model} --ctx {ctx}", Ready: manifest.Ready{TimeoutS: 30}, Formats: []string{"gguf"}},
		{ID: "oomer", Engine: "fakeng2", Backend: "cuda", Install: manifest.Install{Kind: manifest.KindSystem},
			Launch: "{exe} --port {port} --model {model} --ctx {ctx} --mode oom", Ready: manifest.Ready{TimeoutS: 30}, Formats: []string{"gguf"}},
		{ID: "vllm", Engine: "vllm", Install: manifest.Install{Kind: manifest.KindSystem}, Launch: "x", Formats: []string{"safetensors"}},
	}}
	data, _ := json.Marshal(mf)
	pub, priv, _ := ed25519.GenerateKey(nil)
	mp := filepath.Join(dir, "manifest.json")
	os.WriteFile(mp, data, 0o644)
	os.WriteFile(mp+".sig", []byte(manifest.Sign(data, priv)), 0o644)

	oldA, oldH, oldT, oldP := manifestAdapter, hardwareProbe, newTelemetry, extraPhases
	defer func() { manifestAdapter, hardwareProbe, newTelemetry, extraPhases = oldA, oldH, oldT, oldP }()
	hardwareProbe, newTelemetry, extraPhases = nil, nil, nil
	manifestAdapter = func(string) (adapters.Factory, bool) {
		return func(_, _ string, _ *http.Client) adapters.Adapter {
			return &quickAdapter{pp: 3000, tg: 80}
		}, true
	}
	_ = runner.P0

	out := filepath.Join(dir, "out")
	var buf bytes.Buffer
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	err := runCompare(ctx, strings.NewReader(""), &buf, compareOpts{
		model: model, profile: "quick", manifestSrc: mp, outDir: out, yes: true,
		engineBin: map[string]string{"good": bin, "oomer": bin}, key: pub, readyInterval: 20 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("%v\n%s", err, buf.String())
	}
	t.Log(buf.String())

	read := func(name string) schema.Run {
		b, err := os.ReadFile(filepath.Join(out, name))
		if err != nil {
			t.Fatal(err)
		}
		var r schema.Run
		if err := json.Unmarshal(b, &r); err != nil {
			t.Fatal(err)
		}
		return r
	}
	g, o := read("good.run.json"), read("oomer.run.json")
	if g.Failure != nil || len(g.Perf) == 0 || g.Mode != schema.ModeCompare || g.SessionID == nil {
		t.Fatalf("good run: failure=%+v perf=%d mode=%s", g.Failure, len(g.Perf), g.Mode)
	}
	if o.Failure == nil || o.Failure.Class != schema.FailOOM || !strings.Contains(o.Failure.LogTail, "out of memory") {
		t.Fatalf("oom run: %+v", o.Failure)
	}
	if o.SessionID == nil || *o.SessionID != *g.SessionID {
		t.Fatal("session ids differ")
	}
	wantSHA := provenance.SHA256Hex(data)
	for name, r := range map[string]schema.Run{"good": g, "oomer": o} {
		mp := (*schema.ManifestProvenance)(nil)
		if r.Provenance != nil {
			mp = r.Provenance.Manifest
		}
		if mp == nil || mp.SHA256 != wantSHA || mp.KeyID != manifest.KeyID(pub) || mp.Engine == nil || mp.Engine.ID != name || mp.Engine.ReadyPath != "" {
			t.Errorf("%s: manifest provenance = %+v", name, mp)
		}
	}
	pj, _ := json.MarshalIndent(g.Provenance, "", "  ")
	t.Logf("provenance:\n%s", pj)
	if gp := g.Provenance.Manifest.Engine; gp.InstallKind != manifest.KindSystem || !strings.HasPrefix(gp.LaunchTemplate, "{exe} --port {port}") {
		t.Errorf("manifest engine entry not verbatim: %+v", gp)
	}
	if argv := g.Provenance.LaunchArgv; len(argv) < 3 || argv[0] != "fakeengine" || !strings.Contains(strings.Join(argv, " "), "--model tiny-model.gguf") {
		t.Errorf("launch argv = %q", argv)
	} else if strings.Contains(strings.Join(argv, " "), dir) {
		t.Errorf("launch argv leaks a path: %q", argv)
	}
	for name, r := range map[string]schema.Run{"good": g, "oomer": o} {
		// hardware is not probed in this test; every other field must validate
		if err := r.Validate(); err != nil {
			msg := strings.TrimPrefix(err.Error(), "invalid run document: ")
			for _, part := range strings.Split(msg, "; ") {
				if !strings.HasPrefix(part, "hardware.") {
					t.Errorf("%s does not validate: %s", name, part)
				}
			}
		}
	}
	s := buf.String()
	for _, w := range []string{"engine", "pp2048", "pp512", "tg@d4096", "failed: oom", "good", "cpu"} {
		if !strings.Contains(s, w) {
			t.Errorf("table missing %q", w)
		}
	}
	if strings.Contains(s, "vllm") {
		t.Error("ineligible engine listed")
	}
	_ = fmt.Sprint
}

// TestCompareSafetensorsPrecision checks that a local safetensors directory is
// inspected for its real precision and that the detected quant reaches the run
// identity (the field the server uses for the weighted lane).
func TestCompareSafetensorsPrecision(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip()
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "fakeengine")
	if b, err := exec.Command("go", "build", "-o", bin, "../../internal/orchestrator/testdata/fakeengine").CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, b)
	}
	model := filepath.Join(dir, "tiny-safetensors")
	if err := os.MkdirAll(model, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(model, "config.json"), []byte(`{"torch_dtype":"bfloat16"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	writeSafetensorsHeader(t, filepath.Join(model, "model.safetensors"), "model.embed_tokens.weight", "BF16")

	mf := manifest.Manifest{Version: 1, SuiteVersion: "1.0", Engines: []manifest.Engine{
		{ID: "vllm", Engine: "fakeng", Backend: "cpu", Install: manifest.Install{Kind: manifest.KindSystem},
			Launch: "{exe} --port {port} --model {model} --ctx {ctx}", Ready: manifest.Ready{TimeoutS: 30}, Formats: []string{"safetensors"}},
	}}
	data, _ := json.Marshal(mf)
	pub, priv, _ := ed25519.GenerateKey(nil)
	mp := filepath.Join(dir, "manifest.json")
	os.WriteFile(mp, data, 0o644)
	os.WriteFile(mp+".sig", []byte(manifest.Sign(data, priv)), 0o644)

	oldA, oldH, oldT, oldP := manifestAdapter, hardwareProbe, newTelemetry, extraPhases
	defer func() { manifestAdapter, hardwareProbe, newTelemetry, extraPhases = oldA, oldH, oldT, oldP }()
	hardwareProbe, newTelemetry, extraPhases = nil, nil, nil
	manifestAdapter = func(string) (adapters.Factory, bool) {
		return func(_, _ string, _ *http.Client) adapters.Adapter {
			return &quickAdapter{pp: 3000, tg: 80}
		}, true
	}

	out := filepath.Join(dir, "out")
	var buf bytes.Buffer
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	err := runCompare(ctx, strings.NewReader(""), &buf, compareOpts{
		model: model, profile: "quick", manifestSrc: mp, outDir: out, yes: true,
		engineBin: map[string]string{"vllm": bin}, key: pub, readyInterval: 20 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("%v\n%s", err, buf.String())
	}
	b, err := os.ReadFile(filepath.Join(out, "vllm.run.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r schema.Run
	if err := json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	if r.Model.UserConfirmed == nil {
		t.Fatal("run has no model identity")
	}
	if got := r.Model.UserConfirmed.Quant; got != "BF16" {
		t.Fatalf("quant = %q, want BF16", got)
	}
	if got := r.Model.UserConfirmed.Format; got != "safetensors" {
		t.Fatalf("format = %q, want safetensors", got)
	}
	if !strings.Contains(buf.String(), "Model precision: BF16") {
		t.Errorf("compare did not report the detected precision:\n%s", buf.String())
	}
}

func writeSafetensorsHeader(t *testing.T, path, tensor, dtype string) {
	t.Helper()
	h := map[string]any{
		"__metadata__": map[string]string{"format": "pt"},
		tensor:         map[string]any{"dtype": dtype, "shape": []int{1}, "data_offsets": []int{0, 2}},
	}
	b, err := json.Marshal(h)
	if err != nil {
		t.Fatal(err)
	}
	var n [8]byte
	binary.LittleEndian.PutUint64(n[:], uint64(len(b)))
	if err := os.WriteFile(path, append(n[:], b...), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestCompareWithPrebuiltReference checks the --compare wiring of `refpack build`: the file pack is handed
// to the scorer for the duration of the compare, the probed evidence carries the file hash, globals are restored.
func TestCompareWithPrebuiltReference(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip()
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "fakeengine")
	if b, err := exec.Command("go", "build", "-o", bin, "../../internal/orchestrator/testdata/fakeengine").CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, b)
	}
	model := filepath.Join(dir, "m.gguf")
	os.WriteFile(model, []byte("GGUF\x03\x00\x00\x00"), 0o644)
	mf := manifest.Manifest{Version: 1, SuiteVersion: "1.0", Engines: []manifest.Engine{
		{ID: "good", Engine: "fakeng", Backend: "cpu", Install: manifest.Install{Kind: manifest.KindSystem},
			Launch: "{exe} --port {port} --model {model} --ctx {ctx}", Ready: manifest.Ready{TimeoutS: 30}, Formats: []string{"gguf"}},
		{ID: "other", Engine: "fakeng2", Backend: "cpu", Install: manifest.Install{Kind: manifest.KindSystem},
			Launch: "{exe} --port {port} --model {model} --ctx {ctx}", Ready: manifest.Ready{TimeoutS: 30}, Formats: []string{"gguf"}},
	}}
	data, _ := json.Marshal(mf)
	pub, priv, _ := ed25519.GenerateKey(nil)
	mp := filepath.Join(dir, "manifest.json")
	os.WriteFile(mp, data, 0o644)
	os.WriteFile(mp+".sig", []byte(manifest.Sign(data, priv)), 0o644)

	oldA, oldH, oldT, oldP := manifestAdapter, hardwareProbe, newTelemetry, extraPhases
	defer func() { manifestAdapter, hardwareProbe, newTelemetry, extraPhases = oldA, oldH, oldT, oldP }()
	hardwareProbe, newTelemetry, extraPhases = nil, nil, nil
	var seenPack string
	manifestAdapter = func(string) (adapters.Factory, bool) {
		return func(_, _ string, _ *http.Client) adapters.Adapter {
			seenPack = phases.ReferenceFilePack
			return &quickAdapter{pp: 3000, tg: 80}
		}, true
	}

	var buf bytes.Buffer
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	err := runCompare(ctx, strings.NewReader("1\ny\n"), &buf, compareOpts{
		model: model, profile: "quick", manifestSrc: mp, outDir: filepath.Join(dir, "out"), pick: true,
		engineBin: map[string]string{"good": bin, "other": bin}, key: pub, readyInterval: 20 * time.Millisecond,
		refPack: "/packs/x.json.zst", refKind: "file", refPackID: "local:abc", refFileSHA: "abc",
	})
	if err != nil {
		t.Fatalf("%v\n%s", err, buf.String())
	}
	if seenPack != "/packs/x.json.zst" {
		t.Errorf("pack not passed to the scorer: %q", seenPack)
	}
	// hashedAdapter now wraps the manifest adapter, so the file pack's sha reaches model evidence.
	if b, err := os.ReadFile(filepath.Join(dir, "out", "good.run.json")); err == nil {
		var r schema.Run
		if json.Unmarshal(b, &r) == nil && r.Model.Evidence.FileSHA256 != "abc" {
			t.Errorf("model evidence file sha = %q, want abc", r.Model.Evidence.FileSHA256)
		}
	} else {
		t.Error(err)
	}
	if phases.ReferenceFilePack != "" {
		t.Error("phases.ReferenceFilePack not restored")
	}
	if _, err := os.Stat(filepath.Join(dir, "out", "good.run.json")); err != nil {
		t.Error("picked engine did not run")
	}
	if _, err := os.Stat(filepath.Join(dir, "out", "other.run.json")); err == nil {
		t.Error("unpicked engine ran")
	}
}

func TestApplyReleaseRecordsResolvedVersion(t *testing.T) {
	e := &manifest.Engine{ID: "x", Engine: "x", Install: manifest.Install{
		Kind: manifest.KindGitHubRelease, Repo: "acme/x", Pin: "b1",
		Assets: []manifest.Asset{{Name: "x.zip", SHA256: strings.Repeat("a", 64)}},
	}, Launch: "{bin}/x"}
	m := &manifest.Manifest{Version: 1, SuiteVersion: "1.4", Engines: []manifest.Engine{*e}}
	m.SHA256, m.KeyID = strings.Repeat("d", 64), strings.Repeat("e", 16)

	r := &schema.Run{Engine: schema.EngineInfo{Name: "x", Version: "probe-version"},
		Hardware: schema.Hardware{DetectionWarnings: []string{}}}
	applyRelease(r, m, e, &orchestrator.ReleaseResolution{
		Channel: manifest.ChannelLatest, Tag: "b2", Version: "b2", Commit: strings.Repeat("c", 40),
		ReleaseDate: "2026-02-02", ChecksumSource: "release-checksums",
	})
	if r.Engine.Version != "b2" || r.Engine.SourceTag != "b2" || r.Engine.Commit != strings.Repeat("c", 40) || r.Engine.SourceRef != strings.Repeat("c", 40) {
		t.Fatalf("engine version fields = %+v", r.Engine)
	}
	if r.Engine.ReleaseDate != "2026-02-02" {
		t.Fatalf("release date = %q, want 2026-02-02", r.Engine.ReleaseDate)
	}
	mp := r.Provenance.Manifest.Engine
	if mp.Channel != manifest.ChannelLatest || mp.ResolvedTag != "b2" || mp.ResolvedVersion != "b2" || mp.ChecksumSource != "release-checksums" || mp.Fallback {
		t.Fatalf("provenance = %+v", mp)
	}

	// A pure pinned install keeps the engine's own probed version, as before.
	r2 := &schema.Run{Engine: schema.EngineInfo{Name: "x", Version: "probe-version"}}
	applyRelease(r2, m, e, &orchestrator.ReleaseResolution{Channel: manifest.ChannelPinned, Tag: "b1", Version: "b1"})
	if r2.Engine.Version != "probe-version" || r2.Engine.SourceTag != "b1" {
		t.Fatalf("pinned run = %+v", r2.Engine)
	}
	if r2.Engine.ReleaseDate != "" {
		t.Fatalf("pinned run should omit release_date, got %q", r2.Engine.ReleaseDate)
	}

	// A fallback records the pinned version actually installed and a detection warning.
	r3 := &schema.Run{Engine: schema.EngineInfo{Name: "x"}, Hardware: schema.Hardware{DetectionWarnings: []string{}}}
	applyRelease(r3, m, e, &orchestrator.ReleaseResolution{
		Channel: manifest.ChannelLatest, Tag: "b1", Version: "b1", Fallback: true, ReleaseDate: "2026-01-01",
		FallbackReason: "latest release for acme/x could not be used: no matching asset; using pinned b1",
	})
	if r3.Engine.Version != "b1" || !r3.Provenance.Manifest.Engine.Fallback {
		t.Fatalf("fallback run = %+v", r3)
	}
	if r3.Engine.ReleaseDate != "2026-01-01" {
		t.Fatalf("fallback release date = %q, want 2026-01-01", r3.Engine.ReleaseDate)
	}
	if len(r3.Hardware.DetectionWarnings) != 1 || !strings.Contains(r3.Hardware.DetectionWarnings[0], "no matching asset") {
		t.Fatalf("warnings = %v", r3.Hardware.DetectionWarnings)
	}
}

// cmdMarkerPhase fills P6/P7 with tiny results so the compare test can prove the accuracy data
// survived a crash in the last sweeps.
type cmdMarkerPhase struct{ id string }

func (m cmdMarkerPhase) ID() string { return m.id }
func (m cmdMarkerPhase) Run(_ context.Context, e *runner.Env) error {
	switch m.id {
	case runner.P6:
		e.Run.Fidelity = &schema.Fidelity{Oracle: []schema.OracleOutput{{PromptID: "marker", Mode: "raw", Text: "x", SHA256: "x"}}}
	case runner.P7:
		e.Run.Tasks = &schema.Tasks{Items: []schema.TaskItem{{Family: "marker", Output: "x"}},
			Summary: map[string]schema.TaskSummary{"marker": {N: 1, Correct: 1}}}
	}
	return nil
}

// A crash in engine A's concurrency sweep must not stop engine B: A keeps a partial run (with the
// accuracy phases) and B still produces its own complete run.
func TestCompareKeepsGoingAfterSweepCrash(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip()
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "fakeengine")
	if b, err := exec.Command("go", "build", "-o", bin, "../../internal/orchestrator/testdata/fakeengine").CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, b)
	}
	model := filepath.Join(dir, "tiny-model.gguf")
	os.WriteFile(model, []byte("GGUF\x03\x00\x00\x00"), 0o644)
	mf := manifest.Manifest{Version: 1, SuiteVersion: "1.0", Engines: []manifest.Engine{
		{ID: "engine-a", Engine: "fakeng", Backend: "cpu", Install: manifest.Install{Kind: manifest.KindSystem},
			Launch: "{exe} --port {port} --model {model} --ctx {ctx}", Ready: manifest.Ready{TimeoutS: 30}, Formats: []string{"gguf"}},
		{ID: "engine-b", Engine: "fakeng2", Backend: "cpu", Install: manifest.Install{Kind: manifest.KindSystem},
			Launch: "{exe} --port {port} --model {model} --ctx {ctx}", Ready: manifest.Ready{TimeoutS: 30}, Formats: []string{"gguf"}},
	}}
	data, _ := json.Marshal(mf)
	pub, priv, _ := ed25519.GenerateKey(nil)
	mp := filepath.Join(dir, "manifest.json")
	os.WriteFile(mp, data, 0o644)
	os.WriteFile(mp+".sig", []byte(manifest.Sign(data, priv)), 0o644)

	oldA, oldH, oldT, oldP := manifestAdapter, hardwareProbe, newTelemetry, extraPhases
	defer func() { manifestAdapter, hardwareProbe, newTelemetry, extraPhases = oldA, oldH, oldT, oldP }()
	hardwareProbe, newTelemetry = func(context.Context) schema.Hardware { return schema.Hardware{CPU: schema.CPU{Model: "test cpu"}} }, nil
	extraPhases = func() map[string]runner.Phase {
		return map[string]runner.Phase{runner.P6: cmdMarkerPhase{runner.P6}, runner.P7: cmdMarkerPhase{runner.P7}}
	}
	calls := 0
	manifestAdapter = func(string) (adapters.Factory, bool) {
		return func(_, _ string, _ *http.Client) adapters.Adapter {
			calls++
			q := &quickAdapter{pp: 3000, tg: 80, slots: 8}
			if calls == 1 {
				q.failConcOver = 2 // engine A dies at c=4
			}
			return q
		}, true
	}

	out := filepath.Join(dir, "out")
	var buf bytes.Buffer
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	err := runCompare(ctx, strings.NewReader(""), &buf, compareOpts{
		model: model, profile: "standard", manifestSrc: mp, outDir: out, yes: true,
		engineBin: map[string]string{"engine-a": bin, "engine-b": bin}, key: pub, readyInterval: 20 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("%v\n%s", err, buf.String())
	}
	read := func(name string) schema.Run {
		b, err := os.ReadFile(filepath.Join(out, name))
		if err != nil {
			t.Fatal(err)
		}
		var r schema.Run
		if err := json.Unmarshal(b, &r); err != nil {
			t.Fatal(err)
		}
		return r
	}
	a, b := read("engine-a.run.json"), read("engine-b.run.json")
	if a.Failure == nil || (a.Failure.Class != schema.FailOOM && a.Failure.Class != schema.FailCrash) {
		t.Fatalf("engine A failure = %+v", a.Failure)
	}
	if a.Complete || len(a.Scenarios) == 0 || a.Fidelity == nil || a.Tasks == nil {
		t.Fatalf("engine A lost data: complete=%v scenarios=%d fidelity=%v tasks=%v", a.Complete, len(a.Scenarios), a.Fidelity, a.Tasks)
	}
	if len(a.Perf) == 0 {
		t.Fatal("engine A lost its perf data")
	}
	var a4 *schema.ConcurrencyResult
	for i := range a.Concurrency {
		if a.Concurrency[i].C == 4 {
			a4 = &a.Concurrency[i]
		}
	}
	if a4 == nil || a4.Skipped == nil || *a4.Skipped != schema.SkipError {
		t.Fatalf("engine A c=4 = %+v", a4)
	}
	if b.Failure != nil || !b.Complete || len(b.Perf) == 0 {
		t.Fatalf("engine B did not run: failure=%+v complete=%v perf=%d warnings=%q", b.Failure, b.Complete, len(b.Perf), b.Hardware.DetectionWarnings)
	}
	var b8 *schema.ConcurrencyResult
	for i := range b.Concurrency {
		if b.Concurrency[i].C == 8 {
			b8 = &b.Concurrency[i]
		}
	}
	if b8 == nil || b8.Skipped != nil {
		t.Fatalf("engine B c=8 = %+v", b8)
	}
}

func TestHashedAdapterAddsFileSHA(t *testing.T) {
	a := &hashedAdapter{Adapter: &quickAdapter{pp: 1, tg: 1}, sha: "deadbeef"}
	_, m, _ := a.Probe(context.Background())
	if m.Evidence.FileSHA256 != "deadbeef" {
		t.Fatalf("%+v", m.Evidence)
	}
}

func TestTableFootnoteOnlyWhenUsed(t *testing.T) {
	const note = "pp2048 was not measured"
	var w strings.Builder
	printTable(&w, []compareRow{{label: "a", pp2048: "900.0", pp512: "800.0"}})
	if strings.Contains(w.String(), note) {
		t.Errorf("footnote without a starred value:\n%s", w.String())
	}
	w.Reset()
	printTable(&w, []compareRow{{label: "a", pp2048: "900.0"}, {label: "b", pp2048: "800.0*"}})
	if !strings.Contains(w.String(), note) {
		t.Errorf("footnote missing:\n%s", w.String())
	}
}
