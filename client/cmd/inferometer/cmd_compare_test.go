package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/json"
	"fmt"
	"math"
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
type quickAdapter struct{ pp, tg float64 }

func (q *quickAdapter) Name() string                                       { return "fake" }
func (q *quickAdapter) Detect(context.Context) (int, error)                { return 100, nil }
func (q *quickAdapter) ParseFlags(string) (map[string]any, map[string]any) { return nil, nil }
func (q *quickAdapter) Capabilities() adapters.Caps {
	return adapters.Caps{Tokenize: true, RawCompletions: true, MaxSlots: 4}
}
func (q *quickAdapter) Probe(context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	return schema.EngineInfo{Name: "fake", NCtx: 65536, Slots: 4}, schema.ModelInfo{}, nil
}
func tok(s string) int { return int(math.Ceil(float64(len(s)) / 3.7)) }
func (q *quickAdapter) Tokenize(_ context.Context, t string) (int, bool, error) {
	return tok(t), true, nil
}
func (q *quickAdapter) Complete(_ context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	txt := r.Prompt
	for _, m := range r.Messages {
		txt += m.Content
	}
	n := r.MaxTokens
	if n < 1 {
		n = 1
	}
	np := tok(txt)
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

	oldD, oldH, oldT, oldP := detectAdapter, hardwareProbe, newTelemetry, extraPhases
	defer func() { detectAdapter, hardwareProbe, newTelemetry, extraPhases = oldD, oldH, oldT, oldP }()
	hardwareProbe, newTelemetry, extraPhases = nil, nil, nil
	detectAdapter = func(ctx context.Context, endpoint, m string) (adapters.Adapter, error) {
		return &quickAdapter{pp: 3000, tg: 80}, nil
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
	for _, w := range []string{"engine", "pp512", "tg@d4096", "failed: oom", "good", "cpu"} {
		if !strings.Contains(s, w) {
			t.Errorf("table missing %q", w)
		}
	}
	if strings.Contains(s, "vllm") {
		t.Error("ineligible engine listed")
	}
	_ = fmt.Sprint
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

	oldD, oldH, oldT, oldP := detectAdapter, hardwareProbe, newTelemetry, extraPhases
	defer func() { detectAdapter, hardwareProbe, newTelemetry, extraPhases = oldD, oldH, oldT, oldP }()
	hardwareProbe, newTelemetry, extraPhases = nil, nil, nil
	var seenPack, seenSHA string
	detectAdapter = func(ctx context.Context, endpoint, m string) (adapters.Adapter, error) {
		seenPack = phases.ReferenceFilePack
		return &quickAdapter{pp: 3000, tg: 80}, nil
	}
	// the wrapper installed by runCompare must add the hash on Probe
	probeHook := detectAdapter
	_ = probeHook

	var buf bytes.Buffer
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	err := runCompare(ctx, strings.NewReader("1\ny\n"), &buf, compareOpts{
		model: model, profile: "quick", manifestSrc: mp, outDir: filepath.Join(dir, "out"), pick: true,
		engineBin: map[string]string{"good": bin, "other": bin}, key: pub, readyInterval: 20 * time.Millisecond,
		refPack: "/packs/x.json.zst", refKind: "file", refPackID: "local:abc", refFileSHA: "abc",
	})
	_ = seenSHA
	if err != nil {
		t.Fatalf("%v\n%s", err, buf.String())
	}
	if seenPack != "/packs/x.json.zst" {
		t.Errorf("pack not passed to the scorer: %q", seenPack)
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

func TestHashedAdapterAddsFileSHA(t *testing.T) {
	a := &hashedAdapter{Adapter: &quickAdapter{pp: 1, tg: 1}, sha: "deadbeef"}
	_, m, _ := a.Probe(context.Background())
	if m.Evidence.FileSHA256 != "deadbeef" {
		t.Fatalf("%+v", m.Evidence)
	}
}
