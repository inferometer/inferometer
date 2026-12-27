package schema

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestGenerateGolden(t *testing.T) {
	if !*update {
		t.Skip("run with -update to regenerate")
	}
	if err := writeGolden(); err != nil {
		t.Fatal(err)
	}
}

func loadGolden(t *testing.T) *Run {
	t.Helper()
	f, err := os.Open("testdata/run_v1.json")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	r, err := DecodeAndValidate(f)
	if err != nil {
		t.Fatalf("golden must validate: %v", err)
	}
	return r
}

func TestGoldenRoundTrip(t *testing.T) {
	a := loadGolden(t)
	b1, err := json.Marshal(a)
	if err != nil {
		t.Fatal(err)
	}
	b, err := DecodeAndValidate(bytes.NewReader(b1))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, b) {
		t.Fatal("decode->encode->decode not equal")
	}
	want, _ := json.MarshalIndent(goldenRun(), "", "  ")
	got, _ := os.ReadFile("testdata/run_v1.json")
	if !bytes.Equal(bytes.TrimSpace(got), want) {
		t.Fatal("testdata/run_v1.json is stale vs goldenRun(); run go test -run GenerateGolden -update")
	}
}

// The current public suite version must be accepted by the validator (MAJOR.MINOR is the only rule);
// the server's supported-version ceiling is derived from this constant.
func TestCurrentSuiteVersionAccepted(t *testing.T) {
	r := loadGolden(t)
	r.SuiteVersion = SuiteVersion
	if err := r.Validate(); err != nil {
		t.Fatalf("current suite version %s rejected: %v", SuiteVersion, err)
	}
}

func TestInvalid(t *testing.T) {
	big := strings.Repeat("x", MaxOutputBytes+1)
	cases := []struct {
		name  string
		mut   func(r *Run)
		field string
	}{
		{"bad schema version", func(r *Run) { r.SchemaVersion = 7 }, "schema_version"},
		{"bad suite version", func(r *Run) { r.SuiteVersion = "1" }, "suite_version"},
		{"bad mode", func(r *Run) { r.Mode = "manual" }, "mode"},
		{"bad profile", func(r *Run) { r.Profile = "huge" }, "profile"},
		{"compare without session", func(r *Run) { r.Mode = ModeCompare }, "session_id"},
		{"no client version", func(r *Run) { r.Client.Version = "" }, "client.version"},
		{"no cpu model", func(r *Run) { r.Hardware.CPU.Model = "" }, "hardware.cpu.model"},
		{"no engine name", func(r *Run) { r.Engine.Name = "" }, "engine.name"},
		{"no gpu non-cpu", func(r *Run) { r.Hardware.GPUs = nil }, "hardware.gpus"},
		{"negative tg", func(r *Run) { r.Perf[2].TG.Median = -1 }, "perf[2].tg.median"},
		{"NaN pp", func(r *Run) { r.Perf[3].PP.Median = math.NaN() }, "perf[3].pp.median"},
		{"Inf rep", func(r *Run) { r.Perf[0].Reps[1].TGClient = math.Inf(1) }, "perf[0].reps[1].tg_client"},
		{"tok/s too big", func(r *Run) { r.Perf[0].PP.Median = 2e7 }, "perf[0].pp.median"},
		{"depth too big", func(r *Run) { r.Perf[4].Depth = 3_000_000 }, "perf[4].depth"},
		{"bad perf skip", func(r *Run) { r.Perf[7].Skipped = sp("lazy") }, "perf[7].skipped"},
		{"bad skip reason", func(r *Run) { r.Skips[0].Reason = "nope" }, "skips[0].reason"},
		{"bad failure class", func(r *Run) { r.Failure = &Failure{Class: "meh"} }, "failure.class"},
		{"client harness error", func(r *Run) { r.Failure = &Failure{Class: FailHarness} }, "failure.class"},
		{"reference without positions", func(r *Run) { r.Fidelity.Reference.PositionsScored = 0 }, "fidelity.reference.positions_scored"},
		{"reference without coverage", func(r *Run) { r.Fidelity.Reference.Coverage = 0 }, "fidelity.reference.coverage"},
		{"kld zero with no positions", func(r *Run) {
			r.Fidelity.Reference.KLDMean, r.Fidelity.Reference.PositionsScored = 0, 0
		}, "fidelity.reference.kld_mean"},
		{"kld ci one value", func(r *Run) { r.Fidelity.Reference.KLDCI = []float64{0.01} }, "fidelity.reference.kld_ci"},
		{"kld ci three values", func(r *Run) { r.Fidelity.Reference.KLDCI = []float64{0, 0.01, 0.05} }, "fidelity.reference.kld_ci"},
		{"kld ci does not bracket mean", func(r *Run) { r.Fidelity.Reference.KLDCI = []float64{0.05, 0.2} }, "fidelity.reference.kld_ci"},
		{"kld ci negative", func(r *Run) { r.Fidelity.Reference.KLDCI = []float64{-0.1, 0.05} }, "fidelity.reference.kld_ci"},
		{"oracle too long", func(r *Run) { r.Fidelity.Oracle[0].Text = big }, "fidelity.oracle[0].text"},
		{"task too long", func(r *Run) { r.Tasks.Items[1].Output = big }, "tasks.items[1].output"},
		{"file path unix", func(r *Run) { r.Model.Evidence.FileName = "/home/bob/m.gguf" }, "model.evidence.file_name"},
		{"file path windows", func(r *Run) { r.Model.Evidence.FileName = `C:\m\m.gguf` }, "model.evidence.file_name"},
		{"gpu layers frac above 1", func(r *Run) { r.Engine.GPULayersFrac = fp(1.5) }, "engine.gpu_layers_frac"},
		{"gpu layers frac below 0", func(r *Run) { r.Engine.GPULayersFrac = fp(-0.1) }, "engine.gpu_layers_frac"},
		{"bad release date", func(r *Run) { r.Engine.ReleaseDate = "02/02/2026" }, "engine.release_date"},
		{"negative block count", func(r *Run) { r.Model.Evidence.GGUF.BlockCount = -1 }, "model.evidence.gguf.block_count"},
		{"empty perf no failure", func(r *Run) { r.Perf = nil }, "perf"},
		{"pctl ci order", func(r *Run) { r.Perf[2].ITLp50 = &Pctl{Value: 5, N: 30, CILo: fp(9), CIHi: fp(4)} }, "perf[2].itl_p50"},
		{"pctl ci half", func(r *Run) { r.Perf[2].ITLp99 = &Pctl{Value: 5, N: 30, CILo: fp(1)} }, "perf[2].itl_p99"},
		{"bad repeatability", func(r *Run) { r.Perf[2].Repeatability = "meh" }, "perf[2].repeatability"},
		{"honored range", func(r *Run) { r.Perf[2].IgnoreEOSHonored = fp(1.5) }, "perf[2].ignore_eos_honored"},
		{"contaminated needs check", func(r *Run) { r.Perf[2].Contaminated = true }, "perf[2].contaminated"},
		{"bad contam check", func(r *Run) { r.Concurrency[0].ContaminationCheck = "?" }, "concurrency[0].contamination_check"},
		{"negative peak", func(r *Run) { r.Concurrency[0].PeakInFlight = ip(-1) }, "concurrency[0].peak_in_flight"},
		{"negative other procs", func(r *Run) { r.Hardware.GPUs[0].OtherComputeProcesses = ip(-1) }, "hardware.gpus[0].other_compute_processes"},
		{"accuracy with n=0", func(r *Run) { r.Tasks.Summary["x"] = TaskSummary{Accuracy: fp(0.5)} }, "tasks.summary.x.accuracy"},
		{"task n over the cap", func(r *Run) { r.Tasks.Summary["x"] = TaskSummary{N: 1<<32 + 1, Correct: 100} }, "tasks.summary.x"},
		{"task errors over the cap", func(r *Run) { r.Tasks.Summary["x"] = TaskSummary{Errors: 1 << 32} }, "tasks.summary.x"},
		{"air > n", func(r *Run) { r.Tasks.Summary["x"] = TaskSummary{N: 2, Correct: 1, AnswerInReasoning: 3} }, "tasks.summary.x.answer_in_reasoning"},
		{"template check pass > n", func(r *Run) {
			r.Tasks.TemplateChecks = []TemplateCheck{{Structure: "system", N: 2, StructuredPass: 3}}
		}, "tasks.template_checks[0]"},
		{"forbidden token too long", func(r *Run) { r.Tasks.ForbiddenTokens = []string{strings.Repeat("x", 129)} }, "tasks.forbidden_tokens"},
		{"too many forbidden tokens", func(r *Run) { r.Tasks.ForbiddenTokens = make([]string, 65) }, "tasks.forbidden_tokens"},
		{"bad concurrency skip", func(r *Run) { r.Concurrency[3].Skipped = sp("x") }, "concurrency[3].skipped"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := loadGolden(t)
			tc.mut(r)
			err := r.Validate()
			var ve ValidationErrors
			if !errors.As(err, &ve) {
				t.Fatalf("want ValidationErrors, got %v", err)
			}
			if !ve.Has(tc.field) {
				t.Fatalf("want error at %q, got %v", tc.field, ve)
			}
		})
	}
}

func TestValidVariants(t *testing.T) {
	r := loadGolden(t)
	r.Perf = nil
	r.Failure = &Failure{Class: FailOOM, LogTail: "out of memory"}
	if err := r.Validate(); err != nil {
		t.Fatalf("failure with empty perf: %v", err)
	}
	r = loadGolden(t)
	r.Hardware.GPUs = nil
	r.Engine.Backend = "cpu"
	if err := r.Validate(); err != nil {
		t.Fatalf("cpu backend: %v", err)
	}
	r = loadGolden(t)
	r.Mode, r.SessionID = ModeCompare, sp("s-1")
	if err := r.Validate(); err != nil {
		t.Fatalf("compare: %v", err)
	}
	r = loadGolden(t)
	r.Fidelity.Reference.KLDCI = []float64{0.02, 0.04} // brackets kld_mean 0.031
	if err := r.Validate(); err != nil {
		t.Fatalf("valid kld interval: %v", err)
	}
}

func TestDecodeRejects(t *testing.T) {
	g, _ := os.ReadFile("testdata/run_v1.json")
	unknown := bytes.Replace(g, []byte(`"schema_version": 1,`), []byte(`"schema_version": 1, "bogus": 1,`), 1)
	if _, err := DecodeAndValidate(bytes.NewReader(unknown)); err == nil {
		t.Error("unknown field accepted")
	}
	if _, err := DecodeAndValidate(bytes.NewReader(append(append([]byte{}, g...), []byte(" {}")...))); err == nil {
		t.Error("trailing data accepted")
	}
	huge := append(append([]byte{}, g...), bytes.Repeat([]byte(" "), MaxDocBytes)...)
	if _, err := DecodeAndValidate(bytes.NewReader(huge)); err == nil {
		t.Error("oversize accepted")
	}
}

// The document cap is MaxDocBytes decompressed: exactly at the cap is accepted, one byte over is not.
func TestDocSizeLimit(t *testing.T) {
	r := loadGolden(t)
	base, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	if len(base) >= MaxDocBytes {
		t.Fatalf("golden document already %d bytes", len(base))
	}
	atCap := append(append([]byte{}, base...), bytes.Repeat([]byte(" "), MaxDocBytes-len(base))...)
	if len(atCap) != MaxDocBytes {
		t.Fatalf("padded document is %d bytes, want %d", len(atCap), MaxDocBytes)
	}
	if _, err := DecodeAndValidate(bytes.NewReader(atCap)); err != nil {
		t.Fatalf("document at the cap rejected: %v", err)
	}
	over := append(atCap, ' ')
	if _, err := DecodeAndValidate(bytes.NewReader(over)); err == nil {
		t.Fatal("document one byte over the cap accepted")
	} else if !strings.Contains(err.Error(), fmt.Sprintf("%d bytes", MaxDocBytes)) {
		t.Fatalf("oversize error does not name the cap: %v", err)
	}
}

// CheckSizes is the creation-time check: it names the exact field and byte count.
func TestCheckSizesNamesFieldAndBytes(t *testing.T) {
	r := loadGolden(t)
	r.Fidelity.Oracle[0].Text = strings.Repeat("x", 3000)
	err := r.CheckSizes()
	if err == nil {
		t.Fatal("3000-byte oracle text passed CheckSizes")
	}
	var ve ValidationErrors
	if !errors.As(err, &ve) || !ve.Has("fidelity.oracle[0].text") {
		t.Fatalf("want fidelity.oracle[0].text, got %v", err)
	}
	if !strings.Contains(err.Error(), "3000 bytes") || !strings.Contains(err.Error(), fmt.Sprintf("%d-byte limit", MaxOutputBytes)) {
		t.Fatalf("error lacks exact byte counts: %v", err)
	}
	if err := CheckDocSize(MaxDocBytes); err != nil {
		t.Fatalf("at the cap: %v", err)
	}
	if err := CheckDocSize(MaxDocBytes + 1); err == nil || !strings.Contains(err.Error(), fmt.Sprintf("%d bytes", MaxDocBytes+1)) {
		t.Fatalf("over the cap: %v", err)
	}
}

func TestSourceURL(t *testing.T) {
	cases := map[string]bool{
		"https://github.com/someone/llama.cpp": true,
		"https://codeberg.org/x/y":             true,
		"http://github.com/x/y":                false,
		"https://user:pw@github.com/x/y":       false,
		"https://localhost/x":                  false,
		"https://192.168.1.5/repo":             false,
		"git@github.com:x/y.git":               false,
	}
	for u, ok := range cases {
		if got := checkSourceURL(u) == ""; got != ok {
			t.Errorf("%s: got ok=%v want %v", u, got, ok)
		}
	}
}

func TestSigningFieldsValidation(t *testing.T) {
	good := goldenRun()
	good.Client.BuildHash = strings.Repeat("ab", 32)
	good.Client.Pubkey = base64.StdEncoding.EncodeToString(make([]byte, 32))
	good.Challenge = &Challenge{ID: strings.Repeat("0f", 16), Seed: 12345}
	if err := good.Validate(); err != nil {
		t.Fatalf("good: %v", err)
	}
	for field, mut := range map[string]func(r *Run){
		"client.build_hash": func(r *Run) { r.Client.BuildHash = "XYZ" },
		"client.pubkey":     func(r *Run) { r.Client.Pubkey = "not-base64!" },
		"challenge.id":      func(r *Run) { r.Challenge.ID = "short" },
		"challenge.seed":    func(r *Run) { r.Challenge.Seed = MaxChallengeSeed + 1 },
	} {
		r := goldenRun()
		r.Challenge = &Challenge{ID: strings.Repeat("0f", 16), Seed: 1}
		mut(r)
		err := r.Validate()
		var ve ValidationErrors
		if !errors.As(err, &ve) || !ve.Has(field) {
			t.Errorf("%s: want error, got %v", field, err)
		}
	}
}

func TestSuite13FieldsRoundTrip(t *testing.T) {
	r := loadGolden(t)
	r.SuiteVersion = "1.3"
	r.Hardware.GPUs[0].OtherComputeProcesses = ip(1)
	r.Perf[2].ITLp50 = &Pctl{Value: 8, Valid: true, N: 380, CILo: fp(7.5), CIHi: fp(8.6)}
	r.Perf[2].ITLChunkP99 = &Pctl{Value: 20, N: 40}
	r.Perf[2].CachedTokens, r.Perf[2].CacheHit = ip(0), bp(false)
	r.Perf[2].IgnoreEOSHonored = fp(1)
	r.Perf[2].CV, r.Perf[2].Repeatability = fp(0.03), RepStable
	r.Perf[0].Contaminated, r.Perf[0].ContaminationCheck = true, ContamContaminated
	r.Concurrency[0].PeakInFlight, r.Concurrency[0].EnginePeakRunning = ip(1), ip(1)
	r.Concurrency[0].ConcurrencyNotReached = true
	r.Concurrency[0].TTFTP99 = &Pctl{Value: 300, N: 3}
	r.Tasks.Summary["x"] = TaskSummary{N: 0, Errors: 8}
	r.Tasks.Summary["y"] = TaskSummary{N: 10, Correct: 7, Errors: 1, AnswerInReasoning: 2}
	r.Tasks.Items[0].Errored, r.Tasks.Items[0].ErrorKind = true, "timeout"
	r.Tasks.Items[0].Forbidden, r.Tasks.Items[0].ForbiddenHit = []string{"cat"}, []string{"<|im_end|>"}
	r.Tasks.ForbiddenTokens = []string{"<|im_end|>"}
	r.Tasks.TemplateChecks = []TemplateCheck{{Structure: "tool_call", N: 4, StructuredPass: 2, PlainPass: 4, Errors: 1}}
	if err := r.Validate(); err != nil {
		t.Fatalf("validate: %v", err)
	}
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	got, err := DecodeAndValidate(bytes.NewReader(b))
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if !reflect.DeepEqual(got.Perf[2].ITLp50, r.Perf[2].ITLp50) || got.Concurrency[0].PeakInFlight == nil ||
		got.Tasks.TemplateChecks[0].StructuredPass != 2 || !got.Tasks.Items[0].Errored {
		t.Fatalf("round trip lost fields: %+v", got.Perf[2])
	}
	var m map[string]any
	_ = json.Unmarshal(b, &m)
	sum := m["tasks"].(map[string]any)["summary"].(map[string]any)
	if v, ok := sum["x"].(map[string]any)["accuracy"]; !ok || v != nil {
		t.Errorf("n=0 summary must carry accuracy: null, got %v", sum["x"])
	}
	if v := sum["y"].(map[string]any)["accuracy"]; v != 0.7 {
		t.Errorf("accuracy = %v, want 0.7", v)
	}
}

func TestStatStdevNullForSingleRep(t *testing.T) {
	for _, tc := range []struct {
		name string
		s    Stat
		want any
	}{
		{"one rep", Stat{Median: 5, Min: 5, Max: 5, N: 1}, nil},
		{"three reps", Stat{Median: 5, Min: 4, Max: 6, Stdev: 0.5, N: 3}, 0.5},
	} {
		b, err := json.Marshal(tc.s)
		if err != nil {
			t.Fatal(err)
		}
		var m map[string]any
		if err := json.Unmarshal(b, &m); err != nil {
			t.Fatal(err)
		}
		if v, ok := m["stdev"]; !ok || v != tc.want {
			t.Errorf("%s: stdev = %v (present %v), want %v in %s", tc.name, v, ok, tc.want, b)
		}
	}
}

func TestProvenanceValidation(t *testing.T) {
	hex64 := strings.Repeat("ab", 32)
	good := func() *Provenance {
		return &Provenance{
			EngineProfile: &ProfileProvenance{ID: "llamacpp", SHA256: hex64},
			Manifest: &ManifestProvenance{SHA256: hex64, KeyID: "0123456789abcdef", SuiteVersion: "1.3",
				Engine: &ManifestEngineProvenance{ID: "llamacpp-cuda", Pin: "b7012", InstallKind: "github_release",
					Assets:         []ManifestAssetProvenance{{Name: "llama.zip", SHA256: hex64}},
					LaunchTemplate: "{bin}/llama-server -m {model}", ReadyPath: "/health"}},
			LaunchArgv: []string{"llama-server", "-m", "q.gguf"},
		}
	}
	for name, mut := range map[string]func(p *Provenance){
		"absent": func(p *Provenance) { *p = Provenance{} },
		"good":   func(p *Provenance) {},
	} {
		r := goldenRun()
		r.Provenance = good()
		mut(r.Provenance)
		if err := r.Validate(); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	if err := goldenRun().Validate(); err != nil {
		t.Errorf("no provenance: %v", err)
	}
	long := strings.Repeat("x", MaxLaunchArgvLen+1)
	for field, mut := range map[string]func(p *Provenance){
		"provenance.engine_profile.sha256":            func(p *Provenance) { p.EngineProfile.SHA256 = hex64[:63] },
		"provenance.engine_profile.id":                func(p *Provenance) { p.EngineProfile.ID = "" },
		"provenance.manifest.sha256":                  func(p *Provenance) { p.Manifest.SHA256 = strings.ToUpper(hex64) },
		"provenance.manifest.key_id":                  func(p *Provenance) { p.Manifest.KeyID = hex64 },
		"provenance.manifest.suite_version":           func(p *Provenance) { p.Manifest.SuiteVersion = "x" },
		"provenance.manifest.engine.id":               func(p *Provenance) { p.Manifest.Engine.ID = "" },
		"provenance.manifest.engine.assets[0].sha256": func(p *Provenance) { p.Manifest.Engine.Assets[0].SHA256 = "zz" },
		"provenance.manifest.engine.assets[0].name":   func(p *Provenance) { p.Manifest.Engine.Assets[0].Name = "" },
		"provenance.launch_argv[1]":                   func(p *Provenance) { p.LaunchArgv[1] = long },
		"provenance.launch_argv":                      func(p *Provenance) { p.LaunchArgv = make([]string, MaxLaunchArgv+1) },
	} {
		r := goldenRun()
		r.Provenance = good()
		mut(r.Provenance)
		err := r.Validate()
		var ve ValidationErrors
		if !errors.As(err, &ve) || !ve.Has(field) {
			t.Errorf("%s: want error, got %v", field, err)
		}
	}
}

func TestProvenanceDecode(t *testing.T) {
	g, _ := os.ReadFile("testdata/run_v1.json")
	withProv := bytes.Replace(g, []byte(`"schema_version": 1,`), []byte(`"schema_version": 1, "provenance": {"engine_profile": {"id": "llamacpp", "sha256": "`+strings.Repeat("0", 64)+`"}},`), 1)
	r, err := DecodeAndValidate(bytes.NewReader(withProv))
	if err != nil || r.Provenance == nil || r.Provenance.EngineProfile.ID != "llamacpp" {
		t.Fatalf("provenance should decode and validate: %v", err)
	}
	bad := bytes.Replace(g, []byte(`"schema_version": 1,`), []byte(`"schema_version": 1, "provenance": {"engine_profile": {"id": "x", "sha256": "nothex"}},`), 1)
	if _, err := DecodeAndValidate(bytes.NewReader(bad)); err == nil {
		t.Fatal("malformed sha256 must be rejected")
	}
	unk := bytes.Replace(g, []byte(`"schema_version": 1,`), []byte(`"schema_version": 1, "provenance": {"hostname": "box"},`), 1)
	if _, err := DecodeAndValidate(bytes.NewReader(unk)); err == nil {
		t.Fatal("unknown provenance fields must be rejected")
	}
}

func TestQuickQuestionFields(t *testing.T) {
	in := TaskSummary{N: 48, Correct: 30, Errors: 2, OffForm: 5}
	b, err := json.Marshal(in)
	if err != nil {
		t.Fatal(err)
	}
	var out TaskSummary
	if err := json.Unmarshal(b, &out); err != nil || !reflect.DeepEqual(in, out) {
		t.Fatalf("%s -> %+v, %v", b, out, err)
	}
	thinking, slow, unknown := SkipThinking, SkipTooSlow, "whatever"
	item := func(it TaskItem) *Tasks { it.Family = "pick"; return &Tasks{Way: WayChat, Items: []TaskItem{it}} }
	for _, c := range []struct {
		name  string
		tasks *Tasks
		ok    bool
	}{
		{"asked", &Tasks{Way: WayOpened, Retries: 2, Items: []TaskItem{{Family: "pick", Truncated: true, OffForm: true}}, Summary: map[string]TaskSummary{"pick": in}}, true},
		{"opened with a block", &Tasks{Way: WayOpened, OpenedWith: "<think>\n\n</think>\n\n"}, true},
		{"a block in a normal chat", &Tasks{Way: WayChat, OpenedWith: "<think></think>"}, false},
		{"a very long block", &Tasks{Way: WayOpened, OpenedWith: strings.Repeat("x", 129)}, false},
		{"skipped", &Tasks{Skipped: &thinking}, true},
		{"2,048 bytes", item(TaskItem{Output: strings.Repeat("x", 2048)}), true},
		{"2,049 bytes", item(TaskItem{Output: strings.Repeat("x", 2049)}), false},
		{"unknown way", &Tasks{Way: WayThinking}, false},
		{"unknown reason", &Tasks{Skipped: &unknown}, false},
		{"too slow", &Tasks{Skipped: &slow, PredictedS: 4000}, true},
		{"a predicted time without a skip", &Tasks{PredictedS: 4000}, false},
		{"skipped with answers", &Tasks{Skipped: &thinking, Items: []TaskItem{{Family: "pick"}}}, false},
		{"right and off form", item(TaskItem{OffForm: true, ClientCorrect: true}), false},
		{"more off form than wrong", &Tasks{Summary: map[string]TaskSummary{"pick": {N: 4, Correct: 3, OffForm: 2}}}, false},
	} {
		r := goldenRun()
		r.Tasks = c.tasks
		if err := r.Validate(); (err == nil) != c.ok {
			t.Errorf("%s: %v", c.name, err)
		}
	}
}

func TestLongTasksValidate(t *testing.T) {
	score, high, slow, ctx := 48.5, 100.5, SkipTooSlow, SkipCtx
	good := func() *LongTasks {
		return &LongTasks{Way: WayChat, ClientScore: &score, Tasks: []LongTask{
			{ID: LongFaults, ClientScore: &score, Rounds: []LongRound{{Reply: strings.Repeat("x", MaxLongReplyBytes), Cut: true, PromptTokens: 900, GenTokens: 500,
				Timing: &ReplyTiming{GenTokens: 500, DecodeMs: 9000, InFlight: 3, Draft: &DraftCounts{Offered: 5, Accepted: 5}}}, {Error: CheckErrTimeout}}},
			{ID: LongBoxes, Rounds: []LongRound{{Error: LongErrContext}, {Error: CheckErrHTTP}}},
		}}
	}
	for _, c := range []struct {
		name  string
		edit  func(*LongTasks)
		field string // where the error is; "" = none
	}{
		{"good", func(*LongTasks) {}, ""},
		{"too slow", func(l *LongTasks) { *l = LongTasks{Skipped: &slow} }, ""},
		{"too slow, and how slow", func(l *LongTasks) { *l = LongTasks{Skipped: &slow, PredictedS: 2700} }, ""},
		{"a predicted time without a skip", func(l *LongTasks) { l.PredictedS = 2700 }, "long_tasks.predicted_s"},
		{"too little context", func(l *LongTasks) { *l = LongTasks{Skipped: &ctx, NeedsCtx: 12000} }, ""},
		{"a needed context without a skip", func(l *LongTasks) { l.NeedsCtx = 12000 }, "long_tasks.needs_ctx"},
		{"nothing", func(l *LongTasks) { l.Tasks = nil }, "long_tasks.tasks"},
		{"skipped with tasks", func(l *LongTasks) { l.Skipped = &slow }, "long_tasks.tasks"},
		{"no way", func(l *LongTasks) { l.Way = "" }, "long_tasks.way"},
		{"score", func(l *LongTasks) { l.ClientScore = &high }, "long_tasks.client_score"},
		{"unknown task", func(l *LongTasks) { l.Tasks[0].ID = "poem" }, "long_tasks.tasks[0].id"},
		{"twice", func(l *LongTasks) { l.Tasks[1].ID = LongFaults }, "long_tasks.tasks[1].id"},
		{"long reply", func(l *LongTasks) { l.Tasks[0].Rounds[0].Reply += "x" }, "long_tasks.tasks[0].rounds[0].reply"},
		{"many rounds", func(l *LongTasks) { l.Tasks[0].Rounds = make([]LongRound, 65) }, "long_tasks.tasks[0].rounds"},
		{"unknown error", func(l *LongTasks) { l.Tasks[1].Rounds[0].Error = "bad luck" }, "long_tasks.tasks[1].rounds[0].error"},
		{"error with a reply", func(l *LongTasks) { l.Tasks[1].Rounds[0].Reply = "x" }, "long_tasks.tasks[1].rounds[0].reply"},
		{"no time", func(l *LongTasks) { l.Tasks[0].Rounds[0].Timing.DecodeMs = 0 }, "long_tasks.tasks[0].rounds[0].timing"},
		{"nobody in flight", func(l *LongTasks) { l.Tasks[0].Rounds[0].Timing.InFlight = 0 }, "long_tasks.tasks[0].rounds[0].timing.in_flight"},
	} {
		r := goldenRun()
		r.LongTasks = good()
		c.edit(r.LongTasks)
		var ve ValidationErrors
		if err := r.Validate(); (err == nil) != (c.field == "") || err != nil && (!errors.As(err, &ve) || !ve.Has(c.field)) {
			t.Errorf("%s: %v, want an error at %q", c.name, err, c.field)
		}
	}
	r := goldenRun()
	r.LongTasks = good()
	r.LongTasks.Tasks[0].Rounds[0].Reply += "x"
	if r.CheckSizes() == nil {
		t.Error("the size check before the upload misses a long reply")
	}
	if s, cut := CapLongReply(strings.Repeat("é", MaxLongReplyBytes) + "end"); !cut || len(s) > MaxLongReplyBytes || !utf8.ValidString(s) || !strings.HasSuffix(s, "end") {
		t.Errorf("clipped to %d bytes", len(s))
	}
}

func TestModelFileValidate(t *testing.T) {
	hash := strings.Repeat("0a", 32)
	for _, c := range []struct {
		fingerprint, maker, source string
		ok                         bool
	}{
		{"", "", "", true},
		{"gguf1:" + hash, "unsloth", MakerFile, true},
		{"gguf2:" + hash, "unsloth", MakerEngine, true},
		{"", "unsloth", "", true}, // an older client
		{hash, "", "", false},
		{"gguf1:" + hash[1:], "", "", false},
		{"/home/x:" + hash, "", "", false},
		{"", "unsloth", "folder", false},
		{"", "", MakerUser, false},
	} {
		r := goldenRun()
		r.Model.Evidence.FileFingerprint = c.fingerprint
		r.Model.UserConfirmed = &ModelIdentity{BaseModel: "m", Quant: "Q4_K_M", Format: "gguf", Quantizer: c.maker, QuantizerSource: c.source}
		if err := r.Validate(); (err == nil) != c.ok {
			t.Errorf("%+v: %v", c, err)
		}
	}
}

// A NUL in a text field stopped a job of the server for good.
func TestNoControlCharacters(t *testing.T) {
	long, reply := strings.Repeat("é", 64), "a reply"
	run := func(edit func(*Run)) *Run {
		r := goldenRun()
		r.SuiteVersion = "2.0"
		r.Model.UserConfirmed = &ModelIdentity{BaseModel: "m", Quant: "Q4_K_M", Format: "gguf", Quantizer: long, QuantizerSource: MakerUser}
		r.Model.Evidence.FileFingerprint = "gguf1:" + strings.Repeat("0a", 32)
		r.Tasks = &Tasks{Way: WayOpened, OpenedWith: "<think>\n\n</think>\n\n", Items: []TaskItem{{Family: "pick", Output: reply}}, Summary: map[string]TaskSummary{}}
		r.LongTasks = &LongTasks{Way: WayChat, Tasks: []LongTask{{ID: LongFaults, Rounds: []LongRound{{Reply: reply}}}}}
		r.EngineChecks = []EngineCheck{{ID: CheckDialog, Items: []CheckItem{{Reply: CheckReply{Text: reply, Calls: []CheckCall{{Name: "f", Arguments: "{}"}}}}}}}
		edit(r)
		return r
	}
	for name, c := range map[string]struct {
		set   func(r *Run, s string)
		field string
		value string
		model bool // text of the model: a damaged engine may write anything but NUL
	}{
		"maker":        {func(r *Run, s string) { r.Model.UserConfirmed.Quantizer = s }, "model.user_confirmed.quantizer", "unsloth", false},
		"maker source": {func(r *Run, s string) { r.Model.UserConfirmed.QuantizerSource = s }, "model.user_confirmed.quantizer_source", MakerFile, false},
		"fingerprint":  {func(r *Run, s string) { r.Model.Evidence.FileFingerprint = s }, "model.evidence.file_fingerprint", "gguf1:" + strings.Repeat("0a", 32), false},
		"block":        {func(r *Run, s string) { r.Tasks.OpenedWith = s }, "tasks.opened_with", "<think></think>", false},
		"answer":       {func(r *Run, s string) { r.Tasks.Items[0].Output = s }, "tasks.items[0].output", "7", true},
		"long reply":   {func(r *Run, s string) { r.LongTasks.Tasks[0].Rounds[0].Reply = s }, "long_tasks.tasks[0].rounds[0].reply", "7", true},
		"check reply":  {func(r *Run, s string) { r.EngineChecks[0].Items[0].Reply.Text = s }, "engine_checks[0].items[0].reply.text", "7", true},
		"tool":         {func(r *Run, s string) { r.EngineChecks[0].Items[0].Reply.Calls[0].Name = s }, "engine_checks[0].items[0].reply.calls[0]", "f", true},
		"arguments":    {func(r *Run, s string) { r.EngineChecks[0].Items[0].Reply.Calls[0].Arguments = s }, "engine_checks[0].items[0].reply.calls[0]", "{}", true},
	} {
		for bad, refused := range map[string]bool{"": false, "\x00": true, "\xff": true, "\x1b[0m": !c.model, "\x7f": !c.model, "\u0085": !c.model} {
			err := run(func(r *Run) { c.set(r, c.value+bad) }).Validate()
			var ve ValidationErrors
			if errors.As(err, &ve); ve.Has(c.field) != refused {
				t.Errorf("%s with %q: %v", name, bad, err)
			}
		}
	}
	if err := run(func(r *Run) { r.Model.UserConfirmed.Quantizer = long + "x" }).Validate(); err == nil {
		t.Error("a maker of 65 characters")
	}
	// Client 0.2.5 names no source and did not limit the name.
	old := goldenRun()
	old.Model.UserConfirmed = &ModelIdentity{BaseModel: "m", Quant: "Q4_K_M", Format: "gguf", Quantizer: "me\tand " + long + long}
	if err := old.Validate(); err != nil {
		t.Errorf("an upload of client 0.2.5: %v", err)
	}
}
