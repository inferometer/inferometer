package upload

import (
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/checks"
	"github.com/inferometer/inferometer/suite/tasks"
)

func TestValidityLinesAndPreview(t *testing.T) {
	yes, no := true, false
	one := 1
	run := &schema.Run{
		Hardware: schema.Hardware{GPUs: []schema.GPU{{Name: "g", OtherComputeProcesses: &one}}},
		Perf: []schema.PerfResult{
			{Test: "pp512", Reps: []schema.Rep{{}}, CacheHit: &yes, ContaminationCheck: schema.ContamContaminated, Contaminated: true},
			{Test: "tg128", Reps: []schema.Rep{{}}, CacheHit: &no, Repeatability: schema.RepUnstable,
				ITLp99: &schema.Pctl{Valid: false}, ContaminationCheck: schema.ContamRemeasured},
			{Test: "pp2048", Reps: []schema.Rep{{}}, ContaminationCheck: schema.ContamUnavailable},
			{Test: "skipped", Skipped: new(string)},
		},
		Concurrency: []schema.ConcurrencyResult{{C: 4, ConcurrencyNotReached: true, ContaminationCheck: schema.ContamOK}},
	}
	got := strings.Join(ValidityLines(run), "\n")
	for _, want := range []string{
		"1 of 3 perf tests marked cache hit, 1 unverified",
		"1 points contaminated, 1 re-measured clean, 1 unchecked",
		"1 low-confidence ITL percentiles", "1 tests unstable",
		"1 levels did not reach", "GPU 0: 1",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in:\n%s", want, got)
		}
	}
	if pv := Preview(run, -1); !strings.Contains(pv, "Validity:") {
		t.Errorf("preview must show the validity summary:\n%s", pv)
	}
	if lines := ValidityLines(&schema.Run{}); len(lines) != 0 {
		t.Errorf("empty run: %v", lines)
	}
}

func TestEncodeCarriesSuite13Fields(t *testing.T) {
	// The preview shows exactly Encode's output: new fields must be in it, nothing is dropped.
	one := 1
	run := &schema.Run{Hardware: schema.Hardware{GPUs: []schema.GPU{{OtherComputeProcesses: &one}}},
		Perf: []schema.PerfResult{{Test: "tg128", Repeatability: schema.RepStable, ITLChunkP50: &schema.Pctl{Value: 3, Valid: true, N: 40}}}}
	b, err := Encode(run)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"other_compute_processes": 1`, `"repeatability": "stable"`, `"itl_chunk_p50"`} {
		if !strings.Contains(string(b), want) {
			t.Errorf("encoded document lacks %s", want)
		}
	}
}

func TestTaskLines(t *testing.T) {
	if len(TaskLines(&schema.Run{})) != 0 {
		t.Fatal("no tasks, no lines")
	}
	slow, thinks, ctx, score := schema.SkipTooSlow, schema.SkipThinking, schema.SkipCtx, 62.4
	checks := []schema.TemplateCheck{{Structure: "system", N: 2, StructuredPass: 1, PlainPass: 2, StructuredLeaks: 1}, {Structure: "tool_call"}}
	asked := &schema.Tasks{Way: schema.WayOpened, TemplateChecks: checks, Summary: map[string]schema.TaskSummary{}}
	for i, it := range tasks.QuickItems() {
		ti := schema.TaskItem{Family: it.Family, Index: it.Index, Difficulty: it.Difficulty, ClientCorrect: i%4 != 0, OffForm: i%8 == 0}
		if ti.Errored = i == 1; ti.Errored {
			ti.ClientCorrect = false
		}
		asked.Items = append(asked.Items, ti)
	}
	asked.Summary = taskgrade.Summarize(asked.Items)
	for _, c := range []struct {
		run  *schema.Run
		want []string
	}{
		{&schema.Run{SuiteVersion: "2.0", Tasks: asked, LongTasks: &schema.LongTasks{Way: schema.WayOpened, ClientScore: &score, Tasks: []schema.LongTask{{ID: "faults", ClientScore: &score}}}},
			[]string{"quick questions: 449 of 599 right, 75 not in the asked form\n", "the request failed: 1 (not counted as wrong)", "right per level: 1: 89/119, 2: 90/120", "right per kind: pick ",
				"asked with the reply already opened, because in a normal chat it did not answer", "long tasks: 62.4 of 100 (faults 62)", "system 1/2 (plain 2/2, leaks 1)", "tool_call skipped"}},
		{&schema.Run{SuiteVersion: "2.0", Tasks: &schema.Tasks{Skipped: &thinks}, LongTasks: &schema.LongTasks{Skipped: &slow}},
			[]string{"quick questions: not run, this model always thinks", "long tasks: left out, they would take too long (limit 30; --no-time-limit runs them anyway)"}},
		{&schema.Run{SuiteVersion: "2.0", LongTasks: &schema.LongTasks{Skipped: &slow, PredictedS: 2700}}, []string{"long tasks: left out, they would take about 45 min (limit 30; --no-time-limit runs them anyway)"}},
		{&schema.Run{SuiteVersion: "2.0", Tasks: &schema.Tasks{Skipped: &slow, PredictedS: 5400}, LongTasks: &schema.LongTasks{Skipped: &ctx, NeedsCtx: 11963}},
			[]string{"quick questions: left out, they would take about 1 h 30 min (limit 60; --no-time-limit runs them anyway)", "long tasks: not run, they need a context of 11963 tokens"}},
		{&schema.Run{SuiteVersion: "2.0", Tasks: &schema.Tasks{Summary: map[string]schema.TaskSummary{"pick": {N: 30, Correct: 20, Errors: 20}}},
			LongTasks: &schema.LongTasks{Way: schema.WayThinking, Tasks: []schema.LongTask{{ID: "boxes", Rounds: []schema.LongRound{{Error: "http"}, {Error: "timeout"}}}}}},
			[]string{"no score, because more than 2%", "long tasks: no score, with the model's normal thinking (boxes no score)", "the request failed: 2 (not counted as wrong)"}},
		{&schema.Run{SuiteVersion: "1.9", Tasks: &schema.Tasks{Summary: map[string]schema.TaskSummary{"trace": {N: 12, Correct: 5, Errors: 2}}}},
			[]string{"12 items scored, 2 harness errors"}},
	} {
		got := strings.Join(TaskLines(c.run), "\n")
		for _, want := range c.want {
			if !strings.Contains(got, want) {
				t.Errorf("missing %q in:\n%s", want, got)
			}
		}
		if !strings.Contains(Preview(c.run, -1), TaskLines(c.run)[0]) {
			t.Error("the preview does not show the task lines")
		}
	}
}

func TestPreviewProvenanceBlock(t *testing.T) {
	h := strings.Repeat("ab", 32)
	full := &schema.Provenance{
		EngineProfile: &schema.ProfileProvenance{ID: "llamacpp", SHA256: h},
		Manifest: &schema.ManifestProvenance{SHA256: strings.Repeat("cd", 32), KeyID: "0123456789abcdef", SuiteVersion: "1.3",
			Engine: &schema.ManifestEngineProvenance{ID: "llamacpp-cuda", Pin: "b7012", Channel: "latest",
				ResolvedTag: "b7013", Fallback: true,
				Assets: []schema.ManifestAssetProvenance{{Name: "a.zip", SHA256: h}, {Name: "b.zip", SHA256: h}}}},
		LaunchArgv: []string{"llama-server", "-m", "q.gguf"},
	}
	for _, c := range []struct {
		name string
		prov *schema.Provenance
		want []string
		none []string
	}{
		{"full", full, []string{"Provenance", "llamacpp  sha256 " + h[:12], "manifest        sha256 " + strings.Repeat("cd", 6),
			"engine llamacpp-cuda@b7012, 2 assets", "channel latest -> b7013 (fallback to pin)", "3 arguments"}, []string{h}},
		{"profile only", &schema.Provenance{EngineProfile: full.EngineProfile}, []string{"engine profile  llamacpp"}, []string{"manifest ", "launch argv"}},
		{"none", nil, nil, []string{"Provenance"}},
		{"empty section", &schema.Provenance{}, nil, []string{"Provenance"}},
	} {
		run := &schema.Run{Provenance: c.prov}
		got := Preview(run, -1)
		for _, w := range c.want {
			if !strings.Contains(got, w) {
				t.Errorf("%s: preview lacks %q:\n%s", c.name, w, got)
			}
		}
		for _, w := range c.none {
			if strings.Contains(got, w) {
				t.Errorf("%s: preview must not contain %q", c.name, w)
			}
		}
		// what is shown is what is sent: the section is in the encoded document and in the section list
		enc, _ := Encode(run)
		if has := strings.Contains(string(enc), `"provenance"`); has != (c.prov != nil) {
			t.Errorf("%s: encoded provenance present=%v", c.name, has)
		}
	}
}

func TestAccuracyLines(t *testing.T) {
	if len(AccuracyLines(&schema.Run{})) != 0 {
		t.Fatal("no accuracy, no lines")
	}
	skip := schema.SkipUnsupported
	run := &schema.Run{Accuracy: &schema.Accuracy{
		Suite: "qbench", Version: "1.0",
		Benches: []schema.AccuracyBench{
			{ID: "gsm8k", Summary: schema.AccuracySummary{N: 4, Correct: 3, Errors: 1}},
			{ID: "humaneval", Items: []schema.AccuracyItem{}, Summary: schema.AccuracySummary{}, Skipped: &skip},
			{ID: "aime", Items: []schema.AccuracyItem{{Index: 0, Errored: true, ErrorKind: schema.AccuracyErrTimeout}}, Summary: schema.AccuracySummary{Errors: 1}},
		},
	}}
	got := strings.Join(AccuracyLines(run), "\n")
	for _, want := range []string{
		"4 questions scored, 3 correct, 2 errors (qbench 1.0)",
		"gsm8k 75.0% (3/4), 1 errors",
		"humaneval skipped (unsupported)",
		"aime withheld, 1 errors",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in:\n%s", want, got)
		}
	}
	pv := Preview(run, -1)
	if !strings.Contains(pv, "Exam:      4 questions scored") {
		t.Errorf("preview must show the exam:\n%s", pv)
	}
}

func TestCapOutputsAccuracy(t *testing.T) {
	run := &schema.Run{Accuracy: &schema.Accuracy{Benches: []schema.AccuracyBench{{
		ID: "gsm8k", Items: []schema.AccuracyItem{{Index: 0}},
	}}}}
	run.Accuracy.Benches[0].Items[0].Answer = strings.Repeat("x", schema.MaxOutputBytes+10)
	run, _, err := Scrub(run, ScrubOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got := len(run.Accuracy.Benches[0].Items[0].Answer); got != schema.MaxOutputBytes {
		t.Fatalf("accuracy answer cap = %d, want %d", got, schema.MaxOutputBytes)
	}
}

// The error text of a P8 item can name this machine, so it gets every rule. The answer is model output: only exact
// known secrets and the home directory are removed from it, as in the task outputs.
func TestScrubAccuracyFreeText(t *testing.T) {
	run := &schema.Run{Accuracy: &schema.Accuracy{Benches: []schema.AccuracyBench{{
		ID: "gsm8k",
		Items: []schema.AccuracyItem{{
			Index: 0, Errored: true, ErrorKind: schema.AccuracyErrHTTP,
			Error:  "POST http://192.168.1.5:8080/v1/chat/completions: HTTP 500 /home/alice/secret.gguf key sk-test-123",
			Answer: "x // 2 in /home/alice/a with sk-test-123",
		}},
	}}}}
	out, _, err := Scrub(run, ScrubOptions{HomeDir: "/home/alice", Secrets: []string{"sk-test-123"}})
	if err != nil {
		t.Fatal(err)
	}
	it := out.Accuracy.Benches[0].Items[0]
	for _, bad := range []string{"192.168.1.5", "/home/alice", "sk-test-123"} {
		if strings.Contains(it.Error, bad) || strings.Contains(it.Answer, bad) {
			t.Errorf("accuracy text leaked %q: error=%q answer=%q", bad, it.Error, it.Answer)
		}
	}
	if !strings.HasPrefix(it.Answer, "x // 2 in ") {
		t.Errorf("answer was rewritten: %q", it.Answer)
	}
}

func TestCheckLines(t *testing.T) {
	skip := schema.SkipUnsupported
	run := &schema.Run{SuiteVersion: "2.0", EngineChecks: []schema.EngineCheck{{ID: schema.CheckToolCalls, Skipped: &skip}, {ID: schema.CheckDialog}}}
	for i := range 3 {
		run.EngineChecks[1].Items = append(run.EngineChecks[1].Items, schema.CheckItem{Index: i, Reply: checks.Right(2, schema.CheckDialog, i)})
	}
	right := run.EngineChecks[1].Items[1].Reply
	run.EngineChecks[1].Items[1] = schema.CheckItem{Index: 1, Reply: schema.CheckReply{}, Plain: &right} // an empty reply points to the engine
	want := "Engine checks: chat over several turns 2 of 3 right, 1 wrong because of the engine\n  Engine checks: tool calls not run (unsupported)\n"
	if pv := Preview(run, -1); !strings.Contains(pv, want) {
		t.Errorf("missing %q in:\n%s", want, pv)
	}
}

func TestModelFileInPreview(t *testing.T) {
	fp, sha := "gguf1:"+strings.Repeat("0a", 32), strings.Repeat("1b", 32)
	run := &schema.Run{Model: schema.ModelInfo{
		Evidence:      schema.ModelEvidence{FileName: "Qwen3-8B-UD-Q4_K_XL.gguf", FileFingerprint: fp, FileSHA256: sha, HFRepo: "unsloth/Qwen3-8B-GGUF"},
		UserConfirmed: &schema.ModelIdentity{BaseModel: "qwen3-8b", Quant: "Q4_K_XL", Format: "gguf", Quantizer: "unsloth", QuantizerSource: schema.MakerFile}}}
	run.Model.Evidence.SetSize(5e9, 0, "", "", schema.SizeSourceFile)
	got := Preview(run, -1)
	for _, want := range []string{"(quantizer unsloth, from the model file's own metadata)",
		"Model file: Qwen3-8B-UD-Q4_K_XL.gguf | 5.0 GB | Hugging Face repo unsloth/Qwen3-8B-GGUF | fingerprint " + fp + " | sha256 " + sha} {
		if !strings.Contains(got, want) {
			t.Errorf("no %q in\n%s", want, got)
		}
	}
	if strings.Contains(Preview(&schema.Run{}, -1), "Model file:") {
		t.Error("a line about an unknown file")
	}
}
