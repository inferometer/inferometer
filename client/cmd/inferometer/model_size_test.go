package main

import (
	"bufio"
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/modelsize"
	"github.com/inferometer/inferometer/client/internal/upload"
	"github.com/inferometer/inferometer/schema"
)

type reportingAdapter struct {
	pathAdapter
	bytes int64
}

func (r *reportingAdapter) ReportedModelBytes() int64 { return r.bytes }

func safetensorsModel(t *testing.T) (dir string, size int64) {
	t.Helper()
	dir = filepath.Join(t.TempDir(), "home", "alice", "models")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(dir, "model.safetensors")
	writeSafetensorsHeader(t, p, "model.embed_tokens.weight", "BF16")
	// The fixture has a header only; add the two bytes of data it declares.
	f, err := os.OpenFile(p, os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Write([]byte{0, 0}); err != nil {
		t.Fatal(err)
	}
	f.Close()
	fi, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	return dir, fi.Size()
}

func TestFindModelSize(t *testing.T) {
	dir, size := safetensorsModel(t)
	ctx := context.Background()
	if got := findModelSize(ctx, true, &pathAdapter{path: dir}, modelsize.Request{}); got.WeightBytes != size || got.source != schema.SizeSourceFile {
		t.Fatalf("path from the engine: %+v", got)
	}
	if got := findModelSize(ctx, true, &reportingAdapter{bytes: 5}, modelsize.Request{}); got.WeightBytes != 5 || got.source != schema.SizeSourceOllama {
		t.Fatalf("size from the engine's API: %+v", got)
	}
	if got := findModelSize(ctx, true, &reportingAdapter{pathAdapter: pathAdapter{path: dir}, bytes: 5}, modelsize.Request{}); got.WeightBytes != size {
		t.Fatalf("the file must win: %+v", got)
	}
	calls := 0
	remote := &reportingAdapter{pathAdapter: pathAdapter{path: dir, calls: &calls}, bytes: 5}
	if got := findModelSize(ctx, false, remote, modelsize.Request{Launched: dir, Cmdline: "x --model " + dir}); got != (measuredSize{}) || calls != 0 {
		t.Fatalf("remote engine: %+v, path read %d times", got, calls)
	}
	var e schema.ModelEvidence
	(measuredSize{}).apply(&e)
	if e.Size != nil {
		t.Fatal("an unknown size was recorded")
	}
}

// The document must hold the size and nothing about where the model is.
func TestRunRecordsModelSizeWithoutPaths(t *testing.T) {
	dir, size := safetensorsModel(t)
	run := func(o runOpts, a adapters.Adapter) (string, *schema.Run) {
		t.Helper()
		o.endpoint = withBenchinfoEnv(t, `{}`)
		detectAdapter = func(context.Context, string, string, string) (adapters.Adapter, error) { return a, nil }
		o.profile, o.yes, o.out = "quick", true, filepath.Join(t.TempDir(), "run.json")
		var w strings.Builder
		if err := runBenchmark(context.Background(), nil, &w, o); err != nil {
			t.Fatalf("%v\n%s", err, w.String())
		}
		raw, err := os.ReadFile(o.out)
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range []string{"alice", dir} {
			if strings.Contains(string(raw), s) || strings.Contains(w.String(), s) {
				t.Errorf("%q reached the document or the output", s)
			}
		}
		return w.String(), readRun(t, o.out)
	}
	quick := quickAdapter{pp: 1e6, tg: 1e6}

	log, r := run(runOpts{engineCmd: "vllm serve --model " + dir + " --port 1", engineName: "vllm"}, &quick)
	if sz := r.Model.Evidence.Size; sz == nil || sz.WeightBytes != size || sz.Source != schema.SizeSourceFile {
		t.Fatalf("command: size = %+v\n%s", sz, log)
	}
	if !strings.Contains(log, "Model size:") {
		t.Errorf("the size was not shown:\n%s", log)
	}
	_, r = run(runOpts{}, &pathAdapter{quickAdapter: quick, path: dir})
	if sz := r.Model.Evidence.Size; sz == nil || sz.WeightBytes != size {
		t.Fatalf("engine path: size = %+v", sz)
	}
	_, r = run(runOpts{engineLocal: "no", engineCmd: "vllm serve --model " + dir, engineName: "vllm"}, &pathAdapter{quickAdapter: quick, path: dir})
	if sz := r.Model.Evidence.Size; sz != nil {
		t.Fatalf("remote engine recorded %+v", sz)
	}
	_, r = run(runOpts{engineCmd: "vllm serve --model /nope/alice/m", engineName: "vllm"}, &quick)
	if sz := r.Model.Evidence.Size; sz != nil {
		t.Fatalf("missing model recorded %+v", sz)
	}
}

// A repository that is known only from the cache folder may be private: its name reaches neither run.json nor the upload
// without a yes, also not through the path the engine was started with.
func TestCacheOnlyRepoNeedsAYes(t *testing.T) {
	const repo, dir = "alice-smith/unreleased-model", "/data/hub/models--alice-smith--unreleased-model/snapshots/0123456789012345678901234567890123456789"
	served := schema.ModelInfo{Evidence: schema.ModelEvidence{ServedIDs: []string{dir}}}
	for name, c := range map[string]struct {
		cmd  string
		m    schema.ModelInfo
		want string
	}{
		"only the folder":        {"vllm serve " + dir, served, repo},
		"typed by the user":      {"vllm serve " + repo, served, ""},
		"served under this name": {"", schema.ModelInfo{Evidence: schema.ModelEvidence{ServedIDs: []string{repo}}}, ""},
		"reported by the engine": {"", schema.ModelInfo{Evidence: schema.ModelEvidence{HFRepo: repo}}, ""},
	} {
		s := measuredSize{Size: modelsize.Size{WeightBytes: 1, HFRepo: repo}}
		if got := s.takeCacheRepo(c.cmd, c.m); got != c.want || (s.HFRepo == "") != (c.want != "") {
			t.Errorf("%s: %q held back, %q kept", name, got, s.HFRepo)
		}
	}

	if out := sanitizeCmd("vllm serve " + dir + " --port 1"); strings.Contains(out, "unreleased") {
		t.Errorf("launch command keeps the name: %s", out)
	}
	run := &schema.Run{Model: served}
	clean, _, err := upload.Scrub(run, scrubOptions(""))
	if err != nil || strings.Contains(clean.Model.Evidence.ServedIDs[0], "unreleased") {
		t.Errorf("served id %q, err %v", clean.Model.Evidence.ServedIDs, err)
	}
	if got := sanitizeCmd("llama-server -m " + dir + "/Public-Model-Q4_K_M.gguf"); got != "llama-server -m Public-Model-Q4_K_M.gguf" {
		t.Errorf("file name lost: %s", got)
	}

	for answer, want := range map[string]string{"y\n": repo, "\n": "", "n\n": ""} {
		run := &schema.Run{}
		askCacheRepo(bufio.NewReader(strings.NewReader(answer)), io.Discard, run, repo, false)
		if run.Model.Evidence.HFRepo != want {
			t.Errorf("answer %q: repo %q", answer, run.Model.Evidence.HFRepo)
		}
	}
	run = &schema.Run{}
	if askCacheRepo(nil, io.Discard, run, repo, true); run.Model.Evidence.HFRepo != "" {
		t.Error("--yes included the name")
	}

	path := filepath.Join(t.TempDir(), "run.json")
	if err := upload.SaveCacheRepo(path, repo); err != nil || upload.LoadCacheRepo(path) != repo {
		t.Errorf("note not kept: %v", err)
	}
	if err := upload.SaveCacheRepo(path, ""); err != nil || upload.LoadCacheRepo(path) != "" {
		t.Errorf("the note of an earlier run stays: %v", err)
	}
}
