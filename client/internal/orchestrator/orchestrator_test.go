package orchestrator

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/schema"
)

func buildFake(t *testing.T) string {
	t.Helper()
	out := filepath.Join(t.TempDir(), "fakeengine")
	if runtime.GOOS == "windows" {
		out += ".exe"
	}
	cmd := exec.Command("go", "build", "-o", out, "./testdata/fakeengine")
	if b, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("build fake: %v\n%s", err, b)
	}
	return out
}

func mkZip(t *testing.T, files map[string]string, modes map[string]os.FileMode) []byte {
	var b bytes.Buffer
	zw := zip.NewWriter(&b)
	for n, c := range files {
		h := &zip.FileHeader{Name: n, Method: zip.Deflate}
		h.SetMode(0o755)
		if m, ok := modes[n]; ok {
			h.SetMode(m)
		}
		w, _ := zw.CreateHeader(h)
		w.Write([]byte(c))
	}
	zw.Close()
	return b.Bytes()
}

func TestSafeExtractionZip(t *testing.T) {
	cases := []struct {
		name  string
		files map[string]string
		modes map[string]os.FileMode
		bad   bool
	}{
		{"ok", map[string]string{"bin/llama-server": "x", "lib/a.so": "y"}, nil, false},
		{"zip-slip", map[string]string{"../evil": "x"}, nil, true},
		{"zip-slip nested", map[string]string{"a/../../evil": "x"}, nil, true},
		{"absolute", map[string]string{"/etc/evil": "x"}, nil, true},
		{"backslash", map[string]string{`..\evil`: "x"}, nil, true},
		{"symlink escape", map[string]string{"l": "../../etc"}, map[string]os.FileMode{"l": os.ModeSymlink | 0o777}, true},
		{"symlink absolute", map[string]string{"l": "/etc"}, map[string]os.FileMode{"l": os.ModeSymlink | 0o777}, true},
		{"symlink inside", map[string]string{"a": "x", "l": "a"}, map[string]os.FileMode{"l": os.ModeSymlink | 0o777}, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if runtime.GOOS == "windows" && strings.HasPrefix(c.name, "symlink inside") {
				t.Skip()
			}
			dir := t.TempDir()
			zp := filepath.Join(dir, "a.zip")
			os.WriteFile(zp, mkZip(t, c.files, c.modes), 0o644)
			root := filepath.Join(dir, "root")
			os.MkdirAll(root, 0o755)
			err := ExtractZip(zp, root)
			if c.bad != (err != nil) {
				t.Fatalf("err=%v bad=%v", err, c.bad)
			}
			if c.bad && !errors.Is(err, ErrUnsafePath) {
				t.Fatalf("want ErrUnsafePath got %v", err)
			}
			if _, e := os.Stat(filepath.Join(dir, "evil")); e == nil {
				t.Fatal("file escaped root")
			}
		})
	}
}

func TestSafeExtractionTar(t *testing.T) {
	mk := func(hs []tar.Header) string {
		var b bytes.Buffer
		gz := gzip.NewWriter(&b)
		tw := tar.NewWriter(gz)
		for _, h := range hs {
			h := h
			if h.Typeflag == tar.TypeReg {
				h.Size = 1
			}
			tw.WriteHeader(&h)
			if h.Typeflag == tar.TypeReg {
				tw.Write([]byte("x"))
			}
		}
		tw.Close()
		gz.Close()
		p := filepath.Join(t.TempDir(), "a.tar.gz")
		os.WriteFile(p, b.Bytes(), 0o644)
		return p
	}
	for name, hs := range map[string][]tar.Header{
		"traversal":   {{Name: "../x", Typeflag: tar.TypeReg, Mode: 0o644}},
		"symlink out": {{Name: "l", Typeflag: tar.TypeSymlink, Linkname: "../../x"}},
		"hardlink":    {{Name: "h", Typeflag: tar.TypeLink, Linkname: "/etc/passwd"}},
		// symlink then write through it
		"write through symlink": {{Name: "d", Typeflag: tar.TypeSymlink, Linkname: "."}, {Name: "d/../../x", Typeflag: tar.TypeReg, Mode: 0o644}},
	} {
		root := t.TempDir()
		if err := ExtractTarGz(mk(hs), root); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	root := t.TempDir()
	if err := ExtractTarGz(mk([]tar.Header{{Name: "b/", Typeflag: tar.TypeDir, Mode: 0o755}, {Name: "b/x", Typeflag: tar.TypeReg, Mode: 0o755}}), root); err != nil {
		t.Fatal(err)
	}
}

func releaseEngine(srvURL, sum string) *manifest.Engine {
	return &manifest.Engine{ID: "fake", Engine: "fake", Install: manifest.Install{
		Kind: manifest.KindGitHubRelease, Pin: "b1", BinPath: "bin",
		Assets: []manifest.Asset{{Name: "fake.zip", URL: srvURL + "/fake.zip", SHA256: sum}},
	}, Launch: "{bin}/x"}
}

func TestInstallRelease(t *testing.T) {
	zb := mkZip(t, map[string]string{"bin/server": "#!/bin/sh\n"}, nil)
	h := sha256.Sum256(zb)
	good := hex.EncodeToString(h[:])
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { hits++; w.Write(zb) }))
	defer srv.Close()
	in := &Installer{CacheDir: t.TempDir(), Platform: "linux-amd64"}

	if _, err := in.Install(context.Background(), releaseEngine(srv.URL, strings.Repeat("0", 64))); err == nil || !strings.Contains(err.Error(), "sha256 mismatch") {
		t.Fatalf("want sha mismatch, got %v", err)
	}
	if m, _ := filepath.Glob(filepath.Join(in.CacheDir, "fake", "*")); len(m) != 0 {
		t.Fatalf("cache polluted after mismatch: %v", m)
	}
	inst, err := in.Install(context.Background(), releaseEngine(srv.URL, good))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(inst.Dir, "server")); err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(inst.Dir, filepath.Join(in.CacheDir, "fake", "b1")) {
		t.Fatalf("dir %s", inst.Dir)
	}
	before := hits
	if _, err := in.Install(context.Background(), releaseEngine(srv.URL, good)); err != nil || hits != before {
		t.Fatalf("second install should hit cache: err=%v hits %d->%d", err, before, hits)
	}
	// 404
	bad := httptest.NewServer(http.NotFoundHandler())
	defer bad.Close()
	if _, err := in.Install(context.Background(), releaseEngine(bad.URL, strings.Repeat("1", 64))); err == nil {
		t.Fatal("expected download error")
	}
}

func TestSystemInstall(t *testing.T) {
	e := &manifest.Engine{ID: "s", Install: manifest.Install{Kind: manifest.KindSystem}, Launch: "{exe}"}
	if _, err := (&Installer{}).Install(context.Background(), e); err == nil {
		t.Fatal("expected error without binary")
	}
	f := filepath.Join(t.TempDir(), "bin")
	os.WriteFile(f, nil, 0o755)
	inst, err := (&Installer{SystemBin: map[string]string{"s": f}}).Install(context.Background(), e)
	if err != nil || inst.Exe != f {
		t.Fatal(err, inst)
	}
}

func TestDockerAndPipCommands(t *testing.T) {
	var m manifest.Manifest
	b, _ := os.ReadFile("testdata/manifest.sample.json")
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	if err := m.Validate(); err != nil {
		t.Fatal(err)
	}
	dk, _ := m.Find("vllm-docker")
	model := t.TempDir()
	inst := &Installed{Engine: dk, Image: DockerImageRef(dk)}
	got, err := BuildCommand(inst, LaunchParams{Model: model, Port: 9000, Ctx: 8192, GPUVendor: "nvidia"})
	if err != nil {
		t.Fatal(err)
	}
	line := strings.Join(got, " ")
	for _, w := range []string{"docker run --rm", "--gpus all", "-p 127.0.0.1:9000:9000", model + ":/models:ro",
		"vllm/vllm-openai@sha256:", "--model /models --port 9000 --max-model-len 8192"} {
		if !strings.Contains(line, w) {
			t.Errorf("missing %q in %s", w, line)
		}
	}
	amd, _ := BuildCommand(inst, LaunchParams{Model: model, Port: 1, Ctx: 1, GPUVendor: "amd"})
	if !strings.Contains(strings.Join(amd, " "), "--device=/dev/kfd") {
		t.Error("amd flags")
	}
	// file model mounts its dir
	mf := filepath.Join(model, "m.gguf")
	os.WriteFile(mf, nil, 0o644)
	got, _ = BuildCommand(inst, LaunchParams{Model: mf, Port: 1, Ctx: 1})
	if l := strings.Join(got, " "); !strings.Contains(l, model+":/models:ro") || !strings.Contains(l, "--model /models/m.gguf") {
		t.Error(l)
	}

	pv, _ := m.Find("sglang-venv")
	cmds := PipInstallCommands(pv, "/v")
	if len(cmds) != 2 || strings.Join(cmds[0], " ") != "python3 -m venv /v" || !strings.Contains(strings.Join(cmds[1], " "), "-m pip install") || cmds[1][len(cmds[1])-1] != "sglang==0.0.0" {
		t.Errorf("%v", cmds)
	}
	var ran [][]string
	in := &Installer{CacheDir: t.TempDir(), Exec: func(_ context.Context, name string, args ...string) error {
		ran = append(ran, append([]string{name}, args...))
		return nil
	}}
	pi, err := in.Install(context.Background(), pv)
	if err != nil || len(ran) != 2 {
		t.Fatal(err, ran)
	}
	pc, _ := BuildCommand(pi, LaunchParams{Model: "m", Port: 5, Ctx: 7})
	if !strings.HasSuffix(pc[0], "python") && !strings.HasSuffix(pc[0], "python.exe") {
		// {bin}/python template
		t.Logf("pip launch %v", pc)
	}
	ran = nil
	if _, err := in.Install(context.Background(), pv); err != nil || len(ran) != 0 {
		t.Fatal("pip install not cached", ran)
	}
	ran = nil
	if _, err := in.Install(context.Background(), dk); err != nil || len(ran) != 1 || ran[0][1] != "pull" {
		t.Fatal(ran)
	}
}

func TestSplitArgsAndTemplate(t *testing.T) {
	got := SplitArgs(`a "b c" 'd e'  f=""`)
	if len(got) != 4 || got[1] != "b c" || got[2] != "d e" || got[3] != "f=" {
		t.Fatalf("%q", got)
	}
	e := &manifest.Engine{ID: "x", Install: manifest.Install{Kind: manifest.KindSystem}, Launch: `{bin}/srv -m {model} --port {port} -c {ctx}`}
	argv, _ := BuildCommand(&Installed{Engine: e, Dir: "/my dir"}, LaunchParams{Model: "/m odels/a.gguf", Port: 1234, Ctx: 4096, ExtraArgs: "-fa off"})
	want := []string{"/my dir/srv", "-m", "/m odels/a.gguf", "--port", "1234", "-c", "4096", "-fa", "off"}
	if strings.Join(argv, "|") != strings.Join(want, "|") {
		t.Fatalf("%q", argv)
	}
}

func TestRing(t *testing.T) {
	r := NewRing(3)
	for i := 0; i < 10; i++ {
		r.Write([]byte("l" + strconv.Itoa(i) + "\n"))
	}
	r.Write([]byte("part"))
	if got := r.String(); got != "l8\nl9\npart" {
		t.Fatalf("%q", got)
	}
}

func fakeInst(t *testing.T, bin string, args string) (*Installed, string) {
	e := &manifest.Engine{ID: "fake", Install: manifest.Install{Kind: manifest.KindSystem}, Launch: "{exe} --port {port} --model {model} --ctx {ctx} " + args}
	return &Installed{Engine: e, Exe: bin}, ""
}

func TestLaunchReadyStop(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("unix process group test")
	}
	bin := buildFake(t)
	pidf := filepath.Join(t.TempDir(), "pid")
	inst, _ := fakeInst(t, bin, "--pidfile "+pidf+" --ignore-term")
	port, _ := FreePort()
	p, err := LaunchEngine(inst, LaunchParams{Model: "m", Port: port, Ctx: 1})
	if err != nil {
		t.Fatal(err)
	}
	p.StopGrace = 300 * time.Millisecond
	defer p.Stop()
	ctx := context.Background()
	if err := WaitReady(ctx, p, "http://127.0.0.1:"+strconv.Itoa(port), manifest.Ready{HTTPGet: "/health", TimeoutS: 20}, 50*time.Millisecond); err != nil {
		t.Fatal(err, p.Log.String())
	}
	b, _ := os.ReadFile(pidf)
	child, _ := strconv.Atoi(string(b))
	if child == 0 || !alive(child) {
		t.Fatal("child not running")
	}
	start := time.Now()
	p.Stop() // ignores SIGTERM -> SIGKILL after grace
	if time.Since(start) > 5*time.Second || !p.Exited() {
		t.Fatalf("stop slow/failed %v", time.Since(start))
	}
	time.Sleep(200 * time.Millisecond)
	if alive(child) {
		killPID(child)
		t.Fatal("child survived: process group not killed")
	}
	if !strings.Contains(p.Log.String(), "listening") {
		t.Fatal("log not captured")
	}
}

func TestWaitReadyEarlyExitAndTimeout(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip()
	}
	bin := buildFake(t)
	inst, _ := fakeInst(t, bin, "--mode oom")
	port, _ := FreePort()
	p, _ := LaunchEngine(inst, LaunchParams{Model: "m", Port: port, Ctx: 1})
	defer p.Stop()
	start := time.Now()
	err := WaitReady(context.Background(), p, "http://127.0.0.1:"+strconv.Itoa(port), manifest.Ready{TimeoutS: 60}, 20*time.Millisecond)
	if !errors.Is(err, ErrExitedEarly) || time.Since(start) > 5*time.Second {
		t.Fatalf("err=%v after %v", err, time.Since(start))
	}
	<-p.Done()
	f := Classify(StageLoad, false, p.Log.String())
	if f.Class != schema.FailOOM {
		t.Fatalf("class %s", f.Class)
	}

	inst, _ = fakeInst(t, bin, "--mode slow")
	port, _ = FreePort()
	p2, _ := LaunchEngine(inst, LaunchParams{Model: "m", Port: port, Ctx: 1})
	p2.StopGrace = time.Second
	defer p2.Stop()
	err = WaitReady(context.Background(), p2, "http://127.0.0.1:"+strconv.Itoa(port), manifest.Ready{TimeoutS: 1}, 50*time.Millisecond)
	if !errors.Is(err, ErrReadyTimeout) {
		t.Fatal(err)
	}
}

func TestClassify(t *testing.T) {
	cases := []struct {
		name  string
		stage Stage
		to    bool
		log   string
		want  string
	}{
		{"install", StageInstall, false, "sha mismatch", schema.FailInstall},
		{"oom", StageLoad, false, "ggml\nCUDA error: out of memory\n", schema.FailOOM},
		{"oom2", StageRun, false, "ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate 4096 MiB", schema.FailOOM},
		{"oom upper", StageLoad, false, "CUDA Out Of Memory", schema.FailOOM},
		{"no kernel", StageLoad, false, "CUDA error: no kernel image is available for execution on the device", schema.FailUnsupportedArch},
		{"unsupported gpu", StageLoad, false, "Unsupported GPU: sm_61", schema.FailUnsupportedArch},
		{"gfx unsupported", StageLoad, false, "rocBLAS error: Cannot read TensileLibrary: unsupported gfx1201", schema.FailUnsupportedArch},
		{"gfx benign load fail", StageLoad, false, "Device 0: AMD Radeon RX 9070 XT, gfx1201\nerror: bad magic", schema.FailLoad},
		{"model arch", StageLoad, false, "llama_model_load: error loading model: unknown model architecture: 'foo'", schema.FailUnsupportedModel},
		{"load", StageLoad, false, "error: could not open file", schema.FailLoad},
		{"timeout", StageLoad, true, "loading...", schema.FailTimeout},
		{"crash", StageRun, false, "Segmentation fault", schema.FailCrash},
		{"missing binary is an install problem", StageLoad, false, "start llama-server: fork/exec /x/b1/llama-server: no such file or directory", schema.FailInstall},
		{"missing child binary during a run is still an install problem", StageRun, false, "error starting llama-server: /x/b1/llama-server binary not found (checked: llama-server.exe, llama-server)", schema.FailInstall},
		{"not executable", StageLoad, false, "start server: fork/exec /x/server: exec format error", schema.FailInstall},
		{"glibc too old", StageLoad, false, "llama-server: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found (required by libggml-base.so.1)", schema.FailInstall},
	}
	for _, c := range cases {
		if got := Classify(c.stage, c.to, c.log).Class; got != c.want {
			t.Errorf("%s: got %s want %s", c.name, got, c.want)
		}
	}
	long := strings.Repeat("x\n", 10000)
	if f := Classify(StageLoad, false, long); len(f.LogTail) > 8192 {
		t.Fatal("log tail too long")
	}
	home, _ := os.UserHomeDir()
	if f := Classify(StageLoad, false, "open "+home+"/models/a.gguf failed"); strings.Contains(f.LogTail, home) {
		t.Fatal("home dir leaked")
	}
}

func TestEligibility(t *testing.T) {
	dir := t.TempDir()
	gg := filepath.Join(dir, "a.gguf")
	os.WriteFile(gg, []byte("GGUF\x03\x00\x00\x00"), 0o644)
	txt := filepath.Join(dir, "b.gguf")
	os.WriteFile(txt, []byte("nope"), 0o644)
	st := filepath.Join(dir, "hf")
	os.MkdirAll(st, 0o755)
	os.WriteFile(filepath.Join(st, "model-00001.safetensors"), []byte("x"), 0o644)
	for p, want := range map[string]string{gg: "gguf", txt: "", st: "safetensors"} {
		if got, err := DetectFormat(p); err != nil || got != want {
			t.Errorf("%s: %q %v", p, got, err)
		}
	}
	if _, err := DetectFormat(filepath.Join(dir, "none")); err == nil {
		t.Error("missing path")
	}
	cuda := &manifest.Engine{ID: "c", Formats: []string{"gguf"}, Platforms: []string{"linux-amd64"}, Requires: manifest.Requires{GPUVendor: "nvidia", MinDriver: "550"}}
	cases := []struct {
		fmt, plat string
		v         []string
		drv       string
		want      bool
	}{
		{"gguf", "linux-amd64", []string{"nvidia"}, "560.1", true},
		{"safetensors", "linux-amd64", []string{"nvidia"}, "", false},
		{"gguf", "darwin-arm64", []string{"nvidia"}, "", false},
		{"gguf", "linux-amd64", []string{"amd"}, "", false},
		{"gguf", "linux-amd64", []string{"nvidia"}, "535.1", false},
	}
	for i, c := range cases {
		if ok, why := Eligible(cuda, c.fmt, c.plat, c.v, c.drv); ok != c.want {
			t.Errorf("case %d: %v %s", i, ok, why)
		}
	}
	var m manifest.Manifest
	b, _ := os.ReadFile("testdata/manifest.sample.json")
	json.Unmarshal(b, &m)
	e, _ := m.Find("llamacpp-cuda")
	if v := SweepVariants(e, false); len(v) != 4 || v[0].Label != "baseline" {
		t.Errorf("%v", v)
	}
	if v := SweepVariants(e, true); len(v) != 5 {
		t.Errorf("%v", v)
	}
	if v := SweepVariants(&manifest.Engine{}, true); len(v) != 1 {
		t.Error(v)
	}
}

func TestSessionOOMAndOK(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip()
	}
	bin := buildFake(t)
	for _, tc := range []struct{ args, class string }{{"--mode oom", schema.FailOOM}, {"", ""}} {
		inst, _ := fakeInst(t, bin, tc.args)
		s := &Session{Installer: &Installer{SystemBin: map[string]string{"fake": bin}}, Model: "m", Ctx: 1,
			ReadyInterval: 20 * time.Millisecond, StopGrace: time.Second}
		called := false
		var launchedPID int32
		f, err := s.Run(context.Background(), inst.Engine, Variant{}, func(ctx context.Context, l Launched) error {
			called = true
			launchedPID = l.PID
			resp, err := http.Get(l.Endpoint + "/v1/models")
			if err == nil {
				resp.Body.Close()
			}
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
		if tc.class == "" && (f != nil || !called) {
			t.Fatalf("unexpected %+v called=%v", f, called)
		}
		if tc.class == "" && launchedPID <= 0 {
			t.Errorf("Launched.PID = %d, want the launched engine process", launchedPID)
		}
		if tc.class != "" && (f == nil || f.Class != tc.class || called) {
			t.Fatalf("want %s got %+v", tc.class, f)
		}
	}
}

func TestSessionLaunchExtra(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip()
	}
	bin := buildFake(t)
	inst, _ := fakeInst(t, bin, "")
	s := &Session{Installer: &Installer{SystemBin: map[string]string{"fake": bin}}, Model: "/m/my model.gguf", Ctx: 1,
		ReadyInterval: 20 * time.Millisecond, StopGrace: time.Second,
		LaunchExtra: func(*manifest.Engine) []string { return []string{"--cache-ram", "0", "--jinja"} }}
	var cmdline string
	f, err := s.Run(context.Background(), inst.Engine, Variant{Args: "--flashattention"}, func(ctx context.Context, l Launched) error {
		cmdline = l.Cmdline
		if got := SplitArgs(l.Cmdline); !slices.Equal(got, l.Argv) || !slices.Contains(got, "/m/my model.gguf") {
			t.Errorf("command line %q does not split back into %q", l.Cmdline, l.Argv)
		}
		return nil
	})
	if err != nil || f != nil {
		t.Fatalf("run: %v %+v", err, f)
	}
	for _, want := range []string{"--flashattention", "--cache-ram 0", "--jinja"} {
		if !strings.Contains(cmdline, want) {
			t.Errorf("launch command %q lacks %q", cmdline, want)
		}
	}
}

func TestInstallReleaseSingleTopDir(t *testing.T) {
	tests := []struct {
		name    string
		files   map[string]string
		binPath string
		wantSub string // expected inst.Dir relative to the install dir ("" = the install dir itself)
	}{
		{"one top-level directory is flattened into the fixed dir", map[string]string{"llama-b1/llama-server": "x", "llama-b1/libllama.so": "y"}, "", ""},
		{"files at the top level: install dir", map[string]string{"llama-server": "x", "lib/libllama.so": "y"}, "", ""},
		{"two top-level directories: install dir", map[string]string{"a/server": "x", "b/lib.so": "y"}, "", ""},
		{"explicit bin_path wins", map[string]string{"llama-b1/bin/llama-server": "x"}, "llama-b1/bin", "llama-b1/bin"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			zb := mkZip(t, tc.files, nil)
			h := sha256.Sum256(zb)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write(zb) }))
			defer srv.Close()
			in := &Installer{CacheDir: t.TempDir(), Platform: "linux-amd64"}
			e := releaseEngine(srv.URL, hex.EncodeToString(h[:]))
			e.Install.BinPath = tc.binPath
			want := filepath.Join(in.CacheDir, "fake", "b1", filepath.FromSlash(tc.wantSub))
			for _, pass := range []string{"fresh", "cached"} {
				inst, err := in.Install(context.Background(), e)
				if err != nil {
					t.Fatal(err)
				}
				if inst.Dir != want {
					t.Fatalf("%s: dir %s, want %s", pass, inst.Dir, want)
				}
			}
		})
	}
}

func TestInstallReleaseMultipleAssets(t *testing.T) {
	main := mkZip(t, map[string]string{"llama-b1/llama-server": "x", "llama-b1/libggml.so": "y"}, nil)
	rt := mkZip(t, map[string]string{"cudart-b1/libcudart.so.12": "z", "cudart-b1/libcublas.so.12": "w"}, nil)
	sum := func(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "rt.zip") {
			w.Write(rt)
			return
		}
		w.Write(main)
	}))
	defer srv.Close()
	e := &manifest.Engine{ID: "multi", Engine: "fake", Launch: "{bin}/llama-server", Install: manifest.Install{
		Kind: manifest.KindGitHubRelease, Pin: "b1", Assets: []manifest.Asset{
			{Platform: "linux-amd64", Name: "main.zip", URL: srv.URL + "/main.zip", SHA256: sum(main)},
			{Platform: "linux-amd64", Name: "rt.zip", URL: srv.URL + "/rt.zip", SHA256: sum(rt)},
			{Platform: "windows-amd64", Name: "other.zip", URL: srv.URL + "/other.zip", SHA256: strings.Repeat("0", 64)},
		}}}
	in := &Installer{CacheDir: t.TempDir(), Platform: "linux-amd64"}
	for _, pass := range []string{"fresh", "cached"} {
		inst, err := in.Install(context.Background(), e)
		if err != nil {
			t.Fatalf("%s: %v", pass, err)
		}
		if want := filepath.Join(in.CacheDir, "multi", "b1"); inst.Dir != want { // fixed layout: no release-named folder
			t.Fatalf("%s: dir %s, want %s", pass, inst.Dir, want)
		}
		for _, f := range []string{"llama-server", "libggml.so", "libcudart.so.12", "libcublas.so.12"} {
			if _, err := os.Stat(filepath.Join(inst.Dir, f)); err != nil {
				t.Fatalf("%s: %s missing: %v", pass, f, err)
			}
		}
	}
	// a wrong pin on the second asset fails the whole install and leaves no half-installed engine behind
	e.Install.Assets[1].SHA256 = strings.Repeat("1", 64)
	in2 := &Installer{CacheDir: t.TempDir(), Platform: "linux-amd64"}
	if _, err := in2.Install(context.Background(), e); err == nil || !strings.Contains(err.Error(), "sha256 mismatch for rt.zip") {
		t.Fatalf("want rt.zip mismatch, got %v", err)
	}
	if m, _ := filepath.Glob(filepath.Join(in2.CacheDir, "multi", "*")); len(m) != 0 {
		t.Fatalf("cache polluted: %v", m)
	}
}
