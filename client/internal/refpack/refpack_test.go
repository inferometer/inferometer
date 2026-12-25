package refpack

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/kld"
	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/client/internal/orchestrator"
	"github.com/inferometer/inferometer/schema"
)

func loadFixture(t *testing.T) *CompletionResponse {
	t.Helper()
	b, err := os.ReadFile("testdata/completion_llamacpp_unverified.json")
	if err != nil {
		t.Fatal(err)
	}
	var r CompletionResponse
	if err := json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	return &r
}

func TestSHA256FileStreaming(t *testing.T) {
	p := filepath.Join(t.TempDir(), "f.gguf")
	data := []byte(strings.Repeat("abc", 1<<20)) // 3 MiB: several chunks
	os.WriteFile(p, data, 0o644)
	var calls int
	var last int64
	got, err := SHA256File(context.Background(), p, func(d, tot int64) {
		calls++
		last = d
		if tot != int64(len(data)) {
			t.Fatalf("total %d", tot)
		}
	})
	if err != nil || got != SHA256Hex(data) || calls < 3 || last != int64(len(data)) {
		t.Fatalf("got %s err %v calls %d", got, err, calls)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := SHA256File(ctx, p, nil); err == nil {
		t.Fatal("want cancel error")
	}
}

// The llama-server /completion body must never carry top_p/top_k of 0: 0 means "unset" and strict
// servers reject it. Positive values are preserved.
func TestHTTPCompleterOmitsNonPositiveSampling(t *testing.T) {
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&body)
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()
	c := HTTPCompleter(srv.URL, nil)

	if _, err := c(context.Background(), CompletionRequest{Prompt: "p", NPredict: 1, TopK: 0, TopP: 0}); err != nil {
		t.Fatal(err)
	}
	if _, ok := body["top_p"]; ok {
		t.Fatalf("body carried top_p: %v", body["top_p"])
	}
	if _, ok := body["top_k"]; ok {
		t.Fatalf("body carried top_k: %v", body["top_k"])
	}
	if _, err := c(context.Background(), CompletionRequest{Prompt: "p", NPredict: 1, TopK: 1, TopP: 1}); err != nil {
		t.Fatal(err)
	}
	if body["top_p"] != float64(1) || body["top_k"] != float64(1) {
		t.Fatalf("positive sampling fields were lost: %v", body)
	}
}

func TestConvertPositions(t *testing.T) {
	pos, err := ConvertPositions(loadFixture(t), 20)
	if err != nil {
		t.Fatal(err)
	}
	if len(pos) != 3 { // EOS entry dropped
		t.Fatalf("len %d", len(pos))
	}
	if len(pos[0].Top) != 20 || pos[0].Top[0].T != " the" {
		t.Fatalf("top %+v", pos[0].Top[:2])
	}
	// split UTF-8 character: first half piece "", second half carries the character
	if pos[1].T != "" || pos[2].T != "é" {
		t.Fatalf("pieces %q %q", pos[1].T, pos[2].T)
	}
	r := loadFixture(t)
	r.Probs[0].TopLogprobs = nil
	r.Probs[0].TopProbs = json.RawMessage(`[]`)
	if _, err := ConvertPositions(r, 20); err == nil || !strings.Contains(err.Error(), "post_sampling") {
		t.Fatalf("err %v", err)
	}
	r = loadFixture(t)
	r.Probs[0].TopLogprobs[0].ID, r.Probs[0].TopLogprobs[0].Logprob = 99, -0.01
	if _, err := ConvertPositions(r, 20); err == nil {
		t.Fatal("want non-greedy error")
	}
}

func TestBuildFilePack(t *testing.T) {
	var reqs []CompletionRequest
	fixed := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
	fx := loadFixture(t)
	sha := strings.Repeat("ab", 32)
	p, err := BuildFilePack(context.Background(), FileOptions{Slug: "tiny", FileSHA256: strings.ToUpper(sha), EngineVer: "b9999",
		Prov: Provenance{CPUModel: "X", Threads: 4, OS: "linux", Arch: "amd64", ClientVersion: "v", Device: "cpu"},
		Now:  func() time.Time { return fixed },
		Complete: func(_ context.Context, r CompletionRequest) (*CompletionResponse, error) {
			reqs = append(reqs, r)
			return fx, nil
		}})
	if err != nil {
		t.Fatal(err)
	}
	if len(reqs) != 24 || reqs[0].NProbs != 20 || reqs[0].PostSamplingProbs || reqs[0].NPredict != 128 || reqs[0].Temperature != 0 {
		t.Fatalf("requests %+v", reqs[0])
	}
	data, err := Encode(p)
	if err != nil {
		t.Fatal(err)
	}
	got, err := kld.Decode(data) // verifies format_version and content_sha256
	if err != nil {
		t.Fatal(err)
	}
	if got.Pack != "file:"+sha+"@1" || got.Kind != "file" || got.FileSHA256 != sha || got.ReferenceEngine != "llamacpp-cpu" || len(got.Prompts) != 24 || got.Prompts[0].Text != " theé" {
		t.Fatalf("pack %+v", got.Pack)
	}
	if kld.SelectPack([]*kld.Pack{got}, sha) == nil {
		t.Fatal("SelectPack must pick the file pack")
	}
	if err := CheckPrivacy(data); err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	raw, _ := DecodeRaw(data)
	json.Unmarshal(raw, &m)
	if m["reference_engine_version"] != "b9999" || m["provenance"] == nil {
		t.Fatalf("missing provenance: %v", m)
	}
}

func TestPrivacyRejectsPaths(t *testing.T) {
	if err := checkMeta(`{"provenance":{"cpu_model":"/home/bob/x"}}`, "p", "", ""); err == nil {
		t.Fatal("path accepted")
	}
	if err := checkMeta(`{"provenance":{"cpu_model":"Ryzen on mybox"}}`, "p", "mybox", ""); err == nil {
		t.Fatal("hostname accepted")
	}
	if err := checkMeta(`{"base_model":{"hf_repo":"Qwen/Qwen3-0.6B"}}`, "p", "box", "bob"); err != nil {
		t.Fatal(err)
	}
	if err := checkMeta(`{"base_model":{"hf_repo":"/mnt/models/q"}}`, "p", "", ""); err == nil {
		t.Fatal("local hf_repo accepted")
	}
	if err := checkMeta(`{"provenance":{"cpu_model":"CONTOSO\\alice"}}`, "p", "", ""); err == nil {
		t.Fatal("DOMAIN\\user accepted")
	}
	if err := checkMeta(`{"provenance":{"cpu_model":"alice-pc"}}`, "p", "", `CONTOSO\alice`); err == nil {
		t.Fatal("bare Windows login name accepted")
	}
	if err := checkMeta(`{"provenance":{"cpu_model":"Qwen3 on CPU"}}`, "p", "", ""); err != nil {
		t.Fatalf("plain model name rejected: %v", err)
	}
}

func TestPreflight(t *testing.T) {
	big := Need{Kind: KindBase, ModelGB: 140, DownloadGB: 0} // ~70B params
	small := Need{Kind: KindBase, ModelGB: 1.2}              // 0.6B
	for _, tc := range []struct {
		name string
		r    Resources
		n    Need
		path string
	}{
		{"cpu fits", Resources{FreeRAMGB: 32, FreeDiskGB: 50}, small, PathCPU},
		{"gpu when ram small", Resources{FreeRAMGB: 16, FreeVRAMGB: []float64{70, 70, 70, 70}, FreeDiskGB: 500}, big, PathGPU},
		{"offload", Resources{FreeRAMGB: 16, FreeDiskGB: 2000}, Need{Kind: KindBase, ModelGB: 140, AllowOffload: true}, PathOffload},
		{"explicit offload beats a CPU fit", Resources{FreeRAMGB: 200, FreeDiskGB: 2000}, Need{Kind: KindBase, ModelGB: 60, Device: "offload"}, PathOffload},
		{"refuse", Resources{FreeRAMGB: 16, FreeDiskGB: 2000}, big, PathNone},
		{"disk refuse", Resources{FreeRAMGB: 64, FreeDiskGB: 0.1}, small, PathNone},
		{"force cuda no gpu", Resources{FreeRAMGB: 64, FreeDiskGB: 50}, Need{Kind: KindBase, ModelGB: 1.2, Device: "cuda"}, PathNone},
		{"force cpu", Resources{FreeRAMGB: 64, FreeVRAMGB: []float64{80}, FreeDiskGB: 50}, Need{Kind: KindBase, ModelGB: 1.2, Device: "cpu"}, PathCPU},
		{"unknown device is refused", Resources{FreeRAMGB: 64, FreeDiskGB: 50}, Need{Kind: KindBase, ModelGB: 1.2, Device: "tpu"}, PathNone},
		{"file cpu", Resources{FreeRAMGB: 8, FreeDiskGB: 10}, Need{Kind: KindFile, ModelGB: 4, Device: "cuda"}, PathCPU},
		{"file no ram", Resources{FreeRAMGB: 3, FreeVRAMGB: []float64{80}, FreeDiskGB: 10}, Need{Kind: KindFile, ModelGB: 4}, PathNone},
		{"unknown resources", Resources{FreeRAMGB: -1, FreeDiskGB: -1}, small, PathCPU},
	} {
		p := Preflight(tc.r, tc.n)
		if p.Path != tc.path {
			t.Errorf("%s: path %s (%s) want %s", tc.name, p.Path, p.Refusal, tc.path)
		}
		if p.Path != PathNone && p.Minutes <= 0 {
			t.Errorf("%s: no estimate", tc.name)
		}
	}
	g := Preflight(Resources{FreeRAMGB: 16, FreeVRAMGB: []float64{80}, FreeDiskGB: 500}, Need{Kind: KindBase, ModelGB: 60})
	if g.Path != PathGPU || g.Device != "cuda" || !strings.Contains(g.Describe(), "device=cuda") {
		t.Fatalf("%+v", g)
	}
}

func TestPreflightDtype(t *testing.T) {
	big := Need{Kind: KindBase, ModelGB: 60}    // 30B: fp32 needs ~134 GB RAM, bf16 ~71 GB
	small := Need{Kind: KindBase, ModelGB: 1.2} // 0.6B: fp32 ~4.6 GB VRAM, bf16 ~3.4 GB
	for _, tc := range []struct {
		name, wantPath, wantDtype, wantRefusal string
		r                                      Resources
		n                                      Need
	}{
		{"default keeps fp32 on cpu", PathCPU, "float32", "", Resources{FreeRAMGB: 200, FreeDiskGB: 500}, big},
		{"bf16 fits cpu when fp32 does not", PathCPU, "bfloat16", "", Resources{FreeRAMGB: 90, FreeDiskGB: 500}, Need{Kind: KindBase, ModelGB: 60, Dtype: "bfloat16"}},
		{"bf16 does not clear a cuda refusal", PathNone, "bfloat16", "VRAM", Resources{FreeRAMGB: 90, FreeDiskGB: 500}, Need{Kind: KindBase, ModelGB: 60, Device: "cuda", Dtype: "bfloat16"}},
		{"bf16 does not clear the disk refusal", PathNone, "bfloat16", "free disk", Resources{FreeRAMGB: 90, FreeDiskGB: 0.1}, Need{Kind: KindBase, ModelGB: 60, Dtype: "bfloat16"}},
		{"default gpu stays bf16", PathGPU, "bfloat16", "", Resources{FreeRAMGB: 3, FreeVRAMGB: []float64{4}, FreeDiskGB: 50}, small},
		{"explicit fp32 is not silently bf16", PathNone, "float32", "", Resources{FreeRAMGB: 3, FreeVRAMGB: []float64{4}, FreeDiskGB: 50}, Need{Kind: KindBase, ModelGB: 1.2, Dtype: "float32"}},
		{"explicit fp32 fits with more vram", PathGPU, "float32", "", Resources{FreeRAMGB: 3, FreeVRAMGB: []float64{8}, FreeDiskGB: 50}, Need{Kind: KindBase, ModelGB: 1.2, Device: "cuda", Dtype: "float32"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := Preflight(tc.r, tc.n)
			if p.Path != tc.wantPath || p.Dtype != tc.wantDtype {
				t.Fatalf("path=%s dtype=%s, want %s/%s (%s)", p.Path, p.Dtype, tc.wantPath, tc.wantDtype, p.Refusal)
			}
			if tc.wantRefusal != "" && !strings.Contains(p.Refusal, tc.wantRefusal) {
				t.Errorf("refusal %q does not mention %q", p.Refusal, tc.wantRefusal)
			}
			if tc.wantPath == PathCPU && tc.n.Dtype == "bfloat16" && p.NeedRAM >= 134 {
				t.Errorf("bf16 CPU plan still budgets fp32 RAM: %.1f", p.NeedRAM)
			}
		})
	}
}

func TestPreflightOffloadDtype(t *testing.T) {
	r := Resources{FreeRAMGB: 16, FreeDiskGB: 500}
	p := Preflight(r, Need{Kind: KindBase, ModelGB: 60, AllowOffload: true}) // 30B: no RAM fit, offload
	if p.Path != PathOffload || p.Dtype != "float32" {
		t.Fatalf("default offload path=%s dtype=%s (%s), want offload/float32", p.Path, p.Dtype, p.Refusal)
	}
	if !strings.Contains(strings.Join(p.Notes, " "), "float32 weights") {
		t.Errorf("note does not name the offload dtype: %v", p.Notes)
	}
	p16 := Preflight(r, Need{Kind: KindBase, ModelGB: 60, AllowOffload: true, Dtype: "bfloat16"})
	if p16.Path != PathOffload || p16.Dtype != "bfloat16" {
		t.Fatalf("explicit bf16 offload path=%s dtype=%s (%s), want offload/bfloat16", p16.Path, p16.Dtype, p16.Refusal)
	}
	if p16.NeedDisk >= p.NeedDisk {
		t.Errorf("bf16 offload disk %.1f not smaller than fp32 %.1f", p16.NeedDisk, p.NeedDisk)
	}
}

func TestUVCommandAndInstall(t *testing.T) {
	bb := BaseBuild{UV: "/c/uv", Source: "/src/refpacks", Model: "/m/dir", Revision: strings.Repeat("a", 40), Slug: "q", Out: "/o/q@1.json.zst",
		Device: "cpu", Dtype: "float32", Threads: 8}
	got := strings.Join(bb.Command(), " ")
	for _, w := range []string{"/c/uv run --no-project --with /src/refpacks", "--with torch==", "--extra-index-url " + TorchCPUIndex,
		"python -m refpacks build --model /m/dir --slug q --out /o/q@1.json.zst --device cpu --dtype float32 --threads 8", "--revision " + strings.Repeat("a", 40)} {
		if !strings.Contains(got, w) {
			t.Errorf("missing %q in %s", w, got)
		}
	}
	bb.Device, bb.Dtype, bb.OffloadDir = "cuda", "bfloat16", "/off"
	got = strings.Join(bb.Command(), " ")
	if strings.Contains(got, "extra-index-url") || !strings.Contains(got, "--offload-dir /off") || !strings.Contains(got, "--device cuda") {
		t.Errorf("cuda cmd %s", got)
	}
	bb.NoChat = true
	if got = strings.Join(bb.Command(), " "); !strings.Contains(got, "--no-chat") {
		t.Errorf("no-chat cmd %s", got)
	}
	if RevisionFromPath("/h/hub/models--a--b/snapshots/"+strings.Repeat("c", 40)) != strings.Repeat("c", 40) {
		t.Error("revision from path")
	}

	// A local checkout is editable, so uv cannot keep a stale cached wheel.
	srcDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(srcDir, "pyproject.toml"), []byte("[project]\nname='refpacks'\nversion='0.1.0'\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	bb.Source = srcDir
	if got := strings.Join(bb.Command(), " "); !strings.Contains(got, "--with-editable "+srcDir) {
		t.Errorf("local checkout not editable: %s", got)
	}

	// EnsureUV: download, verify, extract
	var buf strings.Builder
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	body := "#!/bin/sh\necho uv\n"
	tw.WriteHeader(&tar.Header{Name: "uv-x86_64/uv", Mode: 0o755, Size: int64(len(body)), Typeflag: tar.TypeReg})
	tw.Write([]byte(body))
	tw.Close()
	gz.Close()
	arch := []byte(buf.String())
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write(arch) }))
	defer srv.Close()
	spec := UVSpec{Version: "1", Assets: []UVAsset{{Platform: "linux-amd64", Archive: "tar.gz", URL: srv.URL + "/uv.tar.gz"}}}
	dir := t.TempDir()
	if _, err := EnsureUV(context.Background(), spec, dir, "linux-amd64", "", nil); err == nil || !strings.Contains(err.Error(), "no pinned sha256") {
		t.Fatalf("unpinned must be refused: %v", err)
	}
	if _, err := EnsureUV(context.Background(), spec, dir, "linux-amd64", strings.Repeat("0", 64), nil); err == nil || !strings.Contains(err.Error(), "mismatch") {
		t.Fatalf("bad sha must be refused: %v", err)
	}
	exe, err := EnsureUV(context.Background(), spec, dir, "linux-amd64", SHA256Hex(arch), nil)
	if err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(exe); string(b) != body {
		t.Fatalf("uv content %q", b)
	}
	srv.Close() // second call is served from the cache
	if _, err := EnsureUV(context.Background(), spec, dir, "linux-amd64", SHA256Hex(arch), nil); err != nil {
		t.Fatal(err)
	}
}

func TestWeightHashesOnlyShards(t *testing.T) {
	dir := t.TempDir()
	for name, body := range map[string]string{
		"model-00001-of-00001.safetensors": "weights",
		"mtp.safetensors":                  "mtp",
		"model.safetensors.index.json":     "{}",
		"config.json":                      "{}",
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	got, err := WeightHashes(context.Background(), dir, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got["model-00001-of-00001.safetensors"] == "" || got["mtp.safetensors"] == "" {
		t.Fatalf("weights %v", got)
	}
	if _, ok := got["model.safetensors.index.json"]; ok {
		t.Fatal("index.json is metadata, not an official LFS weight file")
	}
}

func TestDefaultUVAssetsPinned(t *testing.T) {
	for _, a := range DefaultUV.Assets {
		if len(a.SHA256) != 64 || strings.Trim(a.SHA256, "0123456789abcdef") != "" {
			t.Errorf("%s: sha256 %q is not a pinned lowercase digest", a.Platform, a.SHA256)
		}
		if !strings.Contains(a.URL, "/"+DefaultUV.Version+"/") {
			t.Errorf("%s: URL %q does not point at version %s", a.Platform, a.URL, DefaultUV.Version)
		}
	}
}

func TestUploadContract(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir()) // isolate the real per-install key
	var gotCT, gotInst, gotPath, gotPub, gotSig string
	var gotBody []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotCT, gotInst, gotPath = r.Header.Get("Content-Type"), r.Header.Get("X-Inferometer-Install"), r.Method+" "+r.URL.Path
		gotPub, gotSig = r.Header.Get(schema.HeaderPubkey), r.Header.Get(schema.HeaderSignature)
		gotBody, _ = io.ReadAll(r.Body)
		w.WriteHeader(201)
		w.Write([]byte(`{"candidate_id":"c1","status":"candidate","consensus":{"n_agreeing":1,"needed":3}}`))
	}))
	defer srv.Close()
	r, err := Upload(context.Background(), nil, srv.URL+"/", "inst-1", []byte("PACKBYTES"))
	if err != nil {
		t.Fatal(err)
	}
	if gotPath != "POST /v1/refpacks" || gotCT != "application/zstd" || gotInst != "inst-1" || string(gotBody) != "PACKBYTES" {
		t.Fatalf("%s %s %s %q", gotPath, gotCT, gotInst, gotBody)
	}
	// The install key signs the exact pack bytes; the server uses this key for consensus identity.
	pk, err := base64.StdEncoding.DecodeString(gotPub)
	if err != nil || len(pk) != ed25519.PublicKeySize {
		t.Fatalf("bad pubkey %q: %v", gotPub, err)
	}
	sig, err := base64.StdEncoding.DecodeString(gotSig)
	if err != nil || !ed25519.Verify(ed25519.PublicKey(pk), schema.RefpackSigningMessage([]byte("PACKBYTES")), sig) {
		t.Fatalf("bad signature %q: %v", gotSig, err)
	}
	if r.CandidateID != "c1" || r.Status != "candidate" || r.Consensus.NAgreeing != 1 || r.Consensus.Needed != 3 {
		t.Fatalf("%+v", r)
	}
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(422); w.Write([]byte(`{"error":"no"}`)) }))
	defer bad.Close()
	if _, err := Upload(context.Background(), nil, bad.URL, "i", []byte("x")); err == nil || !strings.Contains(err.Error(), "422") {
		t.Fatalf("err %v", err)
	}
	if _, err := Upload(context.Background(), nil, "", "i", []byte("x")); err == nil {
		t.Fatal("empty server")
	}
}

func TestAnnotateBase(t *testing.T) {
	in := `{"format_version":1,"pack":"q@1","base_model":{"slug":"q","hf_repo":"/home/u/models/q","hf_revision":"x"},"tokenizer_id":"/home/u/models/q","prompts":[]}`
	z, _ := zstdBytes([]byte(in))
	out, err := AnnotateBase(z, "", strings.Repeat("d", 40), map[string]string{"a.safetensors": "ff"}, Provenance{Threads: 2})
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := DecodeRaw(out)
	s := string(raw)
	if strings.Contains(s, "/home/u") || !strings.Contains(s, strings.Repeat("d", 40)) || !strings.Contains(s, "weight_sha256") || !strings.Contains(s, "weight_files") {
		t.Fatalf("%s", s)
	}
}

func TestRefpacksDirAndFindUp(t *testing.T) {
	root := t.TempDir()
	pkg := filepath.Join(root, "refpacks")
	if err := os.MkdirAll(pkg, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkg, "pyproject.toml"), []byte("[project]\nname='refpacks'\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := refpacksDir(pkg); got == "" || !filepath.IsAbs(got) {
		t.Fatalf("refpacksDir(%q) = %q", pkg, got)
	}
	if got := refpacksDir(filepath.Join(root, "missing")); got != "" {
		t.Fatalf("missing refpacks dir accepted: %q", got)
	}
	nested := filepath.Join(root, "client", "internal", "refpack")
	if err := os.MkdirAll(nested, 0o755); err != nil {
		t.Fatal(err)
	}
	got := findUp(nested, func(dir string) bool { return refpacksDir(filepath.Join(dir, "refpacks")) != "" })
	if got != root {
		t.Fatalf("findUp = %q, want %q", got, root)
	}
}

func TestSourceFromCallerRejectsRelativePath(t *testing.T) {
	old, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	os.MkdirAll(filepath.Join(dir, "refpacks"), 0o755)
	if err := os.WriteFile(filepath.Join(dir, "refpacks", "pyproject.toml"), []byte("[project]\nname='refpacks'\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(dir); err != nil {
		t.Fatal(err)
	}
	defer os.Chdir(old)
	// A -trimpath Caller gives a module-relative path; resolving it against cwd would run this ./refpacks.
	if got := sourceFromCaller("client/internal/refpack/uv.go"); got != "" {
		t.Fatalf("relative Caller path selected %q", got)
	}
}

func TestFindUpStopsAtRepoRoot(t *testing.T) {
	parent := t.TempDir()
	root := filepath.Join(parent, "repo")
	nested := filepath.Join(root, "a", "b")
	if err := os.MkdirAll(nested, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	// A refpacks package above the repo root must not be picked up.
	if err := os.MkdirAll(filepath.Join(parent, "refpacks"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(parent, "refpacks", "pyproject.toml"), []byte("[project]\nname='refpacks'\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got := findUp(nested, func(dir string) bool { return refpacksDir(filepath.Join(dir, "refpacks")) != "" })
	if got != "" {
		t.Fatalf("findUp climbed past the repo root to %q", got)
	}
}

// DefaultSource still finds the checked-out refpacks package in a dev build (the source path is used for
// `go run`, where the executable lives in a temporary build directory).
func TestDefaultSourceFindsRepo(t *testing.T) {
	old, had := os.LookupEnv("INFEROMETER_REFPACKS_SRC")
	os.Unsetenv("INFEROMETER_REFPACKS_SRC")
	defer func() {
		if had {
			os.Setenv("INFEROMETER_REFPACKS_SRC", old)
		}
	}()
	got := DefaultSource()
	if got == "" || refpacksDir(got) == "" {
		t.Fatalf("DefaultSource did not find refpacks (got %q)", got)
	}
}

func TestBuildFileViaFakeLlama(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip()
	}
	bin := filepath.Join(t.TempDir(), "fakellama")
	if b, err := exec.Command("go", "build", "-o", bin, "./testdata/fakellama").CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, b)
	}
	fix, _ := filepath.Abs("testdata/completion_llamacpp_unverified.json")
	argslog := filepath.Join(t.TempDir(), "args")
	e := &manifest.Engine{ID: ReferenceEngineID, Engine: "llama.cpp", Backend: "cpu", Install: manifest.Install{Kind: manifest.KindSystem, Pin: "b1"},
		Launch: "{exe} --port {port} --fixture " + fix + " --argslog " + argslog + " -m {model} -c {ctx}", Ready: manifest.Ready{TimeoutS: 30}, Formats: []string{"gguf"}}
	sess := &orchestrator.Session{Installer: &orchestrator.Installer{SystemBin: map[string]string{e.ID: bin}}, Model: "m.gguf", Ctx: 2048,
		ReadyInterval: 20 * time.Millisecond, StopGrace: time.Second}
	hw := schema.Hardware{}
	hw.CPU.Model = "Test CPU"
	p, err := BuildFileViaEngine(context.Background(), sess, e, FileOptions{Slug: "m", FileSHA256: strings.Repeat("1", 64), Prov: ProvenanceFrom(hw, 3, "v0", "cpu")}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Prompts) != 24 || p.ReferenceEngineVersion != "b1" {
		t.Fatalf("%d %s", len(p.Prompts), p.ReferenceEngineVersion)
	}
	args, _ := os.ReadFile(argslog)
	for _, w := range []string{"-ngl 0"[0:3], "--threads", "3", "--temp"} {
		if !strings.Contains(string(args), w) {
			t.Errorf("launch args miss %q: %s", w, args)
		}
	}
}
