package orchestrator

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/klauspost/compress/zstd"

	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/schema"
)

var modelBytes = bytes.Repeat([]byte("GGUF-test-bytes."), 1<<12)

func writeModel(t *testing.T) (path, sha string) {
	t.Helper()
	path = filepath.Join(t.TempDir(), "My-Model-Q4_K_M.gguf")
	if err := os.WriteFile(path, modelBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	h := sha256.Sum256(modelBytes)
	return path, hex.EncodeToString(h[:])
}

// ollamaFake is an httptest stand-in for the parts of the Ollama API the import uses.
type ollamaFake struct {
	mu        sync.Mutex
	ops       []string
	haveBlob  bool
	haveModel string
	uploadSt  int    // 0 = 201
	createSt  int    // 0 = 200
	createErr string // streamed {"error":...}
	deleteSt  int
	uploaded  int
	createReq map[string]any
}

func (f *ollamaFake) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/tags", func(w http.ResponseWriter, r *http.Request) {
		f.rec(r)
		if f.haveModel != "" {
			json.NewEncoder(w).Encode(map[string]any{"models": []map[string]string{{"name": f.haveModel + ":latest"}}})
			return
		}
		w.Write([]byte(`{"models":[{"name":"someone-elses:latest"}]}`))
	})
	mux.HandleFunc("/api/blobs/", func(w http.ResponseWriter, r *http.Request) {
		f.rec(r)
		switch r.Method {
		case http.MethodHead:
			if !f.haveBlob {
				w.WriteHeader(404)
			}
		case http.MethodPost:
			n, _ := io.Copy(io.Discard, r.Body)
			f.mu.Lock()
			f.uploaded = int(n)
			f.mu.Unlock()
			if f.uploadSt != 0 {
				http.Error(w, `{"error":"digest did not match"}`, f.uploadSt)
				return
			}
			w.WriteHeader(201)
		}
	})
	mux.HandleFunc("/api/create", func(w http.ResponseWriter, r *http.Request) {
		f.rec(r)
		var req map[string]any
		json.NewDecoder(r.Body).Decode(&req)
		f.mu.Lock()
		f.createReq = req
		f.mu.Unlock()
		if f.createSt != 0 {
			http.Error(w, `{"error":"model name invalid"}`, f.createSt)
			return
		}
		w.Write([]byte("{\"status\":\"parsing GGUF\"}\n"))
		if f.createErr != "" {
			json.NewEncoder(w).Encode(map[string]string{"error": f.createErr})
			return
		}
		w.Write([]byte("{\"status\":\"writing manifest\"}\n{\"status\":\"success\"}\n"))
	})
	mux.HandleFunc("/api/delete", func(w http.ResponseWriter, r *http.Request) {
		f.rec(r)
		var req map[string]string
		json.NewDecoder(r.Body).Decode(&req)
		f.mu.Lock()
		f.ops = append(f.ops, "deleted "+req["model"])
		f.mu.Unlock()
		if f.deleteSt != 0 {
			http.Error(w, `{"error":"boom"}`, f.deleteSt)
		}
	})
	return mux
}

func (f *ollamaFake) rec(r *http.Request) {
	f.mu.Lock()
	f.ops = append(f.ops, r.Method+" "+strings.SplitN(r.URL.Path, "sha256:", 2)[0])
	f.mu.Unlock()
}

func TestOllamaImportAPI(t *testing.T) {
	path, sha := writeModel(t)
	name := "inferometer-" + sha[:12]
	tests := []struct {
		name      string
		fake      *ollamaFake
		wantErr   string
		wantOps   string
		wantClean bool // a Cleanup func is returned
		wantUp    int
	}{
		{name: "upload then create", fake: &ollamaFake{}, wantOps: "GET /api/tags|HEAD /api/blobs/|POST /api/blobs/|POST /api/create", wantClean: true, wantUp: len(modelBytes)},
		{name: "blob exists skips upload", fake: &ollamaFake{haveBlob: true}, wantOps: "GET /api/tags|HEAD /api/blobs/|POST /api/create", wantClean: true},
		{name: "model already there is reused, never deleted", fake: &ollamaFake{haveModel: name}, wantOps: "GET /api/tags"},
		{name: "upload rejected", fake: &ollamaFake{uploadSt: 400}, wantErr: "upload rejected: 400 Bad Request: digest did not match"},
		{name: "create error line", fake: &ollamaFake{haveBlob: true, createErr: "unknown model architecture: 'foo'"}, wantErr: "unknown model architecture: 'foo'"},
		{name: "create http error", fake: &ollamaFake{haveBlob: true, createSt: 500}, wantErr: "import rejected: 500 Internal Server Error: model name invalid"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f := tc.fake
			srv := httptest.NewServer(f.handler())
			defer srv.Close()
			s := &Session{Model: path, Ctx: 8192}
			res, err := s.ollamaImport(context.Background(), srv.URL)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("err = %v, want %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if res.Model != name {
				t.Fatalf("model %q, want %q", res.Model, name)
			}
			if got := strings.Join(f.ops, "|"); got != tc.wantOps {
				t.Fatalf("ops %s, want %s", got, tc.wantOps)
			}
			if f.uploaded != tc.wantUp {
				t.Fatalf("uploaded %d bytes, want %d", f.uploaded, tc.wantUp)
			}
			if (res.Cleanup != nil) != tc.wantClean {
				t.Fatalf("cleanup present = %v, want %v", res.Cleanup != nil, tc.wantClean)
			}
			if tc.wantClean {
				files := f.createReq["files"].(map[string]any)
				if files["My-Model-Q4_K_M.gguf"] != "sha256:"+sha {
					t.Fatalf("create files %v", files)
				}
				if f.createReq["model"] != name || f.createReq["parameters"].(map[string]any)["num_ctx"] != float64(8192) {
					t.Fatalf("create request %v", f.createReq)
				}
				if err := res.Cleanup(context.Background()); err != nil {
					t.Fatal(err)
				}
				if f.ops[len(f.ops)-1] != "deleted "+name {
					t.Fatalf("no delete: %v", f.ops)
				}
			}
		})
	}
}

func TestOllamaImportCancelledWhileHashing(t *testing.T) {
	path, _ := writeModel(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := (&Session{Model: path}).ollamaImport(ctx, "http://127.0.0.1:1"); err == nil {
		t.Fatal("want an error")
	}
}

func ollamaEngine(fakeArgs string) *manifest.Engine {
	return &manifest.Engine{ID: "ollama-fake", Engine: "ollama", Install: manifest.Install{Kind: manifest.KindSystem},
		Launch: "{exe} --port {port} --model {model} --ctx {ctx} --ollama " + fakeArgs,
		Env:    map[string]string{"OLLAMA_HOST": "127.0.0.1:{port}", "OLLAMA_MODELS": "{store}", "OLLAMA_CONTEXT_LENGTH": "{ctx}"},
		Setup:  &manifest.Setup{Kind: manifest.SetupOllamaImport}, Ready: manifest.Ready{HTTPGet: "/api/version", TimeoutS: 20}}
}

func TestSessionOllamaImport(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("unix process group test")
	}
	bin := buildFake(t)
	path, sha := writeModel(t)
	name := "inferometer-" + sha[:12]
	tests := []struct {
		name      string
		args      string
		kind      string // overrides setup kind
		wantClass string
		wantLog   string
		wantOps   string // tail of the engine-side operation log
	}{
		{name: "imports, benchmarks the derived name, deletes it", wantOps: "POST /api/create|DELETE /api/delete"},
		{name: "existing model is reused and not deleted", args: "--have-model " + name, wantOps: "GET /api/tags"},
		{name: "unsupported architecture text", args: "--create-error 'unknown model architecture: qwen99'", wantClass: schema.FailUnsupportedModel,
			wantLog: "unknown model architecture: qwen99", wantOps: "POST /api/create"},
		{name: "plain import failure is load_failed", args: "--create-error 'invalid GGUF header'", wantClass: schema.FailLoad,
			wantLog: "invalid GGUF header", wantOps: "POST /api/create"},
		{name: "unknown setup kind", kind: "mystery", wantClass: schema.FailInstall, wantLog: "mystery"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			oplog := filepath.Join(t.TempDir(), "ops")
			e := ollamaEngine(tc.args + " --oplog " + oplog)
			if tc.kind != "" {
				e.Setup.Kind = tc.kind
			}
			cache := t.TempDir()
			s := &Session{Installer: &Installer{CacheDir: cache, SystemBin: map[string]string{e.ID: bin}}, Model: path, Ctx: 4096,
				ReadyInterval: 20 * time.Millisecond, StopGrace: time.Second}
			var got Launched
			var env map[string]string
			called := false
			f, err := s.Run(context.Background(), e, Variant{}, func(ctx context.Context, l Launched) error {
				called, got = true, l
				resp, err := http.Get(l.Endpoint + "/debug/env")
				if err != nil {
					return err
				}
				defer resp.Body.Close()
				return json.NewDecoder(resp.Body).Decode(&env)
			})
			if err != nil {
				t.Fatal(err)
			}
			if tc.wantClass != "" {
				if f == nil || f.Class != tc.wantClass || called || !strings.Contains(f.LogTail, tc.wantLog) {
					t.Fatalf("want %s with %q, got %+v called=%v", tc.wantClass, tc.wantLog, f, called)
				}
			} else {
				if f != nil || !called {
					t.Fatalf("unexpected failure %+v called=%v", f, called)
				}
				if got.Model != name {
					t.Fatalf("benchmark model %q, want %q", got.Model, name)
				}
				store, _ := s.Installer.StoreDir(e)
				if !strings.HasSuffix(env["OLLAMA_HOST"], strings.TrimPrefix(got.Endpoint, "http://")) || env["OLLAMA_MODELS"] != store ||
					env["OLLAMA_CONTEXT_LENGTH"] != "4096" {
					t.Fatalf("engine env %v (store %s, endpoint %s)", env, store, got.Endpoint)
				}
				if strings.Contains(strings.Join(got.Argv, " "), store) {
					t.Fatalf("env must not leak into argv: %q", got.Argv)
				}
			}
			if tc.wantOps != "" {
				b, _ := os.ReadFile(oplog)
				ops := strings.Split(strings.TrimSpace(string(b)), "\n")
				want := strings.Split(tc.wantOps, "|")
				if len(ops) < len(want) || strings.Join(ops[len(ops)-len(want):], "|") != tc.wantOps {
					t.Fatalf("ops %q, want tail %q", ops, want)
				}
			}
		})
	}
}

func TestBuildEnvAndDockerFlags(t *testing.T) {
	e := &manifest.Engine{ID: "o", Install: manifest.Install{Kind: manifest.KindSystem}, Launch: "{exe} serve",
		Env: map[string]string{"B": "{ctx}", "A": "127.0.0.1:{port}", "S": "{store}"}}
	p := LaunchParams{Port: 99, Ctx: 8192, Store: "/s"}
	if got := strings.Join(BuildEnv(&Installed{Engine: e, Exe: "ollama"}, p), "|"); got != "A=127.0.0.1:99|B=8192|S=/s" {
		t.Fatal(got)
	}
	if BuildEnv(&Installed{Engine: &manifest.Engine{}}, p) != nil {
		t.Fatal("no env expected")
	}
	e.Install = manifest.Install{Kind: manifest.KindDocker}
	argv, err := BuildCommand(&Installed{Engine: e, Image: "img"}, LaunchParams{Model: "/m/x.gguf", Port: 99, Ctx: 8192})
	if err != nil {
		t.Fatal(err)
	}
	if j := strings.Join(argv, " "); !strings.Contains(j, "-e A=127.0.0.1:99 -e B=8192") {
		t.Fatalf("docker env flags missing: %s", j)
	}
}

func TestExtractTarZst(t *testing.T) {
	var tb bytes.Buffer
	tw := tar.NewWriter(&tb)
	for _, h := range []tar.Header{{Name: "bin/", Typeflag: tar.TypeDir, Mode: 0o755}, {Name: "bin/ollama", Typeflag: tar.TypeReg, Mode: 0o755, Size: 3}} {
		tw.WriteHeader(&h)
		if h.Typeflag == tar.TypeReg {
			tw.Write([]byte("elf"))
		}
	}
	tw.Close()
	var zb bytes.Buffer
	zw, _ := zstd.NewWriter(&zb)
	zw.Write(tb.Bytes())
	zw.Close()
	arch := filepath.Join(t.TempDir(), "o.tar.zst")
	os.WriteFile(arch, zb.Bytes(), 0o644)
	root := t.TempDir()
	if err := ExtractTarZst(arch, root); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(filepath.Join(root, "bin", "ollama")); string(b) != "elf" {
		t.Fatalf("got %q", b)
	}
	bad := filepath.Join(t.TempDir(), "bad.tar.zst")
	os.WriteFile(bad, []byte("not zstd"), 0o644)
	if err := ExtractTarZst(bad, t.TempDir()); err == nil {
		t.Fatal("want error")
	}
}
