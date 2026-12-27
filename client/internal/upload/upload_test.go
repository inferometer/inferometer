package upload

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/install"
	"github.com/inferometer/inferometer/schema"
)

func goldenRun(t *testing.T) *schema.Run {
	t.Helper()
	f, err := os.Open("../../../schema/testdata/run_v1.json")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	run, err := schema.DecodeAndValidate(f)
	if err != nil {
		t.Fatal(err)
	}
	return run
}

func tmpConfig(t *testing.T) {
	d := t.TempDir()
	old := install.ConfigDir
	install.ConfigDir = func() (string, error) { return d, nil }
	t.Cleanup(func() { install.ConfigDir = old })
}

func newClient(srv string) *Client {
	return &Client{Server: srv, Sleep: func(time.Duration) {}, Scrub: ScrubOptions{Hostname: "mybox", Username: "alice"}}
}

func TestScrub(t *testing.T) {
	run := goldenRun(t)
	run.Engine.LaunchCmdRaw = "llama-server -m /home/alice/models/q.gguf --host mybox --api-key sk-abcdefghijklmnop1234 --url http://192.168.1.9:8080/v1 C:\\Users\\alice\\x.bin"
	run.Hardware.DetectionWarnings = []string{"read /sys/class/drm/card0 failed on MYBOX", "user alice_home"}
	run.Model.Evidence.HFRepo = "unsloth/Qwen3"
	out, n, err := Scrub(run, ScrubOptions{Hostname: "mybox", Username: "alice", Secrets: []string{"supersecretkey"}})
	if err != nil || n == 0 {
		t.Fatal(n, err)
	}
	b, _ := json.Marshal(out)
	s := string(b)
	for _, bad := range []string{"/home/", "alice", "mybox", "MYBOX", "sk-abc", "192.168.1.9", "C:\\\\Users", "/sys/class"} {
		if strings.Contains(s, bad) {
			t.Errorf("scrubbed doc still contains %q: %s", bad, out.Engine.LaunchCmdRaw)
		}
	}
	if !strings.Contains(out.Engine.LaunchCmdRaw, "q.gguf") || !strings.Contains(s, "unsloth/Qwen3") {
		t.Errorf("over-scrubbed: %s", out.Engine.LaunchCmdRaw)
	}
	if run.Engine.LaunchCmdRaw == out.Engine.LaunchCmdRaw {
		t.Error("input mutated or nothing changed")
	}
	if err := out.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestScrubKeepsCatalogFacts(t *testing.T) {
	run := goldenRun(t)
	run.Hardware.OS.Name = "Bazzite"
	run.Hardware.OS.Version = "40"
	run.Hardware.GPUs[0].Name = "AMD Radeon RX 7900 XTX (Bazzite)"
	run.Engine.Name = "RustingStrata"
	run.Engine.SourceURL = "https://github.com/Bazzite/RustingStrata"
	run.Model.UserConfirmed.BaseModel = "bazzite-qwen3.6-35b-a3b"
	run.Model.Evidence.ServedIDs = []string{"Bazzite-Qwen3.6-35B-A3B-Q4_K_M.gguf"}
	run.Model.Evidence.GGUF.Name = "Bazzite-Qwen3.6-35B-A3B"
	run.Model.Evidence.GGUF.Basename = "Bazzite-Qwen3.6"
	run.Failure = &schema.Failure{Class: schema.FailCrash,
		LogTail: "Bazzite: failed to open /home/bazzite/models/x.gguf for user bazzite (host Bazzite)"}
	run.Hardware.DetectionWarnings = []string{"sensor read failed on Bazzite for bazzite: /home/bazzite/sys"}

	out, n, err := Scrub(run, ScrubOptions{Hostname: "Bazzite", Username: "bazzite"})
	if err != nil || n == 0 {
		t.Fatal(n, err)
	}
	// Catalog facts survive, including a hostname that equals the distro name.
	for _, got := range []struct{ name, want, val string }{
		{"os.name", "Bazzite", out.Hardware.OS.Name},
		{"os.version", "40", out.Hardware.OS.Version},
		{"gpu.name", "AMD Radeon RX 7900 XTX (Bazzite)", out.Hardware.GPUs[0].Name},
		{"engine.name", "RustingStrata", out.Engine.Name},
		{"engine.source_url", "https://github.com/Bazzite/RustingStrata", out.Engine.SourceURL},
		{"model.base_model", "bazzite-qwen3.6-35b-a3b", out.Model.UserConfirmed.BaseModel},
		{"model.served_id", "Bazzite-Qwen3.6-35B-A3B-Q4_K_M.gguf", out.Model.Evidence.ServedIDs[0]},
		{"model.gguf.name", "Bazzite-Qwen3.6-35B-A3B", out.Model.Evidence.GGUF.Name},
	} {
		if got.val != got.want {
			t.Errorf("%s = %q, want %q", got.name, got.val, got.want)
		}
	}
	// Free text is still scrubbed: hostname, username and paths.
	log := out.Failure.LogTail
	for _, bad := range []string{"Bazzite", "bazzite", "/home/"} {
		if strings.Contains(log, bad) {
			t.Errorf("log tail still contains %q: %s", bad, log)
		}
	}
	warn := strings.Join(out.Hardware.DetectionWarnings, "\n")
	for _, bad := range []string{"Bazzite", "bazzite", "/home/"} {
		if strings.Contains(warn, bad) {
			t.Errorf("warning still contains %q: %s", bad, warn)
		}
	}
}

// Every field that used to leak a path, an address or a key (CS-1, CS-2, C1).
func TestScrubCoversEveryLeakSeenInPublicRuns(t *testing.T) {
	run := goldenRun(t)
	run.Model.Evidence.ServedIDs = []string{"/home/alice/models/x.gguf", "unsloth/Qwen3-8B"}
	run.Model.Evidence.Raw = map[string]any{"model_path": `C:\Users\alice\x.gguf`, "nested": map[string]any{"api_key": "hunter2"}}
	run.Model.UserConfirmed.BaseModel = `D:\models\alice\qwen3-8b.gguf`
	run.Engine.LaunchCmdRaw = "srv --api-key sk-test-123 --hf-token hunter2 --host 100.64.1.2"
	run.Engine.FlagsExtra = map[string]any{"log-file": "/home/alice/my logs/x.log"}
	run.Provenance = &schema.Provenance{LaunchArgv: []string{"srv", "--api-key", "hunter2"}, Manifest: &schema.ManifestProvenance{
		SHA256: strings.Repeat("a", 64), KeyID: strings.Repeat("a", 16), Engine: &schema.ManifestEngineProvenance{ID: "x", Fallback: true,
			FallbackReason: "API rate limit exceeded for 203.0.113.7. (But here's the good news"}}}
	run.Hardware.DetectionWarnings = []string{"POST http://gpu.example.com:8000/v1: refused", "engine x: API rate limit exceeded for 203.0.113.7."}
	run.Skips = append(run.Skips, schema.Skip{Test: "x y /home/alice/z", Reason: schema.SkipError})
	out, _, err := Scrub(run, ScrubOptions{Username: "alice", HomeDir: "/home/alice", Endpoint: "http://gpu.example.com:8000"})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(out)
	for _, bad := range []string{"alice", "hunter2", "sk-test-123", "203.0.113.7", "100.64.1.2", "gpu.example.com", "models/", "my logs"} {
		if bytes.Contains(b, []byte(bad)) {
			t.Errorf("scrubbed document still contains %q", bad)
		}
	}
	if got := out.Model.Evidence.ServedIDs; got[0] != "x.gguf" || got[1] != "unsloth/Qwen3-8B" {
		t.Errorf("served_ids = %q", got)
	}
	if out.Model.UserConfirmed.BaseModel != "qwen3-8b.gguf" {
		t.Errorf("base_model = %q", out.Model.UserConfirmed.BaseModel)
	}
	if err := out.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestPreview(t *testing.T) {
	run := goldenRun(t)
	p := Preview(run, 1234)
	for _, want := range []string{"Upload preview", run.Engine.Name, "Sections that will be sent", "- perf", "- hardware", "- engine", "- telemetry_summary", "bytes gzip", "1234 bytes", "Never sent", "https://inferometer.fyi/privacy"} {
		if !strings.Contains(p, want) {
			t.Errorf("preview missing %q:\n%s", want, p)
		}
	}
	if !strings.Contains(Preview(run, -1), "No telemetry") {
		t.Error("no-telemetry line missing")
	}
}

func TestPreviewShowsNonceFallbackWithLaunchFlag(t *testing.T) {
	run := goldenRun(t)
	run.CacheBuster = "nonce"
	p := Preview(run, 1234)
	for _, want := range []string{"nonce fallback used", "in addition to the launch flag"} {
		if !strings.Contains(p, want) {
			t.Errorf("preview missing %q:\n%s", want, p)
		}
	}
}

type fake struct {
	posts, puts, deletes atomic.Int32
	failFirst            int32
	gotDoc               []byte
	gotTel               []byte
	gotAuth              string
}

func (f *fake) server(t *testing.T) *httptest.Server {
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == "POST" && r.URL.Path == "/v1/submissions":
			if n := f.posts.Add(1); n <= f.failFirst {
				w.Header().Set("Retry-After", "1")
				w.WriteHeader(429)
				io.WriteString(w, `{"error":"rate limit exceeded"}`)
				return
			}
			if r.Header.Get("Content-Encoding") != "gzip" {
				t.Error("not gzip")
			}
			zr, err := gzip.NewReader(r.Body)
			if err != nil {
				t.Fatal(err)
			}
			f.gotDoc, _ = io.ReadAll(zr)
			w.WriteHeader(201)
			json.NewEncoder(w).Encode(map[string]string{"id": "abc123", "url": "https://x/s/abc123", "claim_token": "tok-1", "telemetry_upload_url": srv.URL + "/put"})
		case r.Method == "PUT" && r.URL.Path == "/put":
			f.puts.Add(1)
			f.gotTel, _ = io.ReadAll(r.Body)
		case r.Method == "DELETE" && r.URL.Path == "/v1/submissions/abc123":
			f.deletes.Add(1)
			f.gotAuth = r.Header.Get("Authorization")
			w.WriteHeader(204)
		default:
			w.WriteHeader(404)
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestUploadHappyAndDelete(t *testing.T) {
	tmpConfig(t)
	f := &fake{}
	srv := f.server(t)
	run := goldenRun(t)
	run.Engine.LaunchCmdRaw = "srv -m /home/alice/m.gguf"
	c := newClient(srv.URL + "/")
	res, err := c.Upload(context.Background(), run, bytes.NewReader([]byte("blob")))
	if err != nil {
		t.Fatal(err)
	}
	if res.ID != "abc123" || !res.TelemetryUploaded || string(f.gotTel) != "blob" {
		t.Fatalf("%+v tel=%q", res, f.gotTel)
	}
	if bytes.Contains(f.gotDoc, []byte("alice")) {
		t.Error("server received unscrubbed doc")
	}
	u, ok, _ := install.Lookup("abc123")
	if !ok || u.ClaimToken != "tok-1" {
		t.Fatalf("claim token not saved: %+v", u)
	}
	if err := c.Delete(context.Background(), "abc123"); err != nil {
		t.Fatal(err)
	}
	if f.gotAuth != "Claim tok-1" {
		t.Errorf("auth %q", f.gotAuth)
	}
	if _, ok, _ := install.Lookup("abc123"); ok {
		t.Error("token not forgotten")
	}
	// Token forgotten: the delete falls back to a signature by this install's key.
	if err := c.Delete(context.Background(), "abc123"); err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(f.gotAuth, "Sig ") {
		t.Errorf("fallback auth %q", f.gotAuth)
	}
}

func TestUploadSaveFailureDoesNotLeakClaimToken(t *testing.T) {
	const token = "tok-do-not-print-9f8e7d6c"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(201)
		io.WriteString(w, `{"id":"abc123","url":"https://x/s/abc123","claim_token":"`+token+`"}`)
	}))
	defer srv.Close()

	old := install.ConfigDir
	defer func() { install.ConfigDir = old }()
	for _, tc := range []struct {
		name    string
		config  func(t *testing.T) func() (string, error)
		wantErr string
	}{
		{"config dir lookup fails", func(*testing.T) func() (string, error) {
			return func() (string, error) { return "", errors.New("config dir unavailable") }
		}, "config dir unavailable"},
		{"config dir is a file", func(t *testing.T) func() (string, error) {
			p := t.TempDir() + "/afile"
			if err := os.WriteFile(p, []byte("x"), 0o600); err != nil {
				t.Fatal(err)
			}
			return func() (string, error) { return p, nil }
		}, "install.json"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			install.ConfigDir = tc.config(t)
			res, err := newClient(srv.URL).Upload(context.Background(), goldenRun(t), nil)
			if err == nil {
				t.Fatal("expected a save error")
			}
			msg := err.Error()
			if strings.Contains(msg, token) {
				t.Errorf("error leaked the claim token: %s", msg)
			}
			if !strings.Contains(msg, "abc123") || !strings.Contains(msg, "claim token") || !strings.Contains(msg, tc.wantErr) {
				t.Errorf("error lost its context: %s", msg)
			}
			if res == nil || res.ClaimToken != token {
				t.Errorf("result should still carry the token for callers: %+v", res)
			}
		})
	}
}

func TestSignedUpload(t *testing.T) {
	tmpConfig(t)
	var body []byte
	var hdr http.Header
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		hdr = r.Header.Clone()
		w.WriteHeader(201)
		io.WriteString(w, `{"id":"abc123","url":"https://x/s/abc123","claim_token":"t"}`)
	}))
	t.Cleanup(srv.Close)
	ch := &Challenge{Challenge: "chal-token", Seed: 7, ExpiresAt: time.Now().Add(time.Hour)}
	run := goldenRun(t)
	run.Challenge = &schema.Challenge{ID: ch.ID(), Seed: ch.Seed}
	run.Client.BuildHash = strings.Repeat("ab", 32)
	c := newClient(srv.URL)
	c.Challenge = ch
	if _, err := c.Upload(context.Background(), run, nil); err != nil {
		t.Fatal(err)
	}
	pub, _ := base64.StdEncoding.DecodeString(hdr.Get(schema.HeaderPubkey))
	sig, _ := base64.StdEncoding.DecodeString(hdr.Get(schema.HeaderSignature))
	if hdr.Get(schema.HeaderChallenge) != "chal-token" {
		t.Fatalf("challenge header %q", hdr.Get(schema.HeaderChallenge))
	}
	msg := schema.SigningMessage(body, "chal-token", run.Client.Version, run.Client.BuildHash)
	if !ed25519.Verify(pub, msg, sig) {
		t.Fatal("signature does not verify")
	}
	// NoSign sends no identity headers.
	c.NoSign = true
	if _, err := c.Upload(context.Background(), run, nil); err != nil {
		t.Fatal(err)
	}
	if hdr.Get(schema.HeaderSignature) != "" {
		t.Fatal("NoSign still signed")
	}
}

func TestSeparateUpload(t *testing.T) {
	tmpConfig(t)
	ch := &Challenge{Challenge: "chal-token", Seed: 7, ExpiresAt: time.Now().Add(time.Hour)}
	run := goldenRun(t)
	run.Challenge, run.Client.Pubkey = nil, ""
	c := &Client{Challenge: ch}
	if why := c.Separate(run); why != "" {
		t.Errorf("a run without a challenge: %q", why)
	}
	run.Challenge = &schema.Challenge{ID: ch.ID(), Seed: ch.Seed}
	if why := c.Separate(run); why != "" {
		t.Errorf("a complete upload: %q", why)
	}
	if why := (&Client{}).Separate(run); !strings.Contains(why, "start code") {
		t.Errorf("without the challenge: %q", why)
	}
	run.Client.Pubkey = "another key"
	if why := c.Separate(run); !strings.Contains(why, "another PC") {
		t.Errorf("another PC: %q", why)
	}
}

func TestRetry429(t *testing.T) {
	tmpConfig(t)
	f := &fake{failFirst: 2}
	srv := f.server(t)
	var slept []time.Duration
	c := newClient(srv.URL)
	c.Sleep = func(d time.Duration) { slept = append(slept, d) }
	if _, err := c.Upload(context.Background(), goldenRun(t), nil); err != nil {
		t.Fatal(err)
	}
	if f.posts.Load() != 3 || len(slept) != 2 || slept[0] != time.Second {
		t.Fatalf("posts=%d slept=%v", f.posts.Load(), slept)
	}
}

// A retried POST must carry the same idempotency key so the server can collapse the duplicate.
func TestRetrySendsStableIdempotencyKey(t *testing.T) {
	tmpConfig(t)
	var mu sync.Mutex
	var keys []string
	n := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		keys = append(keys, r.Header.Get("Idempotency-Key"))
		n++
		fail := n < 3
		mu.Unlock()
		if fail {
			w.WriteHeader(503)
			return
		}
		w.WriteHeader(201)
		json.NewEncoder(w).Encode(map[string]string{"id": "abc123"})
	}))
	defer srv.Close()
	c := newClient(srv.URL)
	c.Sleep = func(time.Duration) {}
	if _, err := c.Upload(context.Background(), goldenRun(t), nil); err != nil {
		t.Fatal(err)
	}
	if len(keys) != 3 || keys[0] == "" || keys[0] != keys[1] || keys[1] != keys[2] {
		t.Fatalf("idempotency keys = %v", keys)
	}
}

func TestClientErrorSurfaced(t *testing.T) {
	tmpConfig(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(422)
		io.WriteString(w, `{"error":"perf[0].tg.median out of range"}`)
	}))
	defer srv.Close()
	_, err := newClient(srv.URL).Upload(context.Background(), goldenRun(t), nil)
	var ae *APIError
	if !errors.As(err, &ae) || ae.Status != 422 || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("%v", err)
	}
}

func TestDisabled(t *testing.T) {
	_, err := newClient("").Upload(context.Background(), goldenRun(t), nil)
	if !errors.Is(err, ErrDisabled) {
		t.Fatal(err)
	}
}

// Pre-upload check: an uncapped oracle output is refused with the exact field and byte count.
func TestCheckRejectsOversizedOracleText(t *testing.T) {
	run := goldenRun(t)
	run.Fidelity.Oracle[0].Text = strings.Repeat("x", 3000)
	if _, err := Check(run); err == nil {
		t.Fatal("3000-byte oracle text passed the pre-upload check")
	} else if !strings.Contains(err.Error(), "fidelity.oracle[0].text") || !strings.Contains(err.Error(), "3000 bytes") {
		t.Fatalf("error does not name field and bytes: %v", err)
	}
	// Upload refuses before it contacts a server.
	f := &fake{}
	srv := f.server(t)
	if _, err := newClient(srv.URL).Upload(context.Background(), run, nil); err == nil {
		t.Fatal("Upload accepted an oversized run")
	}
	if f.posts.Load() != 0 {
		t.Fatalf("oversized run reached the server (%d posts)", f.posts.Load())
	}
}

func TestCheckAcceptsValidRun(t *testing.T) {
	doc, err := Check(goldenRun(t))
	if err != nil {
		t.Fatal(err)
	}
	if len(doc) == 0 {
		t.Fatal("no document")
	}
}

// Scrubbing replaces a short username/hostname with a longer "<redacted>". An oracle text that
// was exactly at the 2048-byte cap at creation can therefore grow past it during upload; cap it
// again after scrubbing so a produced run is never rejected by its own uploader.
func TestScrubCapsOutputText(t *testing.T) {
	run := goldenRun(t)
	run.Fidelity.Oracle[0].Text = strings.Repeat("alice ", 342)[:schema.MaxOutputBytes]
	if len(run.Fidelity.Oracle[0].Text) != schema.MaxOutputBytes {
		t.Fatal("test text is not at the cap")
	}
	out, n, err := Scrub(run, ScrubOptions{Secrets: []string{"alice"}})
	if err != nil {
		t.Fatal(err)
	}
	if n == 0 {
		t.Fatal("nothing was scrubbed")
	}
	if got := len(out.Fidelity.Oracle[0].Text); got > schema.MaxOutputBytes {
		t.Fatalf("scrubbed text grew to %d bytes, over the %d-byte cap", got, schema.MaxOutputBytes)
	}
	if err := out.CheckSizes(); err != nil {
		t.Fatalf("scrubbed run fails the size check: %v", err)
	}
	if _, err := Check(out); err != nil {
		t.Fatalf("scrubbed run fails the pre-upload check: %v", err)
	}
}

// End-to-end regression for "produced by the client, rejected by the same client": the run file
// is at the 2048-byte cap, scrubbing lengthens it, and Upload must still succeed.
func TestUploadCapsScrubbedOutputText(t *testing.T) {
	tmpConfig(t)
	f := &fake{}
	srv := f.server(t)
	run := goldenRun(t)
	run.Fidelity.Oracle[0].Text = strings.Repeat("alice ", 342)[:schema.MaxOutputBytes]
	c := newClient(srv.URL)
	c.Scrub.Secrets = []string{"alice"}
	if _, err := c.Upload(context.Background(), run, nil); err != nil {
		t.Fatalf("upload rejected a run whose text only grew during scrubbing: %v", err)
	}
	if f.posts.Load() != 1 {
		t.Fatalf("posts=%d", f.posts.Load())
	}
}
