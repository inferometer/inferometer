package manifest

import (
	"context"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const sample = `{"version":1,"min_client_version":"0.1.0","suite_version":"1.0.0","engines":[
{"id":"sys","engine":"x","install":{"kind":"system"},"launch":"{exe} --port {port}","formats":["gguf"]}]}`

func keys(t *testing.T) (ed25519.PublicKey, ed25519.PrivateKey) {
	pub, priv, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	return pub, priv
}

func TestVerifyAndTamper(t *testing.T) {
	pub, priv := keys(t)
	sig := Sign([]byte(sample), priv)
	if _, err := Verify([]byte(sample), []byte(sig), pub); err != nil {
		t.Fatal(err)
	}
	tampered := strings.Replace(sample, `"x"`, `"y"`, 1)
	if _, err := Verify([]byte(tampered), []byte(sig), pub); err == nil {
		t.Fatal("tampered manifest accepted")
	}
	pub2, _ := keys(t)
	if _, err := Verify([]byte(sample), []byte(sig), pub2); err == nil {
		t.Fatal("wrong key accepted")
	}
	if _, err := Verify([]byte(sample), []byte("garbage"), pub); err == nil {
		t.Fatal("garbage sig accepted")
	}
}

func TestFetchCacheAndOffline(t *testing.T) {
	pub, priv := keys(t)
	sig := Sign([]byte(sample), priv)
	up := true
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !up {
			http.Error(w, "down", 500)
			return
		}
		if strings.HasSuffix(r.URL.Path, ".sig") {
			w.Write([]byte(sig))
			return
		}
		w.Write([]byte(sample))
	}))
	defer srv.Close()
	cache := t.TempDir()
	o := FetchOptions{Key: pub, CacheDir: cache, ClientVersion: "0.2.0"}
	if _, err := Fetch(context.Background(), srv.URL+"/m.json", o); err != nil {
		t.Fatal(err)
	}
	up = false
	if _, err := Fetch(context.Background(), srv.URL+"/m.json", o); err != nil {
		t.Fatalf("cache fallback: %v", err)
	}
	o.ClientVersion = "0.0.1"
	if _, err := Fetch(context.Background(), srv.URL+"/m.json", o); err == nil {
		t.Fatal("expected min_client_version error")
	}
	// local file
	f := filepath.Join(t.TempDir(), "m.json")
	os.WriteFile(f, []byte(sample), 0o644)
	os.WriteFile(f+".sig", []byte(sig), 0o644)
	if _, err := Fetch(context.Background(), f, FetchOptions{Key: pub, CacheDir: cache}); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(f, []byte(strings.Replace(sample, "gguf", "exl2", 1)), 0o644)
	if _, err := Fetch(context.Background(), f, FetchOptions{Key: pub, CacheDir: cache}); err == nil {
		t.Fatal("tampered file accepted")
	}
}

func TestValidate(t *testing.T) {
	bad := []string{
		`{"version":1,"engines":[{"id":"a","install":{"kind":"pip_venv","packages":["vllm"]},"launch":"x"}]}`,
		`{"version":1,"engines":[{"id":"a","install":{"kind":"github_release","pin":"b1","assets":[{"name":"a.zip","sha256":"abc"}]},"launch":"x"}]}`,
		`{"version":1,"engines":[{"id":"a","install":{"kind":"docker","image":"x"},"launch":"x"}]}`,
		`{"version":1,"engines":[{"id":"a","install":{"kind":"docker","image":"x","pin":"1"},"launch":"x","ready":{"http_get":"http://127.0.0.1:{port}/health"}}]}`,
		`{"version":1,"engines":[{"id":"a","install":{"kind":"github_release","pin":"b1","channel":"nightly","assets":[{"name":"a.zip","sha256":"` + strings.Repeat("a", 64) + `"}]},"launch":"x"}]}`,
	}
	for _, b := range bad {
		var m Manifest
		if err := jsonUnmarshal(b, &m); err != nil {
			t.Fatal(err)
		}
		if m.Validate() == nil {
			t.Errorf("accepted %s", b)
		}
	}
	// A latest channel keeps the pinned assets as the fallback and accepts per-asset patterns.
	good := `{"version":1,"engines":[{"id":"a","install":{"kind":"github_release","pin":"b1","channel":"latest","asset_pattern":"a-{tag}-{os}-{arch}.zip","assets":[{"name":"a-b1-linux-amd64.zip","sha256":"` + strings.Repeat("a", 64) + `","pattern":"a-{tag}-*.zip"}]},"launch":"x"}]}`
	var m Manifest
	if err := jsonUnmarshal(good, &m); err != nil {
		t.Fatal(err)
	}
	if err := m.Validate(); err != nil {
		t.Fatalf("latest entry rejected: %v", err)
	}
	if got := m.Engines[0].ChannelOrDefault(); got != ChannelLatest {
		t.Fatalf("default channel = %q", got)
	}
	m.Engines[0].Install.Channel = ChannelPinned
	if got := m.Engines[0].ChannelOrDefault(); got != ChannelPinned {
		t.Fatalf("pinned channel = %q", got)
	}
	m.Engines[0].Install.Kind = KindDocker
	m.Engines[0].Install.Channel = ChannelLatest
	if got := m.Engines[0].ChannelOrDefault(); got != ChannelPinned {
		t.Fatalf("docker channel = %q, want pinned", got)
	}
	if CompareVersions("v1.2.3-rc1", "1.2.4") >= 0 || CompareVersions("0.0.0-dev", "0.0.0") != 0 {
		t.Error("version compare")
	}
}

// The Ollama seed entries (docs/BENCHMARK_SPEC.md §11) must stay valid and carry env + setup through JSON.
func TestOllamaEntries(t *testing.T) {
	b, err := os.ReadFile(filepath.Join("testdata", "ollama.entries.json"))
	if err != nil {
		t.Fatal(err)
	}
	var es []Engine
	if err := json.Unmarshal(b, &es); err != nil {
		t.Fatal(err)
	}
	m := &Manifest{Version: 1, Engines: es}
	if err := m.Validate(); err != nil {
		t.Fatal(err)
	}
	for _, e := range es {
		if e.Setup == nil || e.Setup.Kind != SetupOllamaImport || e.Env["OLLAMA_MODELS"] != "{store}" || e.Install.Assets[0].SHA256 == "" {
			t.Fatalf("%s: %+v", e.ID, e)
		}
	}
	m.Engines[0].Setup = &Setup{}
	if err := m.Validate(); err == nil || !strings.Contains(err.Error(), "setup needs a kind") {
		t.Fatalf("empty setup kind: %v", err)
	}
}

func TestValidatePublicKeyRejectsPlaceholder(t *testing.T) {
	if _, err := ValidatePublicKeyB64(PlaceholderKeyB64); err == nil {
		t.Fatal("placeholder key accepted")
	}
	if _, err := ValidatePublicKeyB64("not-base64"); err == nil {
		t.Fatal("malformed key accepted")
	}
	pub, _ := keys(t)
	got, err := ValidatePublicKeyB64(base64.StdEncoding.EncodeToString(pub))
	if err != nil {
		t.Fatal(err)
	}
	if !got.Equal(pub) {
		t.Fatal("round-trip key mismatch")
	}
}
