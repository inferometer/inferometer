package provenance

import (
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/data"
	"github.com/inferometer/inferometer/schema"
)

func TestProfileHashStable(t *testing.T) {
	sum := sha256.Sum256([]byte("id: x\n"))
	for _, c := range []struct {
		name string
		id   string
		yaml string
		want *schema.ProfileProvenance
	}{
		{"hash of exact bytes", "x", "id: x\n", &schema.ProfileProvenance{ID: "x", SHA256: hex.EncodeToString(sum[:])}},
		{"one byte differs", "x", "id: x", &schema.ProfileProvenance{ID: "x", SHA256: SHA256Hex([]byte("id: x"))}},
		{"no bytes", "x", "", nil},
		{"no id", "", "id: x\n", nil},
	} {
		got := ProfileFromYAML(c.id, []byte(c.yaml))
		if (got == nil) != (c.want == nil) || (got != nil && *got != *c.want) {
			t.Errorf("%s: got %+v want %+v", c.name, got, c.want)
		}
	}
	if a, b := SHA256Hex([]byte("id: x\n")), SHA256Hex([]byte("id: x\r\n")); a == b {
		t.Error("hash must depend on exact bytes")
	}
}

func TestProfileFromCatalog(t *testing.T) {
	cat, err := data.Load()
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := data.EngineProfileYAML("llamacpp")
	for _, c := range []struct {
		name, engine string
		want         string // profile id, "" = none
	}{
		{"by engine name", "llama.cpp", "llamacpp"},
		{"by id, any case", "LlamaCpp", "llamacpp"},
		{"no profile", "no-such-engine", ""},
		{"empty", "", ""},
	} {
		got := Profile(cat, c.engine)
		switch {
		case c.want == "" && got != nil:
			t.Errorf("%s: want none, got %+v", c.name, got)
		case c.want != "" && (got == nil || got.ID != c.want || got.SHA256 != SHA256Hex(raw)):
			t.Errorf("%s: got %+v", c.name, got)
		}
	}
}

func testManifest(t *testing.T) (*manifest.Manifest, []byte, ed25519.PublicKey) {
	t.Helper()
	asset := func(n string) manifest.Asset { return manifest.Asset{Name: n, SHA256: strings.Repeat("ab", 32)} }
	mf := manifest.Manifest{Version: 1, SuiteVersion: "1.3", Engines: []manifest.Engine{{
		ID: "llamacpp-cuda", Engine: "llama.cpp", Backend: "cuda",
		Install: manifest.Install{Kind: manifest.KindGitHubRelease, Repo: "ggml-org/llama.cpp", Pin: "b7012",
			Assets: []manifest.Asset{asset("llama-b7012-bin-cuda.zip"), asset("cudart.zip")}},
		Launch: "{bin}/llama-server -m {model} --port {port}", Ready: manifest.Ready{HTTPGet: "/health", ExpectStatus: 200, TimeoutS: 300},
		Formats: []string{"gguf"},
	}}}
	raw, _ := json.Marshal(mf)
	pub, priv, _ := ed25519.GenerateKey(nil)
	m, err := manifest.Verify(raw, []byte(manifest.Sign(raw, priv)), pub)
	if err != nil {
		t.Fatal(err)
	}
	return m, raw, pub
}

func TestManifestProvenance(t *testing.T) {
	m, raw, pub := testManifest(t)
	e, _ := m.Find("llamacpp-cuda")
	got := Manifest(m, e)
	if got == nil || got.SHA256 != SHA256Hex(raw) || got.SuiteVersion != "1.3" {
		t.Fatalf("manifest: %+v", got)
	}
	pk := sha256.Sum256(pub)
	if got.KeyID != hex.EncodeToString(pk[:])[:16] || len(got.KeyID) != 16 {
		t.Errorf("key id %q", got.KeyID)
	}
	want := &schema.ManifestEngineProvenance{ID: "llamacpp-cuda", Pin: "b7012", InstallKind: "github_release",
		LaunchTemplate: "{bin}/llama-server -m {model} --port {port}", ReadyPath: "/health", Channel: manifest.ChannelLatest,
		Assets: []schema.ManifestAssetProvenance{{Name: "llama-b7012-bin-cuda.zip", SHA256: strings.Repeat("ab", 32)}, {Name: "cudart.zip", SHA256: strings.Repeat("ab", 32)}}}
	if g, w := mustJSON(got.Engine), mustJSON(want); g != w {
		t.Errorf("engine entry:\n got %s\nwant %s", g, w)
	}
	if Manifest(nil, e) != nil || Manifest(&manifest.Manifest{}, e) != nil {
		t.Error("an unverified manifest must not produce provenance")
	}
}

func mustJSON(v any) string { b, _ := json.Marshal(v); return string(b) }

func TestScrubArgv(t *testing.T) {
	home, _ := os.UserHomeDir()
	host, _ := os.Hostname()
	if home == "" {
		home = "/home/alice"
	}
	if host == "" {
		host = "mybox"
	}
	argv := []string{
		home + "/.cache/inferometer/engines/llamacpp/b7012/llama-server",
		"-m", home + "/models/Qwen3-8B-Q4_K_M.gguf",
		"--port", "8123", "--model-dir=" + home + "/models",
		`C:\Users\alice\models\x.gguf`, "--host", "127.0.0.1",
		"--api-base=http://127.0.0.1:8123/v1", "a b",
	}
	got := ScrubArgv(argv)
	want := []string{"llama-server", "-m", "Qwen3-8B-Q4_K_M.gguf", "--port", "8123", "--model-dir=models", "x.gguf", "--host", "127.0.0.1",
		"--api-base=http://127.0.0.1:8123/v1", "a b"}
	if strings.Join(got, "\x00") != strings.Join(want, "\x00") {
		t.Errorf("got %q\nwant %q", got, want)
	}
	joined := strings.Join(got, " ")
	for _, bad := range []string{home + "/", "/.cache", "C:\\", "alice", host + "/"} {
		if strings.Contains(joined, bad) {
			t.Errorf("scrubbed argv still contains %q: %s", bad, joined)
		}
	}
	for _, a := range got {
		if strings.HasPrefix(a, "/") {
			t.Errorf("absolute path left: %q", a)
		}
	}
	if ScrubArgv(nil) != nil {
		t.Error("nil in, nil out")
	}
}
