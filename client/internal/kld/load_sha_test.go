package kld

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadVerifiesManifestSha256(t *testing.T) {
	ctx := context.Background()
	js := []byte(`{"format_version":1,"pack":"m@1","base_model":{"slug":"m"},"prompts":[]}`)
	sum := sha256.Sum256(js)
	want := hex.EncodeToString(sum[:])

	path := filepath.Join(t.TempDir(), "pack.json")
	if err := os.WriteFile(path, js, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(ctx, path, "", want); err != nil {
		t.Fatalf("local Load with correct sha: %v", err)
	}
	if _, err := Load(ctx, path, "", strings.Repeat("0", 64)); err == nil || !strings.Contains(err.Error(), "sha256 mismatch") {
		t.Fatalf("local Load with wrong sha: %v", err)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write(js) }))
	defer srv.Close()
	if _, err := Load(ctx, srv.URL, t.TempDir(), want); err != nil {
		t.Fatalf("URL Load with correct sha: %v", err)
	}
	if _, err := Load(ctx, srv.URL, t.TempDir(), strings.Repeat("1", 64)); err == nil || !strings.Contains(err.Error(), "sha256 mismatch") {
		t.Fatalf("URL Load with wrong sha: %v", err)
	}
}
