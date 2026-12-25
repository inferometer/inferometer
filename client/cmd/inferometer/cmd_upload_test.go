package main

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/install"
	"github.com/inferometer/inferometer/client/internal/upload"
)

func TestUploadDryRun(t *testing.T) {
	src, err := os.ReadFile("../../../schema/testdata/run_v1.json")
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name, out, wantFile string
		server              string
	}{
		{name: "default output path, no server configured", wantFile: "run.upload.json"},
		{name: "explicit output path, server configured but never contacted", out: "preview.json", wantFile: "preview.json", server: "http://127.0.0.1:1"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			t.Setenv("INFEROMETER_SERVER", "")
			runPath := filepath.Join(dir, "run.json")
			if err := os.WriteFile(runPath, src, 0o600); err != nil {
				t.Fatal(err)
			}
			out := ""
			if tc.out != "" {
				out = filepath.Join(dir, tc.out)
			}
			var w strings.Builder
			err := uploadRun(context.Background(), bufio.NewReader(strings.NewReader("")), &w, runPath, uploadOpts{server: tc.server, dryRun: true, dryRunOut: out})
			if err != nil {
				t.Fatalf("dry run: %v\n%s", err, w.String())
			}
			doc, err := os.ReadFile(filepath.Join(dir, tc.wantFile))
			if err != nil {
				t.Fatalf("document not written: %v", err)
			}
			if !strings.Contains(string(doc), `"suite_version"`) {
				t.Errorf("document does not look like a run: %.200s", doc)
			}
			if got := w.String(); !strings.Contains(got, "Upload preview") || !strings.Contains(got, "Dry run: nothing was sent.") || strings.Contains(got, "Uploaded:") {
				t.Errorf("unexpected output:\n%s", got)
			}
		})
	}
}

// A remote run's telemetry was collected on the submitting machine. It must not be uploaded as if
// it described the engine host, even when a blob from an earlier run sits next to run.json.
func TestUploadDropsRemoteTelemetry(t *testing.T) {
	src, err := os.ReadFile("../../../schema/testdata/run_v1.json")
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(src, &doc); err != nil {
		t.Fatal(err)
	}
	hw := doc["hardware"].(map[string]any)
	hw["source"] = "remote"
	hw["gpus"] = []any{}
	doc["telemetry_summary"] = map[string]any{
		"sample_hz": 4,
		"phases":    map[string]any{"P3": map[string]any{"gpu_util_avg": []any{90.0}, "power_avg_w": []any{250.0}, "vram_peak_gb": []any{8.0}}},
	}
	body, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	t.Setenv("INFEROMETER_SERVER", "")
	runPath := filepath.Join(dir, "run.json")
	if err := os.WriteFile(runPath, body, 0o600); err != nil {
		t.Fatal(err)
	}
	telPath := filepath.Join(dir, "run.telemetry.jsonl.zst")
	if err := os.WriteFile(telPath, []byte("stale samples"), 0o600); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "preview.json")
	var w strings.Builder
	if err := uploadRun(context.Background(), bufio.NewReader(strings.NewReader("")), &w, runPath,
		uploadOpts{dryRun: true, dryRunOut: out, telemetry: telPath}); err != nil {
		t.Fatalf("dry run: %v\n%s", err, w.String())
	}
	if !strings.Contains(w.String(), "not uploading") || !strings.Contains(w.String(), "dropping telemetry_summary") {
		t.Errorf("expected warnings about dropped telemetry, got:\n%s", w.String())
	}
	if strings.Contains(w.String(), "telemetry file would be sent") {
		t.Errorf("telemetry blob was still announced:\n%s", w.String())
	}
	sent, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(sent), "telemetry_summary") {
		t.Errorf("uploaded document still carries telemetry_summary")
	}
}

func TestServerURLDefaultsToProductionAndHonoursOverrides(t *testing.T) {
	t.Setenv("INFEROMETER_SERVER", "")
	if got := serverURL(""); got != DefaultServer {
		t.Fatalf("default server = %q, want %q", got, DefaultServer)
	}
	if got := serverURL("https://staging.example"); got != "https://staging.example" {
		t.Fatalf("flag server = %q", got)
	}
	t.Setenv("INFEROMETER_SERVER", "https://env.example")
	if got := serverURL(""); got != "https://env.example" {
		t.Fatalf("env server = %q", got)
	}
}

func TestUploadCancelLeavesRunLocalAndSucceeds(t *testing.T) {
	src, err := os.ReadFile("../../../schema/testdata/run_v1.json")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	runPath := filepath.Join(dir, "run.json")
	if err := os.WriteFile(runPath, src, 0o600); err != nil {
		t.Fatal(err)
	}
	var w strings.Builder
	err = uploadRun(context.Background(), bufio.NewReader(strings.NewReader("n\n")), &w, runPath,
		uploadOpts{server: "http://127.0.0.1:1"})
	if err != nil {
		t.Fatalf("cancel should be a clean exit: %v", err)
	}
	if !strings.Contains(w.String(), "Upload cancelled") || !strings.Contains(w.String(), runPath) {
		t.Fatalf("cancel output = %s", w.String())
	}
	if _, err := os.Stat(runPath); err != nil {
		t.Fatalf("run file removed: %v", err)
	}
}

func TestPrintUploadedShowsSubmissionAndClaimToken(t *testing.T) {
	var b strings.Builder
	printUploaded(&b, &upload.Result{ID: "abc", URL: "https://inferometer.fyi/r/abc", ClaimToken: "secret-token"})
	out := b.String()
	for _, want := range []string{"Submission: abc", "Claim token: secret-token", "inferometer delete abc"} {
		if !strings.Contains(out, want) {
			t.Fatalf("output %q missing %q", out, want)
		}
	}
}

// Without a stored claim token the delete is signed with this install's key and goes to the default server.
func TestDeleteWithoutStoredToken(t *testing.T) {
	dir := t.TempDir()
	old := install.ConfigDir
	install.ConfigDir = func() (string, error) { return dir, nil }
	defer func() { install.ConfigDir = old }()
	var auth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = r.Method + " " + r.URL.Path + " " + r.Header.Get("Authorization")
	}))
	defer srv.Close()
	t.Setenv("INFEROMETER_SERVER", srv.URL)
	rootCmd.SetArgs([]string{"delete", "abc123"})
	defer rootCmd.SetArgs(nil)
	if err := rootCmd.ExecuteContext(context.Background()); err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(auth, "DELETE /v1/submissions/abc123 Sig ") {
		t.Fatalf("request = %q", auth)
	}
	// A recorded upload keeps its own server.
	if err := install.SaveUpload(install.Upload{ID: "rec", ClaimToken: "tok", Server: "https://other.example"}); err != nil {
		t.Fatal(err)
	}
	if got := deleteServer("", "rec"); got != "" {
		t.Fatalf("recorded upload: server %q, want the recorded one", got)
	}
}
