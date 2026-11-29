package main

import (
	"bufio"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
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
