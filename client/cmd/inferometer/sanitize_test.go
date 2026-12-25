package main

import (
	"testing"

	"github.com/inferometer/inferometer/client/internal/orchestrator"
)

func TestSanitizeCmd(t *testing.T) {
	for in, want := range map[string]string{
		"/opt/bin/llama-server -m /home/alice/x.gguf --api-key sk-test-123 -c 4096":                     "llama-server -m x.gguf --api-key <redacted> -c 4096",
		`llama-server -m "/home/bob smith/models/x.gguf" --api-key=hunter2`:                             `llama-server -m "x.gguf" --api-key=<redacted>`,
		"./build/bin/llama-server --host 127.0.0.1 --port 8080":                                         "llama-server --host 127.0.0.1 --port 8080",
		orchestrator.JoinArgs([]string{"srv", "-m", "/home/bob smith/x.gguf", "--hf-token", "hunter2"}): `srv -m "x.gguf" --hf-token <redacted>`,
	} {
		if got := sanitizeCmd(in); got != want {
			t.Errorf("sanitizeCmd(%q)\n got %q\nwant %q", in, got, want)
		}
	}
}
