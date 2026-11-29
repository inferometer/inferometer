package main

import (
	"bytes"
	"strings"
	"testing"
)

// TestVersionCommandPrintsStampedVersion proves the `version` subcommand reports the package variable that
// `make build` stamps with -X main.version. It does not test the linker itself; that is checked by the
// Makefile build (the value comes from git describe, or 0.0.0-dev outside a tagged checkout).
func TestVersionCommandPrintsStampedVersion(t *testing.T) {
	old := version
	version = "v1.2.3-test"
	defer func() { version = old }()

	var out bytes.Buffer
	rootCmd.SetOut(&out)
	rootCmd.SetArgs([]string{"version"})
	defer func() {
		rootCmd.SetOut(nil)
		rootCmd.SetArgs(nil)
	}()
	if err := rootCmd.Execute(); err != nil {
		t.Fatal(err)
	}
	if got := strings.TrimSpace(out.String()); got != version {
		t.Fatalf("version = %q, want %q", got, version)
	}
}
