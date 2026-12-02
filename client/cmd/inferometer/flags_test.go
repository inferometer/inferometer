package main

import (
	"io"
	"strings"
	"testing"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/inferometer/inferometer/client/internal/upload"
)

func findCommand(t *testing.T, path ...string) *cobra.Command {
	t.Helper()
	cmd, _, err := rootCmd.Find(path)
	if err != nil {
		t.Fatalf("find %v: %v", path, err)
	}
	if cmd == rootCmd {
		t.Fatalf("command %v not found", path)
	}
	return cmd
}

// Every renamed flag keeps the old name as a working, hidden, deprecated alias that writes the
// same value as its replacement.
func TestRenamedFlagsKeepDeprecatedAliases(t *testing.T) {
	tests := []struct {
		name, old, new, value, reset string
		path                         []string
	}{
		{"run engine commit", "engine-ref", "engine-commit", "deadbeef", "", []string{"run"}},
		{"run reference pack sha256", "reference-sha256", "reference-pack-sha256", strings.Repeat("a", 64), "", []string{"run"}},
		{"compare engine release", "engine-ref", "engine-release", "b5000", "", []string{"compare"}},
		{"compare engine ctx size", "ctx", "engine-ctx-size", "4096", "0", []string{"compare"}},
		{"compare flag sweep", "sweep", "flag-sweep", "true", "false", []string{"compare"}},
		{"upload dry run output", "out", "dry-run-out", "/tmp/preview.json", "", []string{"upload"}},
		{"refpack base model", "slug", "base-model", "qwen3-8b", "", []string{"refpack", "build"}},
		{"refpack compare engines", "engines", "compare-engines", "llama.cpp,vllm", "", []string{"refpack", "build"}},
		{"refpack compare profile", "profile", "compare-profile", "full", "quick", []string{"refpack", "build"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			fs := findCommand(t, tc.path...).Flags()
			old, new := fs.Lookup(tc.old), fs.Lookup(tc.new)
			if old == nil || old.Deprecated == "" || !old.Hidden {
				t.Fatalf("--%s is not a hidden deprecated alias: %+v", tc.old, old)
			}
			if new == nil || new.Hidden {
				t.Fatalf("--%s is missing or hidden", tc.new)
			}
			out := fs.Output()
			fs.SetOutput(io.Discard)
			defer fs.SetOutput(out)
			if err := fs.Set(tc.old, tc.value); err != nil {
				t.Fatalf("set --%s: %v", tc.old, err)
			}
			if got := new.Value.String(); got != tc.value {
				t.Fatalf("--%s = %q after --%s, want %q", tc.new, got, tc.old, tc.value)
			}
			if err := new.Value.Set(tc.reset); err != nil {
				t.Fatalf("reset --%s: %v", tc.new, err)
			}
		})
	}
}

func TestNoUploadIsHiddenAndDeprecated(t *testing.T) {
	f := findCommand(t, "run").Flags().Lookup("no-upload")
	if f == nil || f.Deprecated == "" || !f.Hidden {
		t.Fatalf("--no-upload is not hidden and deprecated: %+v", f)
	}
}

func TestEngineAPIKeyIsARunFlag(t *testing.T) {
	run := findCommand(t, "run").Flags().Lookup("engine-api-key")
	if run == nil || run.Hidden {
		t.Fatal("run --engine-api-key is missing or hidden")
	}
	old := rootCmd.PersistentFlags().Lookup("api-key")
	if old == nil || old.Deprecated == "" || !old.Hidden {
		t.Fatalf("--api-key is not a hidden deprecated global alias: %+v", old)
	}
	if !strings.Contains(run.Usage, "INFEROMETER_ENGINE_API_KEY") {
		t.Errorf("--engine-api-key help does not name the environment alias: %q", run.Usage)
	}
}

func TestEngineAPIKeyEnvAlias(t *testing.T) {
	t.Setenv("INFEROMETER_ENGINE_API_KEY", "new-key")
	t.Setenv("INFEROMETER_API_KEY", "old-key")
	if got := engineAPIKeyEnv(); got != "new-key" {
		t.Fatalf("key = %q, want the INFEROMETER_ENGINE_API_KEY value", got)
	}
	t.Setenv("INFEROMETER_ENGINE_API_KEY", "")
	if got := engineAPIKeyEnv(); got != "old-key" {
		t.Fatalf("key = %q, want the INFEROMETER_API_KEY alias", got)
	}
}

func TestManifestSourceDefaultsToTheServer(t *testing.T) {
	t.Setenv("INFEROMETER_SERVER", "")
	t.Setenv("INFEROMETER_BASE_URL", "")
	if got, want := manifestSource("", ""), DefaultServer+"/manifest.json"; got != want {
		t.Fatalf("default manifest = %q, want %q", got, want)
	}
	if got, want := manifestSource("/packs/m.json", ""), "/packs/m.json"; got != want {
		t.Fatalf("--manifest = %q, want %q", got, want)
	}
	t.Setenv("INFEROMETER_SERVER", "https://staging.example/")
	if got, want := manifestSource("", ""), "https://staging.example/manifest.json"; got != want {
		t.Fatalf("env manifest = %q, want %q", got, want)
	}
	if got, want := manifestSource("", "https://flag.example"), "https://flag.example/manifest.json"; got != want {
		t.Fatalf("server manifest = %q, want %q", got, want)
	}
}

func TestBaseURLIsAnAliasOfServer(t *testing.T) {
	t.Setenv("INFEROMETER_SERVER", "")
	t.Setenv("INFEROMETER_BASE_URL", "https://legacy.example/")
	if got, want := serverURL(""), "https://legacy.example/"; got != want {
		t.Fatalf("server from INFEROMETER_BASE_URL = %q, want %q", got, want)
	}
	if got, want := manifestSource("", ""), "https://legacy.example/manifest.json"; got != want {
		t.Fatalf("manifest from INFEROMETER_BASE_URL = %q, want %q", got, want)
	}
	t.Setenv("INFEROMETER_SERVER", "https://new.example")
	if got, want := serverURL(""), "https://new.example"; got != want {
		t.Fatalf("INFEROMETER_SERVER must win over INFEROMETER_BASE_URL: %q, want %q", got, want)
	}
}

func TestHelpTextForRenamedAndRenderedFlags(t *testing.T) {
	run := findCommand(t, "run").Flags()
	name, usage := pflag.UnquoteUsage(run.Lookup("hardware"))
	if name != "file" || !strings.Contains(usage, "hardware JSON written by detect --json") {
		t.Errorf("--hardware value name = %q, usage = %q", name, usage)
	}
	if u := run.Lookup("format").Usage; !strings.Contains(u, "auto from the engine/model") {
		t.Errorf("--format help does not state its default: %q", u)
	}
	if u := run.Lookup("max-concurrency").Usage; !strings.Contains(u, "explicit --concurrency") {
		t.Errorf("--max-concurrency help does not state precedence: %q", u)
	}
	if u := run.Lookup("depths").Usage; !strings.Contains(u, "--max-context") {
		t.Errorf("--depths help does not state precedence: %q", u)
	}

	wantYes := "assume yes for every prompt (install/launch, upload, questions)"
	for _, path := range [][]string{{"run"}, {"compare"}, {"upload"}, {"refpack", "build"}} {
		cmd := findCommand(t, path...)
		u := cmd.Flags().Lookup("yes").Usage
		if path[0] == "run" {
			if !strings.HasPrefix(u, wantYes) || !strings.Contains(u, "post-run engine-repo question") {
				t.Errorf("%v --yes help = %q", path, u)
			}
			continue
		}
		if u != wantYes {
			t.Errorf("%v --yes help = %q, want %q", path, u, wantYes)
		}
	}
}

func TestExpertRefpackFlagsAreHidden(t *testing.T) {
	fs := findCommand(t, "refpack", "build").Flags()
	for _, name := range []string{"uv-bin", "uv-sha256", "deps", "refpacks-src"} {
		f := fs.Lookup(name)
		if f == nil || !f.Hidden || f.Deprecated != "" {
			t.Errorf("--%s must be hidden but not deprecated: %+v", name, f)
		}
	}
}

func TestUploadDisabledMessageDoesNotSuggestRemovedSentinel(t *testing.T) {
	if strings.Contains(upload.ErrDisabled.Error(), "--server") {
		t.Fatalf("stale error text: %q", upload.ErrDisabled)
	}
}
