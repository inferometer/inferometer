package maker

import (
	"strings"
	"testing"
)

func TestFromGGUF(t *testing.T) {
	for _, c := range []struct{ by, url, want string }{ // the first four as in real files
		{"Unsloth", "https://huggingface.co/unsloth", "unsloth"},
		{"ISTA DASLab", "https://huggingface.co/ISTA-DASLab", "ISTA-DASLab"},
		{"Inferrum test fixture", "", "Inferrum test fixture"},
		{"", "https://huggingface.co/unsloth", ""},
		{"bartowski", "https://huggingface.co/Qwen/Qwen3-8B", "bartowski"},
		{"bartowski", "https://example.com/bartowski", "bartowski"},
		{"  two \n words ", "", "two words"},
		{"/home/alice/quants", "", ""},
		{`C:\Users\alice`, "", ""},
		{"alice@example.com", "", ""},
		{strings.Repeat("x", 65), "", ""},
	} {
		if got := FromGGUF(map[string]any{"general.quantized_by": c.by, "general.repo_url": c.url}); got != c.want {
			t.Errorf("%q, %q: %q, want %q", c.by, c.url, got, c.want)
		}
	}
	if got := FromGGUF(nil); got != "" {
		t.Error(got)
	}
}

func TestFromEngine(t *testing.T) {
	for in, want := range map[string]string{"unsloth/Qwen3-8B-GGUF": "unsloth", "Qwen/Qwen3-8B": "Qwen", "models/Qwen3-8B": "", "quants/m.gguf": "", "alice/m.gguf": "",
		"/models/x": "", "Qwen3-8B": "", "a/b/c": "", "": ""} {
		if got := FromRepo(in); got != want {
			t.Errorf("repo %q: %q, want %q", in, got, want)
		}
	}
	for in, want := range map[string]string{"hf.co/unsloth/Qwen3-8B-GGUF:UD-Q4_K_XL": "unsloth", "huggingface.co/bartowski/x": "bartowski", "qwen3:8b": "", "alice/qwen3:8b": ""} {
		if got := FromTag(in); got != want {
			t.Errorf("tag %q: %q, want %q", in, got, want)
		}
	}
	if Publisher("lmstudio-community") != "lmstudio-community" || Publisher("models") != "" {
		t.Error("publisher")
	}
}
