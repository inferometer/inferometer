package main

import (
	"strings"
	"testing"
)

func TestBasePackSlug(t *testing.T) {
	sha := strings.Repeat("a", 40)
	if _, err := basePackSlug("/models/snapshots/"+sha, "", false); err == nil {
		t.Fatal("a local snapshot directory named by revision must not become a <sha>@1 slug")
	}
	if got, err := basePackSlug("/models/snapshots/"+sha, "Qwen/Qwen3-8B", false); err != nil || got != "qwen3-8b" {
		t.Fatalf("hf repo slug = %q, %v", got, err)
	}
	if got, err := basePackSlug("Qwen/Qwen3-8B", "", true); err != nil || got != "qwen3-8b" {
		t.Fatalf("repo id slug = %q, %v", got, err)
	}
	if got, err := basePackSlug("/models/Qwen3-8B", "", false); err != nil || got != "qwen3-8b" {
		t.Fatalf("local dir slug = %q, %v", got, err)
	}
}

func TestUnknownRefpackDeviceRejected(t *testing.T) {
	o := refpackOpts{kind: "base", model: "/tmp/x", device: "tpu"}
	if err := runRefpackBuild(t.Context(), strings.NewReader(""), &strings.Builder{}, o); err == nil || !strings.Contains(err.Error(), "unknown --device") {
		t.Fatalf("err = %v, want unknown --device", err)
	}
}
