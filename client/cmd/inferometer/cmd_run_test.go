package main

import (
	"strings"
	"testing"
)

func TestPickBackend(t *testing.T) {
	tests := []struct{ flag, probe, libs, cmd, name, src string }{
		{"Vulkan", "cuda", "rocm", "", "vulkan", "flag"},
		{"vulkan", "", "", "", "vulkan", "flag"},
		{"", "cuda", "vulkan", "", "cuda", "probe"},
		{"", "", "vulkan", "cuda", "vulkan", "libs"},
		{"", "", "", "vulkan", "vulkan", "flag"},
		{"HIP", "", "", "", "rocm", "flag"},
		{"", "", "", "", "", ""},
	}
	for _, tc := range tests {
		if n, s := pickBackend(tc.flag, tc.probe, tc.libs, tc.cmd); n != tc.name || s != tc.src {
			t.Errorf("%+v: got %q %q", tc, n, s)
		}
	}
}

// An explicit --engine-backend vulkan is recorded as llama.cpp/vulkan; only a genuinely unknown backend warns.
func TestBackendUnknownWarning(t *testing.T) {
	if got := backendUnknownWarning("vulkan"); got != "" {
		t.Errorf("known backend warned: %q", got)
	}
	got := backendUnknownWarning("")
	if !strings.Contains(got, "backend unknown") || !strings.Contains(got, "--engine-backend") {
		t.Errorf("warning does not explain the unknown backend: %q", got)
	}
}
