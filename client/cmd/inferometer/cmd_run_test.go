package main

import "testing"

func TestPickBackend(t *testing.T) {
	tests := []struct{ flag, probe, libs, cmd, name, src string }{
		{"Vulkan", "cuda", "rocm", "", "vulkan", "flag"},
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
