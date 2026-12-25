package execx

import (
	"context"
	"runtime"
	"strings"
	"testing"
	"time"
)

// A child process that keeps the output pipe open must not hold up the caller past the timeout.
func TestRunDoesNotWaitForChildren(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses sh")
	}
	for _, tc := range []struct {
		name, script string
		wantErr      bool
	}{
		{"command hangs with its child", "sleep 8 & sleep 8", true},
		{"command ends, child stays", "echo done; sleep 8 &", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			start := time.Now()
			out, err := Real{Timeout: 500 * time.Millisecond}.Run(context.Background(), "sh", "-c", tc.script)
			if took := time.Since(start); took > 5*time.Second {
				t.Fatalf("returned after %s", took)
			}
			if (err != nil) != tc.wantErr {
				t.Fatalf("err = %v, want error: %v", err, tc.wantErr)
			}
			if !tc.wantErr && strings.TrimSpace(string(out)) != "done" {
				t.Fatalf("output %q", out)
			}
		})
	}
}
