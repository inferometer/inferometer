// Package execx runs external commands with a timeout behind a fakeable interface.
// All hardware/telemetry probing MUST go through Runner so tests can use recorded outputs.
package execx

import (
	"bytes"
	"context"
	"fmt"
	"os/exec"
	"strings"
	"sync"
	"time"
)

// DefaultTimeout is the per-command timeout for probes (BENCHMARK_SPEC §2.1).
const DefaultTimeout = 3 * time.Second

type Runner interface {
	// Run executes name with args and returns stdout. Non-zero exit or timeout returns an error.
	Run(ctx context.Context, name string, args ...string) ([]byte, error)
	// LookPath reports whether a binary exists.
	LookPath(name string) (string, error)
}

// Real runs actual commands.
type Real struct{ Timeout time.Duration }

func (r Real) Run(ctx context.Context, name string, args ...string) ([]byte, error) {
	t := r.Timeout
	if t == 0 {
		t = DefaultTimeout
	}
	ctx, cancel := context.WithTimeout(ctx, t)
	defer cancel()
	var stdout, stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		return stdout.Bytes(), fmt.Errorf("%s %s: %w (stderr: %s)", name, strings.Join(args, " "), err, truncate(stderr.String(), 200))
	}
	return stdout.Bytes(), nil
}

func (Real) LookPath(name string) (string, error) { return exec.LookPath(name) }

// Fake returns canned outputs keyed by the full command line ("name arg1 arg2").
type Fake struct {
	mu      sync.Mutex
	Outputs map[string]string
	Errors  map[string]error
	Paths   map[string]bool // binaries that "exist"
	Calls   []string
}

func Key(name string, args ...string) string {
	return strings.TrimSpace(name + " " + strings.Join(args, " "))
}

func (f *Fake) Run(_ context.Context, name string, args ...string) ([]byte, error) {
	k := Key(name, args...)
	f.mu.Lock()
	f.Calls = append(f.Calls, k)
	f.mu.Unlock()
	if err, ok := f.Errors[k]; ok {
		return nil, err
	}
	if out, ok := f.Outputs[k]; ok {
		return []byte(out), nil
	}
	return nil, fmt.Errorf("fake: no output recorded for %q", k)
}

func (f *Fake) LookPath(name string) (string, error) {
	if f.Paths[name] {
		return "/fake/bin/" + name, nil
	}
	if _, ok := f.Outputs[name]; ok {
		return "/fake/bin/" + name, nil
	}
	return "", fmt.Errorf("fake: %s not found", name)
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
