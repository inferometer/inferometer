// Package execx runs external commands with a timeout behind a fakeable interface.
// All hardware/telemetry probing MUST go through Runner so tests can use recorded outputs.
package execx

import (
	"bytes"
	"context"
	"errors"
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

// outputWait is how long to wait for the output pipes after the command itself has ended or was killed. A child it
// left behind can hold them open for ever.
const outputWait = time.Second

func (r Real) Run(ctx context.Context, name string, args ...string) ([]byte, error) {
	return r.RunTimeout(ctx, r.Timeout, name, args...)
}

// RunTimeout is Run with an explicit deadline. Use it for probes that start a shell: a cold
// powershell.exe start plus module loading can exceed the 3 s default on a slow or scanned machine.
func (r Real) RunTimeout(ctx context.Context, timeout time.Duration, name string, args ...string) ([]byte, error) {
	t := timeout
	if t == 0 {
		t = DefaultTimeout
	}
	ctx, cancel := context.WithTimeout(ctx, t)
	defer cancel()
	var stdout, stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	cmd.WaitDelay = outputWait
	// ErrWaitDelay: the command succeeded, only a child of it still holds the pipes.
	if err := cmd.Run(); err != nil && !errors.Is(err, exec.ErrWaitDelay) {
		// Keep the command short: a -Command probe carries a whole script, and the error text is shown
		// in the user-facing detection note.
		return stdout.Bytes(), fmt.Errorf("%s %s: %w (stderr: %s)", name, truncate(strings.Join(args, " "), 120), err, truncate(stderr.String(), 200))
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
