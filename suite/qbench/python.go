package qbench

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// ErrPythonUnavailable means no python3/python interpreter could be found on PATH, so the
// code-execution items cannot be graded.
var ErrPythonUnavailable = errors.New("qbench: python3/python interpreter unavailable")

// Python is the timeout-bounded local executor used by HumanEval and the custom code tasks.
// Run returns ok=false with a short combined stdout/stderr snippet when the candidate program
// exits non-zero or times out; err is non-nil only when the interpreter itself could not run
// the program (unavailable, temp file/start failure, or context cancellation).
type Python interface {
	Available() bool
	Run(ctx context.Context, program string, timeout time.Duration) (ok bool, output string, err error)
}

// SystemPython runs candidate programs with python3 (falling back to python) in an isolated
// per-run temporary directory. Programs are model output and are untrusted: execution is
// bounded by a timeout and output limit, but it is NOT a security sandbox (no network/FS
// isolation) and runs with the user's privileges.
type SystemPython struct {
	once sync.Once
	path string
	err  error
}

func NewSystemPython() *SystemPython { return &SystemPython{} }

// SystemPythonOr returns py when non-nil, otherwise a SystemPython resolver.
func SystemPythonOr(py Python) Python {
	if py != nil {
		return py
	}
	return NewSystemPython()
}

func (p *SystemPython) lookup() (string, error) {
	p.once.Do(func() {
		for _, name := range []string{"python3", "python"} {
			// Being on PATH is not enough: Windows has a python3.exe that only opens the Store. Every program would
			// then fail and count as a wrong answer.
			if path, err := exec.LookPath(name); err == nil && startsPython(path) {
				p.path = path
				return
			}
		}
		p.err = ErrPythonUnavailable
	})
	return p.path, p.err
}

func startsPython(path string) bool {
	ctx, cancel := context.WithTimeout(context.Background(), PythonTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, path, "-I", "-c", "print(1)")
	cmd.WaitDelay = time.Second
	out, err := cmd.Output()
	return err == nil && strings.TrimSpace(string(out)) == "1"
}

func (p *SystemPython) Available() bool {
	_, err := p.lookup()
	return err == nil
}

func (p *SystemPython) Run(ctx context.Context, program string, timeout time.Duration) (bool, string, error) {
	path, err := p.lookup()
	if err != nil {
		return false, "", ErrPythonUnavailable
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return false, "", err
	}
	if timeout <= 0 {
		timeout = PythonTimeout
	}
	rctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	dir, err := os.MkdirTemp("", "inferometer-qbench-")
	if err != nil {
		return false, "", fmt.Errorf("qbench python: temp dir: %w", err)
	}
	defer os.RemoveAll(dir)
	src := filepath.Join(dir, "candidate.py")
	if err := os.WriteFile(src, []byte(program), 0o600); err != nil {
		return false, "", fmt.Errorf("qbench python: write program: %w", err)
	}

	cmd := exec.CommandContext(rctx, path, "-I", src)
	cmd.Dir = dir
	configureProcess(cmd)
	cmd.Cancel = func() error { return killProcessGroup(cmd) }
	cmd.WaitDelay = 2 * time.Second
	stdout := &limitedBuffer{limit: 4096}
	stderr := &limitedBuffer{limit: 4096}
	cmd.Stdout = stdout
	cmd.Stderr = stderr

	err = cmd.Run()
	text := stdout.String() + stderr.String()
	if ctx.Err() != nil {
		return false, text, ctx.Err()
	}
	if errors.Is(rctx.Err(), context.DeadlineExceeded) {
		return false, "timeout", nil
	}
	if err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			return false, text, nil
		}
		if errors.Is(err, exec.ErrNotFound) || errors.Is(err, os.ErrNotExist) {
			return false, text, ErrPythonUnavailable
		}
		return false, text, fmt.Errorf("qbench python: %w", err)
	}
	return true, text, nil
}

// runPython mirrors qbench's run_python helper: execute program with a timeout and return the
// exit status plus at most the first 400 output characters. Context cancellation is propagated
// as err; missing Python is ErrPythonUnavailable; candidate failures/timeouts are plain wrong.
func runPython(ctx context.Context, py Python, program string, timeout time.Duration) (bool, string, error) {
	if py == nil || !py.Available() {
		return false, "", ErrPythonUnavailable
	}
	if err := ctx.Err(); err != nil {
		return false, "", err
	}
	ok, out, err := py.Run(ctx, program, timeout)
	if err != nil {
		if errors.Is(err, ErrPythonUnavailable) {
			return false, "", ErrPythonUnavailable
		}
		return false, "", err
	}
	if err := ctx.Err(); err != nil {
		return false, "", err
	}
	return ok, headRunes(out, 400), nil
}

type limitedBuffer struct {
	mu    sync.Mutex
	buf   []byte
	limit int
}

func (b *limitedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.limit <= 0 {
		b.limit = 4096
	}
	if rem := b.limit - len(b.buf); rem > 0 {
		if len(p) > rem {
			b.buf = append(b.buf, p[:rem]...)
		} else {
			b.buf = append(b.buf, p...)
		}
	}
	return len(p), nil
}

func (b *limitedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return string(b.buf)
}
