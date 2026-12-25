package qbench

import (
	"bytes"
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

// ErrPythonUnavailable means no working python3/python interpreter was found on PATH, so the
// code-execution items cannot be graded.
var ErrPythonUnavailable = errors.New("qbench: python3/python interpreter unavailable")

// Python is the timeout-bounded local executor used by HumanEval and the custom code tasks.
// Run returns ok=false with a short combined stdout/stderr snippet when the candidate program
// fails, times out or stops before its last line; err is non-nil only when the interpreter itself
// could not run the program (unavailable, temp file/start failure, or context cancellation).
type Python interface {
	Available() bool
	Run(ctx context.Context, program string, timeout time.Duration) (ok bool, output string, err error)
}

// Limits on one candidate program, applied where the system offers them.
const (
	pythonMemory   = 2 << 30  // bytes of address space (Unix) or committed memory (Windows)
	pythonFileSize = 16 << 20 // bytes in one written file (Unix)
	outputLimit    = 4096     // bytes kept of each output stream
)

// SystemPython runs candidate programs with python3 (falling back to python). Programs are model
// output and are untrusted, so the caller must have the user's permission before it calls Run.
//
// Each program gets a clean environment, an empty temporary folder as home and working directory,
// and limits on time, memory and output. That limits accidents. It is NOT a security sandbox: the
// program has the user's rights and can reach the network and the user's files.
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

// lookup finds an interpreter that really runs. A name on PATH is not enough: Windows has a "python3" that only opens
// the Store, and a pyenv shim needs the user's environment. So it asks each one for the real executable and then runs
// that the way candidates are run.
func (p *SystemPython) lookup() (string, error) {
	p.once.Do(func() {
		p.err = ErrPythonUnavailable
		for _, name := range []string{"python3", "python"} {
			found, err := exec.LookPath(name)
			if err != nil {
				continue
			}
			ctx, cancel := context.WithTimeout(context.Background(), PythonTimeout)
			out, err := exec.CommandContext(ctx, found, "-I", "-c", "import sys; print(sys.executable)").Output()
			cancel()
			real := strings.TrimSpace(string(out))
			if err != nil || !filepath.IsAbs(real) {
				continue
			}
			if ok, _, err := runProgram(context.Background(), real, "x = 1\n", PythonTimeout); ok && err == nil {
				p.path, p.err = real, nil
				return
			}
		}
	})
	return p.path, p.err
}

// Available reports whether an interpreter was found that runs a trivial program.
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
	return runProgram(ctx, path, program, timeout)
}

// limitScript sets the limits of its own process and then becomes the candidate program. The limits are Unix only;
// each is set on its own because a system may refuse one of them (macOS refuses the memory limit).
const limitScript = `import os, sys
try:
    import resource
    for name, value in (("RLIMIT_AS", %d), ("RLIMIT_FSIZE", %d), ("RLIMIT_CPU", %d), ("RLIMIT_CORE", 0)):
        try:
            resource.setrlimit(getattr(resource, name), (value, value))
        except (AttributeError, ValueError, OSError):
            pass
except ImportError:
    pass
os.execv(sys.executable, [sys.executable, "-I", "-B", "-X", "utf8", sys.argv[1]])
`

func runProgram(ctx context.Context, python, program string, timeout time.Duration) (bool, string, error) {
	rctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	dir, err := os.MkdirTemp("", "inferometer-qbench-")
	if err != nil {
		return false, "", fmt.Errorf("qbench python: temp dir: %w", err)
	}
	defer os.RemoveAll(dir)
	// The program is not in its own working directory, which starts empty.
	home, src := filepath.Join(dir, "home"), filepath.Join(dir, "candidate.py")
	if err := os.Mkdir(home, 0o700); err != nil {
		return false, "", fmt.Errorf("qbench python: temp dir: %w", err)
	}
	// Exit status 0 alone proves nothing: a program that calls exit() before the tests has it too. The last line prints a
	// random text, so only a program that got there succeeds.
	marker := "inferometer-end-" + rand.Text()
	program += "\nimport sys as _inferometer_sys\n_inferometer_sys.__stdout__.write(\"\\n" + marker + "\\n\")\n_inferometer_sys.__stdout__.flush()\n"
	if err := os.WriteFile(src, []byte(program), 0o600); err != nil {
		return false, "", fmt.Errorf("qbench python: write program: %w", err)
	}

	args := []string{"-I", "-B", "-X", "utf8", src}
	if runtime.GOOS != "windows" {
		args = []string{"-I", "-B", "-c", fmt.Sprintf(limitScript, pythonMemory, pythonFileSize, int(timeout.Seconds())+1), src}
	}
	cmd := exec.CommandContext(rctx, python, args...)
	cmd.Dir, cmd.Env = home, candidateEnv(home)
	configureProcess(cmd)
	cmd.Cancel = func() error { return killProcessGroup(cmd) }
	cmd.WaitDelay = 2 * time.Second
	stdout := &limitedBuffer{limit: outputLimit, marker: marker}
	stderr := &limitedBuffer{limit: outputLimit}
	cmd.Stdout = stdout
	cmd.Stderr = stderr

	if err = cmd.Start(); err == nil {
		release := limitProcess(cmd)
		err = cmd.Wait()
		_ = killProcessGroup(cmd) // whatever the program left running
		release()
	}
	text := strings.TrimSuffix(strings.Replace(stdout.String(), "\n"+marker+"\n", "", 1), "\n"+marker) + stderr.String()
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
	if !stdout.sawMarker() {
		return false, text + "\nthe program ended before its last line", nil
	}
	return true, text, nil
}

// candidateEnv is the whole environment of a candidate program: no API keys, no proxy settings, no user name.
func candidateEnv(home string) []string {
	env := []string{"HOME=" + home, "USERPROFILE=" + home, "TMPDIR=" + home, "TEMP=" + home, "TMP=" + home, "LANG=C.UTF-8"}
	for _, k := range []string{"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE"} { // Windows programs do not start without them
		if v := os.Getenv(k); v != "" {
			env = append(env, k+"="+v)
		}
	}
	return env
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
	// marker is looked for in everything written, also past limit; tail is the end of what was seen so far.
	marker string
	tail   []byte
	seen   bool
}

func (b *limitedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.limit <= 0 {
		b.limit = 4096
	}
	if b.marker != "" && !b.seen {
		b.tail = append(b.tail, p...)
		b.seen = bytes.Contains(b.tail, []byte(b.marker))
		if keep := len(b.marker) - 1; len(b.tail) > keep {
			b.tail = append([]byte(nil), b.tail[len(b.tail)-keep:]...)
		}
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

func (b *limitedBuffer) sawMarker() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.seen
}

func (b *limitedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return string(b.buf)
}
