package orchestrator

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/manifest"
)

// LogLines is how many trailing engine output lines are kept.
const LogLines = 200

// Ring keeps the last N lines written to it. Safe for concurrent use.
type Ring struct {
	mu    sync.Mutex
	n     int
	lines []string
	part  string
}

func NewRing(n int) *Ring { return &Ring{n: n} }

func (r *Ring) Write(p []byte) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	s := r.part + string(p)
	parts := strings.Split(s, "\n")
	r.part = parts[len(parts)-1]
	if len(r.part) > 64<<10 {
		r.part = r.part[len(r.part)-(64<<10):]
	}
	for _, l := range parts[:len(parts)-1] {
		r.lines = append(r.lines, strings.TrimRight(l, "\r"))
	}
	if len(r.lines) > r.n {
		r.lines = append([]string(nil), r.lines[len(r.lines)-r.n:]...)
	}
	return len(p), nil
}

// Lines returns the buffered lines (including an unterminated last line).
func (r *Ring) Lines() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := append([]string(nil), r.lines...)
	if r.part != "" {
		out = append(out, r.part)
		if len(out) > r.n {
			out = out[len(out)-r.n:]
		}
	}
	return out
}

func (r *Ring) String() string { return strings.Join(r.Lines(), "\n") }

// FreePort picks a free TCP port on 127.0.0.1.
func FreePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}

// LaunchParams fill the launch template.
type LaunchParams struct {
	Model     string // path to model file or directory
	Port      int
	Ctx       int
	ExtraArgs string // sweep variant args, appended
	GPUVendor string // for docker GPU flags
	Store     string // {store}: the engine's private model store directory
}

// SplitArgs splits s on whitespace honoring single and double quotes.
func SplitArgs(s string) []string {
	var out []string
	var cur strings.Builder
	var q rune
	has := false
	for _, r := range s {
		switch {
		case q != 0:
			if r == q {
				q = 0
			} else {
				cur.WriteRune(r)
			}
		case r == '"' || r == '\'':
			q, has = r, true
		case r == ' ' || r == '\t' || r == '\n':
			if has || cur.Len() > 0 {
				out = append(out, cur.String())
				cur.Reset()
				has = false
			}
		default:
			cur.WriteRune(r)
		}
	}
	if has || cur.Len() > 0 {
		out = append(out, cur.String())
	}
	return out
}

// JoinArgs is the inverse of SplitArgs: one line, with arguments that contain spaces quoted so that a path stays one
// value.
func JoinArgs(argv []string) string {
	out := make([]string, len(argv))
	for i, a := range argv {
		if strings.ContainsAny(a, " \t") && !strings.Contains(a, `"`) {
			a = `"` + a + `"`
		}
		out[i] = a
	}
	return strings.Join(out, " ")
}

// DockerGPUFlags returns `docker run` flags exposing the GPU of the given vendor.
func DockerGPUFlags(vendor string) []string {
	switch vendor {
	case "nvidia":
		return []string{"--gpus", "all"}
	case "amd":
		return []string{"--device=/dev/kfd", "--device=/dev/dri", "--group-add", "video", "--security-opt", "seccomp=unconfined"}
	case "intel":
		return []string{"--device=/dev/dri"}
	}
	return nil
}

// ContainerName is the deterministic docker container name for a launch.
func ContainerName(e *manifest.Engine, port int) string {
	return "inferometer-" + safeName(e.ID) + "-" + strconv.Itoa(port)
}

func replacer(inst *Installed, p LaunchParams, model string) *strings.Replacer {
	tag, version := "", ""
	if inst.Release != nil {
		tag, version = inst.Release.Tag, inst.Release.Version
	}
	return strings.NewReplacer("{bin}", inst.Dir, "{exe}", inst.Exe, "{model}", model, "{store}", p.Store,
		"{port}", strconv.Itoa(p.Port), "{ctx}", strconv.Itoa(p.Ctx),
		"{tag}", tag, "{version}", version)
}

// BuildEnv expands the manifest's env map into sorted KEY=VALUE entries. Inside a container {model} is not meaningful
// for env values (they should not use it), so the host path is substituted as given.
func BuildEnv(inst *Installed, p LaunchParams) []string {
	e := inst.Engine
	if len(e.Env) == 0 {
		return nil
	}
	repl := replacer(inst, p, p.Model)
	keys := make([]string, 0, len(e.Env))
	for k := range e.Env {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]string, 0, len(keys))
	for _, k := range keys {
		out = append(out, k+"="+repl.Replace(e.Env[k]))
	}
	return out
}

// BuildCommand expands the launch template for an installed engine and returns argv.
// For docker engines the result is a complete `docker run` command line.
func BuildCommand(inst *Installed, p LaunchParams) ([]string, error) {
	e := inst.Engine
	model := p.Model
	var mount string
	if e.Install.Kind == manifest.KindDocker {
		cm := e.Install.ModelMount
		if cm == "" {
			cm = "/models"
		}
		fi, err := os.Stat(p.Model)
		if err == nil && !fi.IsDir() {
			mount = filepath.Dir(p.Model)
			model = cm + "/" + filepath.Base(p.Model)
		} else {
			mount = p.Model
			model = cm
		}
		mount = mount + ":" + cm + ":ro"
	}
	repl := replacer(inst, p, model)
	var args []string
	for _, a := range SplitArgs(e.Launch) {
		args = append(args, repl.Replace(a))
	}
	for _, a := range SplitArgs(p.ExtraArgs) {
		args = append(args, repl.Replace(a))
	}
	if len(args) == 0 {
		return nil, fmt.Errorf("engine %s: empty launch command", e.ID)
	}
	if e.Install.Kind != manifest.KindDocker {
		return args, nil
	}
	d := []string{"docker", "run", "--rm", "--init", "--name", ContainerName(e, p.Port),
		"-p", fmt.Sprintf("127.0.0.1:%d:%d", p.Port, p.Port), "-v", mount}
	d = append(d, DockerGPUFlags(p.GPUVendor)...)
	for _, kv := range BuildEnv(inst, p) {
		d = append(d, "-e", kv)
	}
	d = append(d, e.Install.DockerArgs...)
	d = append(d, inst.Image)
	return append(d, args...), nil
}

// Proc is a launched engine process (and its process group).
type Proc struct {
	cmd     *exec.Cmd
	done    chan struct{}
	err     error
	Log     *Ring
	Port    int
	cleanup []string // extra command run on Stop (docker stop)
	// StopGrace is how long Stop waits after SIGTERM before SIGKILL (default 10 s).
	StopGrace time.Duration
}

// Launch starts argv in its own process group, capturing combined output in a ring buffer.
func Launch(argv []string, port int, env []string) (*Proc, error) {
	if len(argv) == 0 {
		return nil, errors.New("empty command")
	}
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Env = append(os.Environ(), env...)
	setProcessGroup(cmd)
	pr, pw := io.Pipe()
	cmd.Stdout, cmd.Stderr = pw, pw
	p := &Proc{cmd: cmd, done: make(chan struct{}), Log: NewRing(LogLines), Port: port, StopGrace: 10 * time.Second}
	go func() { // drain
		sc := bufio.NewReaderSize(pr, 64<<10)
		_, _ = io.Copy(p.Log, sc)
	}()
	if err := cmd.Start(); err != nil {
		pw.Close()
		return nil, fmt.Errorf("start %s: %w", filepath.Base(argv[0]), err)
	}
	go func() {
		p.err = cmd.Wait()
		pw.Close()
		close(p.done)
	}()
	return p, nil
}

// LaunchEngine builds and launches inst for the given params.
func LaunchEngine(inst *Installed, lp LaunchParams) (*Proc, error) {
	argv, err := BuildCommand(inst, lp)
	if err != nil {
		return nil, err
	}
	var env []string
	if inst.Engine.Install.Kind != manifest.KindDocker { // docker gets -e flags from BuildCommand
		env = BuildEnv(inst, lp)
	}
	p, err := Launch(argv, lp.Port, env)
	if err != nil {
		return nil, err
	}
	if inst.Engine.Install.Kind == manifest.KindDocker {
		p.cleanup = []string{"docker", "stop", "-t", "5", ContainerName(inst.Engine, lp.Port)}
	}
	return p, nil
}

// PID is the launched process id (0 when the process was never started).
func (p *Proc) PID() int32 {
	if p == nil || p.cmd == nil || p.cmd.Process == nil {
		return 0
	}
	return int32(p.cmd.Process.Pid)
}

func (p *Proc) Done() <-chan struct{} { return p.done }

// Err returns the exit error once Done is closed (nil = exit status 0).
func (p *Proc) Err() error { return p.err }

// Exited reports whether the process has exited.
func (p *Proc) Exited() bool {
	select {
	case <-p.done:
		return true
	default:
		return false
	}
}

// Stop terminates the whole process tree: SIGTERM, then SIGKILL after StopGrace (Windows: kill tree).
func (p *Proc) Stop() {
	if p.cleanup != nil {
		_ = exec.Command(p.cleanup[0], p.cleanup[1:]...).Run()
	}
	if !p.Exited() {
		terminateGroup(p.cmd)
		grace := p.StopGrace
		if grace <= 0 {
			grace = 10 * time.Second
		}
		select {
		case <-p.done:
		case <-time.After(grace):
		}
	}
	killGroup(p.cmd) // also reaps stragglers whose leader already exited
	select {
	case <-p.done:
	case <-time.After(5 * time.Second):
	}
}

// ErrReadyTimeout is returned by WaitReady when the endpoint never became ready.
var ErrReadyTimeout = errors.New("engine did not become ready in time")

// ErrExitedEarly is returned by WaitReady when the process died first.
var ErrExitedEarly = errors.New("engine exited before becoming ready")

// WaitReady polls the ready probe until it succeeds, the process dies, ctx ends or the timeout passes.
// Zero interval = 250 ms.
func WaitReady(ctx context.Context, p *Proc, base string, r manifest.Ready, interval time.Duration) error {
	if interval <= 0 {
		interval = 250 * time.Millisecond
	}
	path, want := r.HTTPGet, r.ExpectStatus
	if path == "" {
		path = "/health"
	}
	if want == 0 {
		want = 200
	}
	timeout := time.Duration(r.TimeoutS) * time.Second
	if timeout <= 0 {
		timeout = 300 * time.Second
	}
	deadline := time.NewTimer(timeout)
	defer deadline.Stop()
	hc := &http.Client{Timeout: 2 * time.Second}
	tick := time.NewTicker(interval)
	defer tick.Stop()
	for {
		select {
		case <-p.done:
			return fmt.Errorf("%w: %v", ErrExitedEarly, p.err)
		default:
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(base, "/")+path, nil)
		if err != nil {
			return fmt.Errorf("ready probe %q: %w", path, err)
		}
		if resp, err := hc.Do(req); err == nil {
			resp.Body.Close()
			if resp.StatusCode == want {
				return nil
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-p.done:
			return fmt.Errorf("%w: %v", ErrExitedEarly, p.err)
		case <-deadline.C:
			return ErrReadyTimeout
		case <-tick.C:
		}
	}
}
