//go:build unix

package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/manifest"
)

// syncBuffer is a buffer that a test can read while the command still writes to it.
type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// compareFakes runs compare on two fake engines, which write the pid of a child process to <dir>/one.pid and two.pid.
func compareFakes(t *testing.T, dir, mode string, w *syncBuffer) error {
	t.Helper()
	bin := filepath.Join(dir, "fakeengine")
	if b, err := exec.Command("go", "build", "-o", bin, "../../internal/orchestrator/testdata/fakeengine").CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, b)
	}
	model := filepath.Join(dir, "tiny-model.gguf")
	if err := os.WriteFile(model, []byte("GGUF\x03\x00\x00\x00"), 0o644); err != nil {
		t.Fatal(err)
	}
	engine := func(id string) manifest.Engine {
		return manifest.Engine{ID: id, Engine: "fake" + id, Backend: "cpu", Install: manifest.Install{Kind: manifest.KindSystem},
			Launch: "{exe} --port {port} --model {model} --ctx {ctx} --mode " + mode + " --pidfile " + filepath.Join(dir, id+".pid"),
			Ready:  manifest.Ready{TimeoutS: 60}, Formats: []string{"gguf"}}
	}
	data, err := json.Marshal(manifest.Manifest{Version: 1, SuiteVersion: "1.0", Engines: []manifest.Engine{engine("one"), engine("two")}})
	if err != nil {
		t.Fatal(err)
	}
	pub, priv, _ := ed25519.GenerateKey(nil)
	mp := filepath.Join(dir, "manifest.json")
	if os.WriteFile(mp, data, 0o644) != nil || os.WriteFile(mp+".sig", []byte(manifest.Sign(data, priv)), 0o644) != nil {
		t.Fatal("manifest not written")
	}
	oldA, oldH, oldT, oldP := manifestAdapter, hardwareProbe, newTelemetry, extraPhases
	defer func() { manifestAdapter, hardwareProbe, newTelemetry, extraPhases = oldA, oldH, oldT, oldP }()
	hardwareProbe, newTelemetry, extraPhases = nil, nil, nil
	var calls atomic.Int32
	manifestAdapter = func(string) (adapters.Factory, bool) {
		return func(_, _ string, _ *http.Client) adapters.Adapter {
			return &interruptingAdapter{quickAdapter: quickAdapter{pp: 3000, tg: 80}, calls: &calls}
		}, true
	}
	return runCompare(context.Background(), strings.NewReader(""), w, compareOpts{model: model, profile: "quick", manifestSrc: mp,
		outDir: filepath.Join(dir, "out"), yes: true, engineBin: map[string]string{"one": bin, "two": bin}, key: pub, readyInterval: 20 * time.Millisecond})
}

// interruptingAdapter presses Ctrl-C in the middle of the benchmark.
type interruptingAdapter struct {
	quickAdapter
	calls *atomic.Int32
}

func (a *interruptingAdapter) Complete(ctx context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	if a.calls.Add(1) == 12 {
		_ = syscall.Kill(os.Getpid(), syscall.SIGINT)
		select {
		case <-ctx.Done():
		case <-time.After(20 * time.Second):
		}
	}
	if err := ctx.Err(); err != nil {
		return adapters.GenResult{}, err
	}
	return a.quickAdapter.Complete(ctx, r)
}

// engineGone waits until the process whose pid the fake engine wrote has ended.
func engineGone(t *testing.T, pidfile string) {
	t.Helper()
	b, err := os.ReadFile(pidfile)
	if err != nil {
		t.Fatalf("the engine never started: %v", err)
	}
	pid, err := strconv.Atoi(string(b))
	if err != nil || pid < 2 {
		t.Fatalf("pid %q", b)
	}
	for range 300 {
		// A killed child whose parent is gone may stay as a zombie until init collects it.
		stat, _ := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
		if syscall.Kill(pid, 0) != nil || strings.Contains(string(stat), ") Z ") {
			return
		}
		time.Sleep(100 * time.Millisecond)
	}
	_ = syscall.Kill(pid, syscall.SIGKILL)
	t.Error("the engine still runs after the comparison was stopped")
}

func TestCompareStopsOnCtrlCDuringARun(t *testing.T) {
	dir := t.TempDir()
	var w syncBuffer
	err := compareFakes(t, dir, "ok", &w)
	if !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v, want context.Canceled", err)
	}
	engineGone(t, filepath.Join(dir, "one.pid"))
	if _, err := os.Stat(filepath.Join(dir, "two.pid")); err == nil || strings.Contains(w.String(), "[2/2]") {
		t.Error("the second engine was started after Ctrl-C")
	}
	if strings.Contains(w.String(), "FAILED") {
		t.Errorf("stopping by hand was recorded as an engine failure:\n%s", w.String())
	}
	if b, err := os.ReadFile(filepath.Join(dir, "out", "one.run.json")); err == nil && strings.Contains(string(b), `"class": "crash"`) {
		t.Error("the stopped run is stored as a crash")
	}
}

func TestCompareStopsTheEngineWhileItLoads(t *testing.T) {
	for _, sig := range []syscall.Signal{syscall.SIGINT, syscall.SIGTERM} {
		dir := t.TempDir()
		var w syncBuffer
		go func() {
			for range 600 {
				if _, err := os.Stat(filepath.Join(dir, "one.pid")); err == nil {
					break
				}
				time.Sleep(50 * time.Millisecond)
			}
			time.Sleep(200 * time.Millisecond) // the pid file is written before the engine starts to "load"
			_ = syscall.Kill(os.Getpid(), sig)
		}()
		if err := compareFakes(t, dir, "slow", &w); !errors.Is(err, context.Canceled) {
			t.Errorf("%v: err = %v, want context.Canceled", sig, err)
		}
		engineGone(t, filepath.Join(dir, "one.pid"))
	}
}
