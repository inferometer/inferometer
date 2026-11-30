package telemetry

import (
	"context"
	"fmt"
	"io"
	"os/exec"
	"strings"
)

// StreamCmd starts a long-running command and exposes its stdout as a stream.
// execx.Runner is request/response only, so persistent samplers (nvidia-smi -lms) need this.
// Closing the returned reader terminates the command.
type StreamCmd interface {
	Stream(ctx context.Context, name string, args ...string) (io.ReadCloser, error)
}

// ExecStream is the real StreamCmd backed by os/exec.
type ExecStream struct{}

type procReader struct {
	io.ReadCloser
	cmd    *exec.Cmd
	cancel context.CancelFunc
}

func (p *procReader) Close() error {
	p.cancel()
	err := p.ReadCloser.Close()
	_ = p.cmd.Wait()
	return err
}

func (ExecStream) Stream(ctx context.Context, name string, args ...string) (io.ReadCloser, error) {
	ctx, cancel := context.WithCancel(ctx)
	cmd := exec.CommandContext(ctx, name, args...)
	out, err := cmd.StdoutPipe()
	if err != nil {
		cancel()
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	if err := cmd.Start(); err != nil {
		cancel()
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return &procReader{out, cmd, cancel}, nil
}

// FakeStream serves canned output (or a caller-controlled pipe) for tests.
type FakeStream struct {
	Output  string                        // returned as a finite stream when Open is nil
	Outputs map[string]string             // optional per-command output, keyed by command name
	Open    func() (io.ReadCloser, error) // optional custom source
	Calls   []string
}

func (f *FakeStream) Stream(_ context.Context, name string, args ...string) (io.ReadCloser, error) {
	f.Calls = append(f.Calls, name)
	if f.Open != nil {
		return f.Open()
	}
	if out, ok := f.Outputs[name]; ok {
		return io.NopCloser(strings.NewReader(out)), nil
	}
	return io.NopCloser(strings.NewReader(f.Output)), nil
}
