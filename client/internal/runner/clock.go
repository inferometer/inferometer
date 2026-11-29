// Package runner executes the benchmark phases P0-P7 and produces a schema.Run
// (BENCHMARK_SPEC §1, §6, §10).
package runner

import (
	"context"
	"time"
)

// Clock is injectable so tests can simulate minutes of benchmarking in milliseconds.
type Clock interface{ Now() time.Time }

// Sleeper is implemented by clocks that can wait on their own time base (simulated clocks advance instead of
// blocking). Clocks without it are waited on in real time.
type Sleeper interface {
	Sleep(ctx context.Context, d time.Duration) error
}

func sleepReal(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

type realClock struct{}

func (realClock) Now() time.Time { return time.Now() }

// RealClock is the wall clock.
var RealClock Clock = realClock{}

type simKey struct{}

type simInfo struct {
	start time.Time
	conc  int
}

// withSim tells simulated adapters (tests only; real adapters ignore it) that a group of
// conc requests starts together at simulated time start.
func withSim(ctx context.Context, start time.Time, conc int) context.Context {
	return context.WithValue(ctx, simKey{}, simInfo{start, conc})
}

// SimFromContext returns the simulated group start and concurrency set by the runner.
func SimFromContext(ctx context.Context) (start time.Time, conc int, ok bool) {
	v, ok := ctx.Value(simKey{}).(simInfo)
	return v.start, v.conc, ok
}
