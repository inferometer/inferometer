package runner

import (
	"context"
	"sync"
	"sync/atomic"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
)

// busyAdapter wraps an Adapter and measures engine-busy wall time: the union of intervals during which
// at least one request (generation or tokenize) is in flight, across every phase.
type busyAdapter struct {
	adapters.Adapter
	mu       sync.Mutex
	inflight int
	since    time.Time
	total    time.Duration

	// Client-side request accounting for foreign-traffic checks (BENCHMARK_SPEC §6.6): completions sent, and
	// generated tokens the engine reported back. Tokenize calls are not counted (engines do not count them).
	sent      int64
	genTokens int64
	completes int  // completions currently in flight
	drafted   bool // the engine reported draft counts for a request

	// sequential is true only while a phase that strictly sends one request at a time runs (the perf sweep).
	// Elsewhere (concurrency, tasks, scenarios) another request can start between the "solo" check and the
	// engine-global counter read, so no request is ever marked SoloRequest.
	sequential atomic.Bool
}

// Counts returns how many completions this client has sent and how many generated tokens came back.
func (b *busyAdapter) Counts() (sent, genTokens int64) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.sent, b.genTokens
}

func (b *busyAdapter) begin() {
	b.mu.Lock()
	if b.inflight == 0 {
		b.since = time.Now()
	}
	b.inflight++
	b.mu.Unlock()
}

func (b *busyAdapter) end() {
	b.mu.Lock()
	b.inflight--
	if b.inflight == 0 {
		b.total += time.Since(b.since)
	}
	b.mu.Unlock()
}

func (b *busyAdapter) Complete(ctx context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	b.begin()
	defer b.end()
	b.mu.Lock()
	b.sent++
	b.completes++
	// Only a request that is alone on the engine may be attributed engine-global counters (prefix-cache hits).
	req.SoloRequest = b.sequential.Load() && b.completes == 1
	b.mu.Unlock()
	res, err := b.Adapter.Complete(ctx, req)
	b.mu.Lock()
	b.completes--
	b.genTokens += int64(completionTokens(res))
	b.drafted = b.drafted || res.Draft != nil
	b.mu.Unlock()
	return res, err
}

// Drafted reports whether the engine has reported draft counts for any request of this run.
func (b *busyAdapter) Drafted() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.drafted
}

func (b *busyAdapter) Tokenize(ctx context.Context, text string) (int, bool, error) {
	b.begin()
	defer b.end()
	return b.Adapter.Tokenize(ctx, text)
}

// Busy returns the accumulated busy time.
func (b *busyAdapter) Busy() time.Duration {
	b.mu.Lock()
	defer b.mu.Unlock()
	t := b.total
	if b.inflight > 0 {
		t += time.Since(b.since)
	}
	return t
}
