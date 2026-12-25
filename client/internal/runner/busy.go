package runner

import (
	"context"
	"sync"
	"sync/atomic"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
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
	completes int                 // completions currently in flight
	drafts    *schema.DraftCounts // sum over the replies that had draft counts; nil when none had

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
	if d := res.Draft; d != nil {
		if b.drafts == nil {
			b.drafts = &schema.DraftCounts{}
		}
		b.drafts.Offered += d.Offered
		b.drafts.Accepted += d.Accepted
	}
	b.mu.Unlock()
	return res, err
}

// Drafts returns the engine's draft counts over all replies of this run that had them. Some engines send zeros when
// nothing was drafted, so only a positive number is proof of drafting.
func (b *busyAdapter) Drafts() *schema.DraftCounts {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.drafts == nil {
		return nil
	}
	d := *b.drafts
	return &d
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
