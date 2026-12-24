package phases

import (
	"context"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
)

// contextGate limits the requests in flight by slot count and by context tokens. An engine may share one context
// between its slots (llama.cpp's unified KV cache), and n_ctx does not say whether it does. So the served context is
// treated as one pool: long prompts then run one after another, and short prompts still use every slot.
type contextGate struct {
	slots, pool int

	mu    sync.Mutex
	inUse int
	used  int
	free  chan struct{} // closed and replaced on every release
}

func newContextGate(slots, pool int) *contextGate {
	if slots < 1 {
		slots = 1
	}
	return &contextGate{slots: slots, pool: pool, free: make(chan struct{})}
}

// acquire waits until need tokens fit beside the running requests. A need above the pool runs alone.
func (g *contextGate) acquire(ctx context.Context, need int) (release func(), err error) {
	if need > g.pool {
		need = g.pool
	}
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		g.mu.Lock()
		if g.inUse < g.slots && g.used+need <= g.pool {
			g.inUse++
			g.used += need
			g.mu.Unlock()
			return func() {
				g.mu.Lock()
				g.inUse--
				g.used -= need
				close(g.free)
				g.free = make(chan struct{})
				g.mu.Unlock()
			}, nil
		}
		wait := g.free
		g.mu.Unlock()
		select {
		case <-wait:
		case <-ctx.Done():
		}
	}
}

const (
	// templateTokens is room for the chat template around a prompt.
	templateTokens = 64
	// countLongPrompt is the estimated size from which a prompt is counted with the engine's tokenizer.
	countLongPrompt = 1024
)

// promptTokens estimates the size of a prompt: the engine's tokenizer for a long one if it has one, else chars/4,
// which is on the high side for the suite's word-like text.
func promptTokens(ctx context.Context, ad adapters.Adapter, prompt string) int {
	est := len(prompt) / 4
	if est >= countLongPrompt && ad.Capabilities().Tokenize {
		tctx, cancel := context.WithTimeout(ctx, 30*time.Second)
		defer cancel()
		if n, ok, err := ad.Tokenize(tctx, prompt); err == nil && ok && n > 0 {
			est = n
		}
	}
	return est + templateTokens
}
