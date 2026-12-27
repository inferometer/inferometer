package phases

import (
	"context"
	"sync"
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

// templateTokens is room for the start and the end that a chat template puts around a conversation.
const templateTokens = 64
