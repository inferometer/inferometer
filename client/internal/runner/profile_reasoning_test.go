package runner

import (
	"context"
	"strings"
	"sync"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

// reasoningCapture records what the phases actually sent, not just the profile name.
type reasoningCapture struct {
	*fakeAdapter
	mu      sync.Mutex
	on      int
	off     int
	max     int
	overCap int
}

func (c *reasoningCapture) Complete(ctx context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	if len(r.Messages) > 0 && strings.Contains(r.Messages[0].Content, "Note 1: ") {
		return c.fakeAdapter.Complete(ctx, r) // the engine checks turn thinking off in every profile (TestChecksAllRight)
	}
	c.mu.Lock()
	if r.DisableThinking {
		c.off++
	} else {
		c.on++
	}
	if r.MaxTokens > c.max {
		c.max = r.MaxTokens
	}
	if r.MaxTokens > Profiles(schema.ProfileReasoning).MaxGenTokens {
		c.overCap++
	}
	c.mu.Unlock()
	return c.fakeAdapter.Complete(ctx, r)
}

func TestReasoningProfileKeepsThinkingOn(t *testing.T) {
	def := Profiles(schema.ProfileReasoning)
	if def.Name != schema.ProfileReasoning || def.MaxGenTokens <= 0 {
		t.Fatalf("bad reasoning profile: %+v", def)
	}
	for _, id := range []string{P6, P3b, P4} {
		if def.enabled(id) {
			t.Fatalf("reasoning profile must not run %s (oracle/depth/concurrency)", id)
		}
	}
	f, clk := newFake(3000, 80, 65536, 8)
	c := &reasoningCapture{fakeAdapter: f}
	run, err := New(Config{Adapter: c, Profile: schema.ProfileReasoning, Clock: clk, RunID: "reasoning-test"}).Run(context.Background())
	if err != nil {
		t.Logf("run err: %v", err)
	}
	if run.Profile != schema.ProfileReasoning {
		t.Fatalf("run profile = %q", run.Profile)
	}
	if c.on == 0 {
		t.Fatalf("no request left thinking on (on=%d off=%d)", c.on, c.off)
	}
	if c.off != 0 {
		t.Fatalf("%d requests still disabled thinking", c.off)
	}
	if c.overCap != 0 {
		t.Fatalf("%d requests exceeded the %d-token cap (max %d)", c.overCap, def.MaxGenTokens, c.max)
	}
}

func TestStandardProfileStillDisablesThinking(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	c := &reasoningCapture{fakeAdapter: f}
	_, err := New(Config{Adapter: c, Profile: schema.ProfileStandard, Clock: clk, RunID: "standard-test"}).Run(context.Background())
	if err != nil {
		t.Logf("run err: %v", err)
	}
	if c.on != 0 || c.off == 0 {
		t.Fatalf("standard profile: on=%d off=%d", c.on, c.off)
	}
}
