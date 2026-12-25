package runner

import (
	"context"
	"sync"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/prompt"
	"github.com/inferometer/inferometer/schema"
)

// rawCapsAdapter overrides the fake's "empty means toggle" default so the empty-string case is testable.
type rawCapsAdapter struct {
	*fakeAdapter
	caps adapters.Caps
}

func (a rawCapsAdapter) Capabilities() adapters.Caps { return a.caps }

func TestCachePolicyFromCapabilities(t *testing.T) {
	for _, tc := range []struct {
		name  string
		caps  adapters.Caps
		wantF bool
	}{
		{"cache switch", adapters.Caps{CacheControl: "launch"}, false},
		{"no cache switch", adapters.Caps{CacheControl: "none"}, true},
		{"empty capability", adapters.Caps{}, true},
		{"launch plus nonce fallback", adapters.Caps{CacheControl: "launch", CacheBuster: cacheBusterNonce}, true},
		{"launch with another buster", adapters.Caps{CacheControl: "launch", CacheBuster: "salt"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, _ := newFake(3000, 80, 65536, 8)
			run := &schema.Run{}
			e := &Env{Adapter: rawCapsAdapter{fakeAdapter: f, caps: tc.caps}, Prompts: prompt.New(), Run: run, RunID: "test"}
			e.initCachePolicy()
			if e.nonceFallback != tc.wantF {
				t.Fatalf("nonceFallback = %v, want %v", e.nonceFallback, tc.wantF)
			}
			got := run.CacheBuster
			want := ""
			if tc.wantF {
				want = CacheBusterNonce
			}
			if got != want {
				t.Fatalf("cache_buster = %q, want %q", got, want)
			}
			// Repeated / concurrent initialisation must not rewrite the field with a different decision.
			var wg sync.WaitGroup
			for i := 0; i < 8; i++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					e.initCachePolicy()
				}()
			}
			wg.Wait()
			if run.CacheBuster != want {
				t.Fatalf("cache_buster changed to %q, want %q", run.CacheBuster, want)
			}
		})
	}
}

func TestCacheBusterConcurrentSends(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.cacheControl = "none"
	f.raw = false // chat path: also exercise the per-request system-prompt nonce
	run := &schema.Run{}
	e := &Env{Adapter: f, Prompts: prompt.New(), Clock: clk, Run: run, RunID: "test"}

	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, _, err := e.Send(context.Background(), "hello", 1, 4); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if run.CacheBuster != CacheBusterNonce {
		t.Fatalf("cache_buster = %q, want %q", run.CacheBuster, CacheBusterNonce)
	}
}

func TestMissingLaunchArgs(t *testing.T) {
	want := []string{"--conversation-cache-slots", "0", "--prompt-cache", "0", "--jinja"}
	for _, tc := range []struct {
		cmd     string
		missing int
	}{
		{"srv --prompt-cache 0 --conversation-cache-slots 0 --jinja", 0},
		{"srv --prompt-cache=0 --conversation-cache-slots=0 --jinja", 0},
		{"srv --prompt-cache=8 --conversation-cache-slots=0 --jinja", 2},
		{"srv --prompt-cache=0 --conversation-cache-slots 0", 1},
		{"", 5},
	} {
		if got := MissingLaunchArgs(tc.cmd, want); len(got) != tc.missing {
			t.Errorf("%q: missing %q, want %d entries", tc.cmd, got, tc.missing)
		}
	}
}
