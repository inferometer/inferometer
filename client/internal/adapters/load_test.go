package adapters

import (
	"context"
	"errors"
	"net/http"
	"strconv"
	"strings"
	"testing"
)

func loadOf(t *testing.T, a Adapter) (Load, error) {
	t.Helper()
	lr, ok := a.(LoadReader)
	if !ok {
		t.Fatalf("%s does not implement LoadReader", a.Name())
	}
	return lr.Load(context.Background())
}

func TestLoadReaders(t *testing.T) {
	for _, tc := range []struct {
		name   string
		engine string
		routes func(t *testing.T) map[string]http.HandlerFunc
		want   Load
		err    error
	}{
		{"vllm gauges and counters", "vllm", func(t *testing.T) map[string]http.HandlerFunc {
			return map[string]http.HandlerFunc{"/metrics": fx(t, "vllm/metrics_load.txt", "text/plain")}
		}, Load{Running: 2, Waiting: 1, HaveGauges: true, Requests: 52, HaveRequests: true, GenTokens: 5000, HaveTokens: true}, nil},
		{"vllm without metrics endpoint", "vllm", func(t *testing.T) map[string]http.HandlerFunc { return nil }, Load{}, ErrLoadUnavailable},
		{"sglang prometheus", "sglang", func(t *testing.T) map[string]http.HandlerFunc {
			return map[string]http.HandlerFunc{"/metrics": fx(t, "sglang/metrics.txt", "text/plain")}
		}, Load{HaveGauges: true, Requests: 7, HaveRequests: true, GenTokens: 900, HaveTokens: true}, nil},
		{"llama.cpp metrics", "llama.cpp", func(t *testing.T) map[string]http.HandlerFunc {
			return map[string]http.HandlerFunc{"/metrics": fx(t, "llamacpp/metrics.txt", "text/plain")}
		}, Load{Running: 1, HaveGauges: true, GenTokens: 2048, HaveTokens: true}, nil},
		{"llama.cpp slots only", "llama.cpp", func(t *testing.T) map[string]http.HandlerFunc {
			return map[string]http.HandlerFunc{"/slots": fx(t, "llamacpp/slots.json", "application/json")}
		}, Load{Running: 1, HaveGauges: true}, nil},
		{"llama.cpp old slot state", "llama.cpp", func(t *testing.T) map[string]http.HandlerFunc {
			return map[string]http.HandlerFunc{"/slots": fx(t, "llamacpp/slots_old.json", "application/json")}
		}, Load{Running: 1, HaveGauges: true}, nil},
		{"llama.cpp neither", "llama.cpp", func(t *testing.T) map[string]http.HandlerFunc { return nil }, Load{}, ErrLoadUnavailable},
		{"ollama stamp", "ollama", ollamaRoutes, Load{Stamp: "2025-10-01T10:05:00Z"}, nil},
		{"lm studio has no load", "lmstudio", func(t *testing.T) map[string]http.HandlerFunc { return nil }, Load{}, ErrLoadUnavailable},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := fake(t, tc.routes(t))
			got, err := loadOf(t, mkAd(t, tc.engine, f.URL, ""))
			if tc.err != nil {
				if !errors.Is(err, tc.err) {
					t.Fatalf("err = %v, want %v", err, tc.err)
				}
				return
			}
			if err != nil || got != tc.want {
				t.Fatalf("got %+v (err %v), want %+v", got, err, tc.want)
			}
		})
	}
}

func TestPerfRequestKnobs(t *testing.T) {
	t.Run("vllm cache_salt and skip_special_tokens", func(t *testing.T) {
		f := fake(t, vllmRoutes(t))
		a := mkAd(t, "vllm", f.URL, "")
		_, err := a.Complete(context.Background(), GenRequest{Raw: true, Prompt: "p", MaxTokens: 4, IgnoreEOS: true, CacheSalt: "salt-1", KeepSpecialTokens: true})
		if err != nil {
			t.Fatal(err)
		}
		b := f.last("/v1/completions")
		if b["cache_salt"] != "salt-1" || b["skip_special_tokens"] != false || b["ignore_eos"] != true {
			t.Fatalf("body %v", b)
		}
		_, _ = a.Complete(context.Background(), GenRequest{Raw: true, Prompt: "p"})
		b = f.last("/v1/completions")
		if _, ok := b["cache_salt"]; ok {
			t.Fatal("cache_salt must be absent when unset")
		}
		if _, ok := b["skip_special_tokens"]; ok {
			t.Fatal("skip_special_tokens must be absent for non-perf requests")
		}
	})
	t.Run("sglang skip_special_tokens, no cache_salt", func(t *testing.T) {
		f := fake(t, map[string]http.HandlerFunc{
			"/v1/completions": fx(t, "vllm/completions_stream.sse", "text/event-stream"),
			"/v1/models":      fx(t, "sglang/models.json", "application/json"),
		})
		a := mkAd(t, "sglang", f.URL, "m")
		_, err := a.Complete(context.Background(), GenRequest{Raw: true, Prompt: "p", KeepSpecialTokens: true})
		if err != nil {
			t.Fatal(err)
		}
		if b := f.last("/v1/completions"); b["skip_special_tokens"] != false {
			t.Fatalf("body %v", b)
		}
	})
	t.Run("llama.cpp does not get skip_special_tokens", func(t *testing.T) {
		f := fake(t, llamaRoutes(t))
		a := mkAd(t, "llama.cpp", f.URL, "")
		_, _ = a.Complete(context.Background(), GenRequest{Raw: true, Prompt: "p", KeepSpecialTokens: true, CacheSalt: "s"})
		b := f.last("/v1/completions")
		if _, ok := b["skip_special_tokens"]; ok {
			t.Fatalf("body %v", b)
		}
		if _, ok := b["cache_salt"]; ok {
			t.Fatalf("body %v", b)
		}
	})
}

func TestCachedTokensSources(t *testing.T) {
	ctx := context.Background()
	t.Run("llama.cpp timings.cache_n", func(t *testing.T) {
		for _, tc := range []struct {
			fixture string
			want    int
		}{{"llamacpp/chat_stream.sse", 0}, {"llamacpp/chat_stream_cached.sse", 8}} {
			f := fake(t, map[string]http.HandlerFunc{"/v1/completions": fx(t, tc.fixture, "text/event-stream"), "/v1/models": fx(t, "llamacpp/models.json", "application/json")})
			// Even with cache_prompt:false, a response that reports cache_n > 0 must still be recorded:
			// detection is the self-check that the prevention actually worked.
			res, err := mkAd(t, "llama.cpp", f.URL, "").Complete(ctx, GenRequest{Raw: true, Prompt: "p", NoCache: true})
			if err != nil || res.CachedTokens == nil || *res.CachedTokens != tc.want {
				t.Fatalf("%s: cached %v err %v", tc.fixture, res.CachedTokens, err)
			}
			if b := f.last("/v1/completions"); b["cache_prompt"] != false {
				t.Fatalf("%s: cache_prompt not sent: %v", tc.fixture, b)
			}
		}
	})
	t.Run("openai usage details", func(t *testing.T) {
		f := fake(t, map[string]http.HandlerFunc{"/v1/completions": fx(t, "vllm/completions_cached.sse", "text/event-stream"), "/v1/models": fx(t, "vllm/models.json", "application/json")})
		res, err := mkAd(t, "vllm", f.URL, "").Complete(ctx, GenRequest{Raw: true, Prompt: "p"})
		if err != nil || res.CachedTokens == nil || *res.CachedTokens != 96 {
			t.Fatalf("cached %v err %v", res.CachedTokens, err)
		}
	})
	t.Run("engine reporting nothing stays unverified", func(t *testing.T) {
		f := fake(t, vllmRoutes(t))
		res, err := mkAd(t, "vllm", f.URL, "").Complete(ctx, GenRequest{Raw: true, Prompt: "p"}) // not solo: no counter fallback
		if err != nil || res.CachedTokens != nil {
			t.Fatalf("cached %v err %v", res.CachedTokens, err)
		}
	})
	t.Run("vllm solo request uses prefix cache counter delta", func(t *testing.T) {
		hits := 100.0
		routes := vllmRoutes(t)
		routes["/metrics"] = func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte("vllm:prefix_cache_hits_total{engine=\"0\"} " + formatF(hits) + "\n"))
		}
		inner := routes["/v1/completions"]
		routes["/v1/completions"] = func(w http.ResponseWriter, r *http.Request) { hits += 64; inner(w, r) }
		f := fake(t, routes)
		res, err := mkAd(t, "vllm", f.URL, "").Complete(ctx, GenRequest{Raw: true, Prompt: "p", SoloRequest: true})
		if err != nil || res.CachedTokens == nil || *res.CachedTokens != 64 {
			t.Fatalf("cached %v err %v", res.CachedTokens, err)
		}
	})
}

func TestVLLMPrefixCacheHitsPrefersNewName(t *testing.T) {
	for _, tc := range []struct {
		name, metrics string
		want          float64
		ok            bool
	}{
		{"both names: newer only", "vllm:prefix_cache_hits_total{engine=\"0\"} 64\nvllm:gpu_prefix_cache_hits_total{engine=\"0\"} 64\n", 64, true},
		{"new name only", "vllm:prefix_cache_hits_total 10\n", 10, true},
		{"old name only", "vllm:gpu_prefix_cache_hits_total 7\n", 7, true},
		{"neither", "vllm:num_requests_running 0\n", 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			routes := vllmRoutes(t)
			routes["/metrics"] = func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write([]byte(tc.metrics)) }
			f := fake(t, routes)
			a := mkAd(t, "vllm", f.URL, "").(*vllm)
			got, ok := a.prefixCacheHits(context.Background())
			if got != tc.want || ok != tc.ok {
				t.Fatalf("got %v %v", got, ok)
			}
		})
	}
}

func TestDeclarativeLoadAvailability(t *testing.T) {
	for _, tc := range []struct {
		engine string
		want   bool
	}{{"llama.cpp", true}, {"lmstudio", false}, {"koboldcpp", false}, {"tabbyapi", false}, {"generic", false}} {
		f, ok := Get(tc.engine)
		if !ok {
			t.Logf("engine %q not registered; skipped", tc.engine)
			continue
		}
		ad := f("http://x", "m", nil)
		if got := LoaderFor(ad) != nil; got != tc.want {
			t.Errorf("%s: has loader %v, want %v", tc.engine, got, tc.want)
		}
	}
	for _, name := range []string{"vllm", "ollama"} {
		f, _ := Get(name)
		if LoaderFor(f("http://x", "m", nil)) == nil {
			t.Errorf("%s must keep its load reader", name)
		}
	}
}

func formatF(f float64) string {
	return string(appendFloat(nil, f))
}

func appendFloat(b []byte, f float64) []byte {
	return []byte(strconv.FormatFloat(f, 'f', -1, 64))
}

// TestCacheControlPerAdapter is the table-driven audit of every adapter that has a prompt-cache knob:
// each perf request must carry the engine's cache-control field, and the capability must say which kind
// of control it is (BENCHMARK_SPEC §5).
func TestCacheControlPerAdapter(t *testing.T) {
	for _, tc := range []struct {
		engine string
		routes func(t *testing.T) map[string]http.HandlerFunc
		path   string
		want   map[string]any
		absent []string
		caps   string
	}{
		{
			engine: "llama.cpp", routes: llamaRoutes, path: "/v1/completions",
			want: map[string]any{"cache_prompt": false}, absent: []string{"cache_salt"}, caps: "toggle",
		},
		{
			engine: "koboldcpp",
			routes: func(t *testing.T) map[string]http.HandlerFunc {
				return map[string]http.HandlerFunc{
					"/v1/completions": fx(t, "llamacpp/chat_stream.sse", "text/event-stream"),
					"/v1/models":      fx(t, "sglang/models.json", "application/json"),
					"/api/extra/perf": fx(t, "koboldcpp/perf.json", "application/json"),
				}
			},
			path: "/v1/completions", want: map[string]any{"cache_prompt": false}, caps: "toggle",
		},
		{
			engine: "vllm", routes: vllmRoutes, path: "/v1/completions",
			want: map[string]any{"cache_salt": "salt-1"}, absent: []string{"cache_prompt"}, caps: "salt",
		},
		{
			engine: "sglang",
			routes: func(t *testing.T) map[string]http.HandlerFunc {
				return map[string]http.HandlerFunc{
					"/v1/completions": fx(t, "vllm/completions_stream.sse", "text/event-stream"),
					"/v1/models":      fx(t, "sglang/models.json", "application/json"),
				}
			},
			path: "/v1/completions", want: map[string]any{"cache_salt": "salt-1"}, absent: []string{"cache_prompt"}, caps: "salt",
		},
	} {
		t.Run(tc.engine, func(t *testing.T) {
			f := fake(t, tc.routes(t))
			a := mkAd(t, tc.engine, f.URL, "")
			if got := a.Capabilities().CacheControl; got != tc.caps {
				t.Fatalf("CacheControl = %q, want %q", got, tc.caps)
			}
			if _, err := a.Complete(context.Background(), GenRequest{Raw: true, Prompt: "p", MaxTokens: 4, NoCache: true, CacheSalt: "salt-1"}); err != nil {
				t.Fatal(err)
			}
			b := f.last(tc.path)
			for k, want := range tc.want {
				if b[k] != want {
					t.Fatalf("%s: body[%q] = %v, want %v (body %v)", tc.engine, k, b[k], want, b)
				}
			}
			for _, k := range tc.absent {
				if _, ok := b[k]; ok {
					t.Fatalf("%s: body must not carry %q (body %v)", tc.engine, k, b)
				}
			}
		})
	}
}

func TestResidentCacheEnginesNeedLaunchFlags(t *testing.T) {
	for _, tc := range []struct {
		engine string
		want   []string
		buster string
	}{
		{"strata", []string{"--conversation-cache-slots", "0", "--prompt-cache", "0"}, ""},
		{"polystrata", []string{"--conversation-cache-slots", "0", "--prompt-cache", "0"}, ""},
		{"rustingstrata", []string{"--cache-ram", "0"}, "nonce"},
	} {
		t.Run(tc.engine, func(t *testing.T) {
			a := mkAd(t, tc.engine, "http://127.0.0.1:1", "")
			c := a.Capabilities()
			if c.CacheControl != "launch" {
				t.Fatalf("CacheControl = %q, want launch", c.CacheControl)
			}
			if strings.Join(c.CacheDisableArgs, " ") != strings.Join(tc.want, " ") {
				t.Fatalf("CacheDisableArgs = %v, want %v", c.CacheDisableArgs, tc.want)
			}
			if c.CacheBuster != tc.buster {
				t.Fatalf("CacheBuster = %q, want %q", c.CacheBuster, tc.buster)
			}
		})
	}
}
