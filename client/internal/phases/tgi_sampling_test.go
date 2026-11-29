package phases

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
)

// tgiFake is a strict TGI-style OpenAI-compatible server: it answers 400 when top_p (or top_k) is
// present and <= 0, and streams a short completion otherwise. It records every body and path.
type tgiFake struct {
	mu     sync.Mutex
	bad    int
	paths  map[string]int
	bodies []map[string]any
}

func (s *tgiFake) handler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"data":[{"id":"fake-tgi","object":"model","owned_by":"tgi","max_model_len":131072}]}`)
			return
		}
		if r.Method != http.MethodPost || (r.URL.Path != "/v1/chat/completions" && r.URL.Path != "/v1/completions") {
			w.WriteHeader(http.StatusNotFound)
			io.WriteString(w, `{"error":{"message":"no route"}}`)
			return
		}
		var b map[string]any
		if err := json.NewDecoder(r.Body).Decode(&b); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			io.WriteString(w, `{"error":{"message":"bad json"}}`)
			return
		}
		s.mu.Lock()
		s.paths[r.URL.Path]++
		s.bodies = append(s.bodies, b)
		s.mu.Unlock()

		for _, k := range []string{"top_p", "top_k"} {
			if v, ok := b[k]; ok {
				if f, ok := v.(float64); ok && f <= 0 {
					s.mu.Lock()
					s.bad++
					s.mu.Unlock()
					w.WriteHeader(http.StatusBadRequest)
					fmt.Fprintf(w, `{"error":{"message":"Input validation error: `+"`%s`"+` must be > 0.0"}}`, k)
					return
				}
			}
		}

		n := 1
		if v, ok := b["max_tokens"].(float64); ok && int(v) > 1 {
			n = int(v)
		}
		if n > 16 {
			n = 16 // the run does not need full-length replies; keep the test quick
		}
		promptTokens := 1 + len(fmt.Sprint(b["prompt"]))/4
		if msgs, ok := b["messages"].([]any); ok {
			promptTokens = 1
			for _, m := range msgs {
				if mm, ok := m.(map[string]any); ok {
					promptTokens += len(fmt.Sprint(mm["content"])) / 4
				}
			}
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`+"\n\n")
		for i := 0; i < n; i++ {
			time.Sleep(time.Millisecond) // distinct chunk timestamps: tg must be positive
			io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]}`+"\n\n")
		}
		fmt.Fprintf(w, `data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":%d,"completion_tokens":%d}}`+"\n\n", promptTokens, n)
		io.WriteString(w, "data: [DONE]\n\n")
	}
}

// A quick run against a TGI-style server that rejects top_p <= 0 must finish every request path
// (perf raw/chat, scenarios, oracle raw/chat) with zero 400s, and no serialised body may contain
// top_p: 0. This is the regression test for the dev-client bug that sent the GenRequest zero value.
func TestQuickRunAgainstStrictTGIServer(t *testing.T) {
	fake := &tgiFake{paths: map[string]int{}}
	srv := httptest.NewServer(fake.handler())
	defer srv.Close()

	f, ok := adapters.Get("generic")
	if !ok {
		t.Fatal("generic adapter not registered")
	}
	a := f(srv.URL, "fake-tgi", nil)
	run, err := runner.New(runner.Config{
		Adapter: a, Profile: schema.ProfileQuick, Clock: runner.RealClock, RunID: "tgi-sampling",
		Phases: map[string]runner.Phase{
			runner.P1: runner.StubPhase{Phase: runner.P1}, // no RAM microbench in this test
			runner.P6: Oracle{},                           // the real oracle phase
		},
	}).Run(context.Background())
	if err != nil {
		t.Fatalf("quick run: %v (warnings: %v)", err, run.Hardware.DetectionWarnings)
	}
	if run.Fidelity == nil || len(run.Fidelity.Oracle) == 0 {
		t.Fatalf("oracle phase produced no outputs (warnings: %v)", run.Hardware.DetectionWarnings)
	}

	fake.mu.Lock()
	defer fake.mu.Unlock()
	if fake.bad != 0 {
		t.Fatalf("strict TGI server rejected %d request(s) for top_p/top_k <= 0", fake.bad)
	}
	if fake.paths["/v1/chat/completions"] == 0 || fake.paths["/v1/completions"] == 0 {
		t.Fatalf("both chat and raw paths must be exercised: %v", fake.paths)
	}
	sawTopP := false
	for _, b := range fake.bodies {
		if v, ok := b["top_p"]; ok {
			f, _ := v.(float64)
			if f <= 0 {
				t.Fatalf("serialised body contains top_p: %v", v)
			}
			sawTopP = true
		}
		if v, ok := b["top_k"]; ok {
			f, _ := v.(float64)
			if f <= 0 {
				t.Fatalf("serialised body contains top_k: %v", v)
			}
		}
	}
	if !sawTopP {
		t.Fatal("oracle request did not carry top_p=1; the sampling path was not exercised")
	}
}
