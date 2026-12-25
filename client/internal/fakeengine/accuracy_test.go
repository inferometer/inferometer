package fakeengine

import (
	"context"
	"fmt"
	"math"
	"net/http/httptest"
	"os"
	"sort"
	"testing"
	"testing/synctest"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

// TestLengthAccuracy compares the measured speed of replies with the engine's real one, by reply length. It is the
// evidence behind schema.MinTimedTokens. Time is virtual, so what is left is the error of the method: with drafting,
// tokens come in groups, and the first and last group of a short reply weigh a lot. FAKEENGINE_REAL=1 repeats it over
// real sockets and real time; do that on an idle machine only.
func TestLengthAccuracy(t *testing.T) {
	real := os.Getenv("FAKEENGINE_REAL") != ""
	const reps = 48
	accept := map[string]float64{schema.TextJSON: 0.85}
	step := 10 * time.Millisecond
	for _, m := range []struct {
		name string
		cfg  Config
	}{
		{"no drafting", Config{Step: step}},
		{"draft 4, chunk per token", Config{Step: step, DraftMax: 4, Accept: accept}},
		{"draft 8, chunk per token", Config{Step: step, DraftMax: 8, Accept: accept}},
		{"draft 4, chunk per step", Config{Step: step, DraftMax: 4, Accept: accept, MergeSteps: true}},
		{"draft 4, first chunk is a step", Config{Step: step, DraftMax: 4, Accept: accept, MergeSteps: true, FirstStep: true}},
		{"draft 8, first chunk is a step", Config{Step: step, DraftMax: 8, Accept: accept, MergeSteps: true, FirstStep: true}},
	} {
		for _, n := range []int{8, 16, 32, 64, 128, 256} {
			var signed []float64
			if real {
				signed = lengthErrors(t, m.cfg, n, reps, true)
			} else {
				synctest.Test(t, func(t *testing.T) { signed = lengthErrors(t, m.cfg, n, reps, false) })
			}
			errs := make([]float64, len(signed))
			for i, x := range signed {
				errs[i] = math.Abs(x)
			}
			sort.Float64s(errs)
			sort.Float64s(signed)
			typical, most := errs[reps/2], errs[reps*9/10]
			t.Logf("%-30s | %3d tokens | median %+5.1f%% | typical error %4.1f%% | 9 of 10 within %4.1f%%", m.name, n, 100*signed[reps/2], 100*typical, 100*most)
			if n == schema.MinTimedTokens && (typical > 0.08 || most > 0.15) {
				t.Errorf("%s: replies of %d tokens are off by %.0f%% typically and %.0f%% at worst", m.name, n, 100*typical, 100*most)
			}
		}
	}
}

// lengthErrors returns measured/real - 1 for replies of n tokens, one after another.
func lengthErrors(t *testing.T, cfg Config, n, reps int, real bool) []float64 {
	f, _ := adapters.Get("llama.cpp")
	e := New(cfg)
	url, hc := "http://fake", e.Client()
	if real {
		srv := httptest.NewServer(e)
		defer srv.Close()
		url, hc = srv.URL, srv.Client()
	}
	a := f(url, "", hc)
	out := make([]float64, reps)
	for i := range out {
		r, err := a.Complete(context.Background(), adapters.GenRequest{MaxTokens: n,
			Messages: []adapters.Message{{Role: "user", Content: fmt.Sprintf("item %d: write JSON", i)}}})
		if err != nil {
			t.Fatal(err)
		}
		if d := r.TLast.Sub(r.TFirst).Seconds(); d > 0 {
			out[i] = float64(r.CompletionTokens-1)/d/e.Served()[i].Rate - 1
		} else {
			out[i] = 1 // no time at all between the first and the last token
		}
	}
	return out
}
