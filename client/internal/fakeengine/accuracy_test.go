package fakeengine

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

// TestLengthAccuracy prints how far a reply's measured speed is from the engine's real one, by reply length. It is the
// evidence behind schema.MinTimedTokens. Run it with FAKEENGINE_TABLE=1; it takes about a minute.
func TestLengthAccuracy(t *testing.T) {
	if os.Getenv("FAKEENGINE_TABLE") == "" {
		t.Skip("set FAKEENGINE_TABLE=1")
	}
	f, _ := adapters.Get("llama.cpp")
	accept := map[string]float64{schema.TextProse: 0.4, schema.TextCode: 0.6, schema.TextJSON: 0.85}
	for _, m := range []struct {
		name string
		cfg  Config
	}{
		{"no drafting", Config{Step: 5 * time.Millisecond}},
		{"draft 4, chunk per token", Config{Step: 10 * time.Millisecond, DraftMax: 4, Accept: accept}},
		{"draft 8, chunk per token", Config{Step: 10 * time.Millisecond, DraftMax: 8, Accept: accept}},
		{"draft 4, chunk per step", Config{Step: 10 * time.Millisecond, DraftMax: 4, Accept: accept, MergeSteps: true}},
		{"draft 4, first chunk is a step", Config{Step: 10 * time.Millisecond, DraftMax: 4, Accept: accept, MergeSteps: true, FirstStep: true}},
		{"draft 8, first chunk is a step", Config{Step: 10 * time.Millisecond, DraftMax: 8, Accept: accept, MergeSteps: true, FirstStep: true}},
	} {
		for _, n := range []int{8, 16, 32, 64, 128, 256} {
			const reps = 48
			errs, signed := make([]float64, reps), make([]float64, reps)
			var wg sync.WaitGroup
			sem := make(chan struct{}, 8)
			for i := range reps {
				wg.Add(1)
				sem <- struct{}{}
				go func() {
					defer wg.Done()
					defer func() { <-sem }()
					e := New(m.cfg)
					srv := httptest.NewServer(e)
					defer srv.Close()
					a := f(srv.URL, "", http.DefaultClient)
					r, err := a.Complete(context.Background(), adapters.GenRequest{MaxTokens: n,
						Messages: []adapters.Message{{Role: "user", Content: fmt.Sprintf("item %d: write JSON", i)}}})
					if err != nil {
						t.Error(err)
						return
					}
					got := float64(r.CompletionTokens-1) / r.TLast.Sub(r.TFirst).Seconds()
					signed[i] = got/e.Served()[0].Rate - 1
					errs[i] = math.Abs(signed[i])
				}()
			}
			wg.Wait()
			sort.Float64s(errs)
			sort.Float64s(signed)
			t.Logf("%s | %4d tokens | median %+5.1f%% | typical error %4.1f%% | 9 of 10 within %4.1f%%", m.name+strings.Repeat(" ", 32-len(m.name)), n,
				100*signed[reps/2], 100*errs[reps/2], 100*errs[reps*9/10])
		}
	}
}
