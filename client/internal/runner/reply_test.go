package runner

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

type tokenizer struct {
	adapters.Adapter
	n  int
	ok bool
}

func (z tokenizer) Tokenize(context.Context, string) (int, bool, error) { return z.n, z.ok, nil }

func reply(chunks, said int) adapters.GenResult {
	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	r := adapters.GenResult{T0: t0, PromptTokens: 32, CompletionTokens: said, Text: "some text"}
	for i := range chunks {
		r.Chunks = append(r.Chunks, adapters.ChunkMark{At: t0.Add(time.Second + time.Duration(i)*10*time.Millisecond), Tokens: 1})
	}
	r.TFirst, r.TLast = r.Chunks[0].At, r.Chunks[chunks-1].At
	return r
}

func TestTokenCountAboveMaxTokens(t *testing.T) {
	req := adapters.GenRequest{MaxTokens: 128}
	for _, c := range []struct {
		name         string
		chunks, said int
		tok          tokenizer
		want         int
		usable       bool
	}{
		{"count within the limit", 64, 128, tokenizer{}, 128, true}, // several tokens per chunk are normal with drafting
		{"doubled, one token per chunk", 128, 256, tokenizer{}, 128, true},
		{"doubled, engine has a tokenizer", 60, 256, tokenizer{n: 127, ok: true}, 127, true},
		{"really wrote more than asked", 200, 200, tokenizer{n: 200, ok: true}, 200, true},
		{"doubled, no way to count", 60, 256, tokenizer{}, 60, false},
		{"tokenizer agrees with nothing", 60, 256, tokenizer{n: 900, ok: true}, 60, false},
	} {
		in := reply(c.chunks, c.said)
		in.Native = &adapters.NativeTimings{GenTokens: c.said, GenMs: 1000, TGTokPerSec: float64(c.said)}
		out := checkReply(context.Background(), c.tok, req, in)
		if out.CompletionTokens != c.want || (out.CountIssue == "") != c.usable {
			t.Errorf("%s: %d tokens, issue %q; want %d, usable %v", c.name, out.CompletionTokens, out.CountIssue, c.want, c.usable)
		}
		rep, smp := MeasureSamples(out, MeasureOpts{Kind: "tg", Requested: 128})
		if _, tg := Reported(rep); (tg > 0) != c.usable || c.said > 128 && rep.TGNative != nil {
			t.Errorf("%s: decode rate %v, native %v", c.name, tg, rep.TGNative)
		}
		if !c.usable && len(nativeIssues([]Samples{smp}, "tg")) != 1 {
			t.Errorf("%s: no reason recorded", c.name)
		}
	}
}

func TestImpossibleCountsAreDropped(t *testing.T) {
	neg, r := -5, reply(4, -3)
	r.PromptTokens, r.CachedTokens = 1<<40, &neg
	r.Logprobs = []adapters.TokenTop{{Token: "a", Logprob: 1e-7, Top: []schema.TokenLogprob{{T: "a", LP: 1e-7}}}}
	r = checkReply(context.Background(), tokenizer{}, adapters.GenRequest{MaxTokens: 8}, r)
	if r.PromptTokens != 0 || r.CompletionTokens != 0 || r.CachedTokens != nil {
		t.Errorf("prompt %d, completion %d, cached %v", r.PromptTokens, r.CompletionTokens, r.CachedTokens)
	}
	if len(r.Logprobs) != 1 || r.Logprobs[0].Logprob != 0 || r.Logprobs[0].Top[0].LP != 0 {
		t.Errorf("a rounding error above 0 must become 0: %+v", r.Logprobs)
	}
	if got := checkLogprobs([]adapters.TokenTop{{Logprob: -1}, {Logprob: 2}}); got != nil {
		t.Errorf("a probability above 1 was kept: %+v", got)
	}
}

// Replies that end after a few tokens are measured again with another prompt, and never published as a speed.
func TestDecodeRepsThatEndEarly(t *testing.T) {
	short := func(calls ...int) func(int, adapters.GenResult) adapters.GenResult {
		return func(call int, r adapters.GenResult) adapters.GenResult {
			for _, c := range calls {
				if c == call || c == 0 {
					r.Chunks, r.CompletionTokens = r.Chunks[:5], 5
					r.TLast = r.Chunks[4].At
				}
			}
			return r
		}
	}
	for _, c := range []struct {
		name  string
		edit  func(int, adapters.GenResult) adapters.GenResult
		reps  int
		speed bool
		warn  string
	}{
		{"all full", short(), 3, true, ""},
		{"one short", short(2), 4, true, "ended early"},
		{"all short", short(0), 5, false, "5 of 128 tokens"},
	} {
		f, _ := newFake(3000, 80, 65536, 1)
		env, _ := perfEnv(t, f, schema.ProfileStandard)
		env.Adapter = &editReply{Adapter: env.Adapter, edit: c.edit}
		if err := env.runPerfItem(context.Background(), perfItem(t, schema.ProfileStandard, "tg128"), 3); err != nil {
			t.Fatal(err)
		}
		pr := env.Run.Perf[0]
		if len(pr.Reps) != c.reps || (pr.TG != nil) != c.speed || (pr.Skipped == nil) != c.speed {
			t.Errorf("%s: %d reps, tg %+v, skipped %v", c.name, len(pr.Reps), pr.TG, pr.Skipped)
		}
		if c.speed && (pr.TG.N != 3 || pr.TG.Median < 75 || pr.TG.Median > 85) {
			t.Errorf("%s: %+v, want 3 samples near 80 tok/s", c.name, pr.TG)
		}
		if w := fmt.Sprint(env.Run.Hardware.DetectionWarnings); c.warn == "" && w != "[]" || !strings.Contains(w, c.warn) {
			t.Errorf("%s: warnings %s", c.name, w)
		}
	}
}

func TestConcurrencyWithShortRepliesIsNotPublished(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 2)
	f.shortBy = 250
	run := doRun(t, f, clk, schema.ProfileStandard)
	if len(run.Concurrency) == 0 {
		t.Fatal("no concurrency entry")
	}
	for _, c := range run.Concurrency {
		if c.Skipped == nil {
			t.Errorf("c=%d published %v tok/s from replies of 6 tokens", c.C, c.AggTG)
		}
	}
}

type editReply struct {
	adapters.Adapter
	calls int
	edit  func(int, adapters.GenResult) adapters.GenResult
}

func (e *editReply) Complete(ctx context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	res, err := e.Adapter.Complete(ctx, r)
	e.calls++
	return e.edit(e.calls, res), err
}

func TestDraftingFromLaunchFlags(t *testing.T) {
	e := &Env{Run: &schema.Run{Engine: schema.EngineInfo{Flags: map[string]any{"spec_decoding": true}}}}
	if !e.drafting() {
		t.Error("drafting in the launch command was missed")
	}
	if e.Run.Engine.Flags = nil; e.drafting() {
		t.Error("drafting without any sign of it")
	}
}
