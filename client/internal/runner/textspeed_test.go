package runner

import (
	"context"
	"fmt"
	"math"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/fakeengine"
	"github.com/inferometer/inferometer/client/internal/prompt"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/textspeed"
)

var fakeAccept = map[string]float64{schema.TextProse: 0.3, schema.TextCode: 0.6, schema.TextJSON: 0.9}

// textEnv is an Env on a fake llama.cpp, as the runner would build it. Call it in a synctest bubble: time is virtual there.
func textEnv(t *testing.T, profile schema.Profile, cfg fakeengine.Config) (*Env, *fakeengine.Engine) {
	t.Helper()
	eng := fakeengine.New(cfg)
	f, ok := adapters.Get("llama.cpp")
	if !ok {
		t.Fatal("no llama.cpp adapter")
	}
	busy := &busyAdapter{Adapter: f("http://fake", "", eng.Client())}
	def := Profiles(profile)
	return &Env{Adapter: thinkingAdapter{Adapter: busy}, busy: busy, Prompts: prompt.New(), Clock: RealClock, RunID: "t",
		Run: &schema.Run{Profile: profile}, Planner: NewPlanner(RealClock, def), Profile: def, NCtx: 8192}, eng
}

func TestTextSpeedMatchesTheEngine(t *testing.T) {
	step := 20 * time.Millisecond
	for _, c := range []struct {
		name string
		cfg  fakeengine.Config
		// limit is the largest accepted difference from what the engine did.
		limit float64
	}{
		{"no drafting", fakeengine.Config{Step: step}, 0.03},
		{"drafting", fakeengine.Config{Step: step, DraftMax: 4, Accept: fakeAccept}, 0.05},
		{"drafting, one chunk per step, client clock", fakeengine.Config{Step: step, DraftMax: 4, Accept: fakeAccept, MergeSteps: true, HideTimings: true}, 0.05},
		{"drafting from the first token, client clock", fakeengine.Config{Step: step, DraftMax: 4, Accept: fakeAccept, FirstStep: true, HideTimings: true}, 0.05},
	} {
		t.Run(c.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				e, eng := textEnv(t, schema.ProfileFull, c.cfg)
				if err := (TextSpeedPhase{}).Run(context.Background(), e); err != nil {
					t.Fatal(err)
				}
				truth := eng.Served()
				if len(e.Run.TextSpeed) != 3 || len(truth) != 3 {
					t.Fatalf("%d results from %d requests, want 3", len(e.Run.TextSpeed), len(truth))
				}
				speed := map[string]float64{}
				for i, r := range e.Run.TextSpeed {
					if r.Skipped != nil || r.TG == nil {
						t.Fatalf("%s: skipped %v (%v)", r.Kind, r.Skipped, e.Run.Hardware.DetectionWarnings)
					}
					speed[r.Kind] = r.TG.Median
					off := r.TG.Median/truth[i].Rate - 1
					t.Logf("%s: measured %.1f, real %.1f tok/s (%+.1f%%, %s)", r.Kind, r.TG.Median, truth[i].Rate, 100*off, r.TimingSource)
					if r.Kind != truth[i].Kind || math.Abs(off) > c.limit {
						t.Errorf("%s: measured %.1f, the engine wrote %s at %.1f tok/s", r.Kind, r.TG.Median, truth[i].Kind, truth[i].Rate)
					}
					if r.GenTokens != textspeed.GenTokens || len(r.Reps) != 1 {
						t.Errorf("%s: %d tokens in %d replies", r.Kind, r.GenTokens, len(r.Reps))
					}
					if drafts := c.cfg.DraftMax > 0 && !c.cfg.HideTimings; (r.Draft != nil) != drafts {
						t.Errorf("%s: draft counts %+v, want some: %v", r.Kind, r.Draft, drafts)
					}
				}
				if spread := speed[schema.TextJSON] / speed[schema.TextProse]; c.cfg.DraftMax > 0 != (spread > 1.5) {
					t.Errorf("JSON is %.2f times as fast as prose", spread)
				}
				run := *e.Run
				run.SchemaVersion, run.SuiteVersion = schema.SchemaVersion, schema.SuiteVersion
				if err := run.Validate(); err != nil && strings.Contains(err.Error(), "text_speed") {
					t.Error(err)
				}
			})
		})
	}
}

func TestTextSpeedRunsOnlyWhenItSaysSomething(t *testing.T) { synctest.Test(t, testTextSpeedRunsOnly) }

func testTextSpeedRunsOnly(t *testing.T) {
	quick := fakeengine.Config{Step: 50 * time.Microsecond}
	drafting := quick
	drafting.DraftMax, drafting.Accept = 4, fakeAccept
	for _, c := range []struct {
		name    string
		profile schema.Profile
		cfg     fakeengine.Config
		prep    func(*Env)
		want    int
	}{
		{"standard, not drafting", schema.ProfileStandard, quick, nil, 0},
		{"standard, the engine says it drafts", schema.ProfileStandard, quick, func(e *Env) { e.Run.Engine.SpecDecoding = true }, 3},
		{"standard, the launch command drafts", schema.ProfileStandard, quick, func(e *Env) { e.Run.Engine.Flags = map[string]any{"spec_decoding": true} }, 3},
		{"standard, an earlier reply had draft counts", schema.ProfileStandard, drafting, func(e *Env) {
			if _, _, err := e.Generate(context.Background(), 64, 32); err != nil {
				panic(err)
			}
		}, 3},
		{"full, not drafting", schema.ProfileFull, quick, nil, 3},
	} {
		e, _ := textEnv(t, c.profile, c.cfg)
		if c.prep != nil {
			c.prep(e)
		}
		est, ok := TextSpeedPhase{}.Estimate(e)
		if err := (TextSpeedPhase{}).Run(context.Background(), e); err != nil {
			t.Fatal(err)
		}
		if len(e.Run.TextSpeed) != c.want || !ok || est.Time > 0 != (c.want > 0) || !est.OwnTime {
			t.Errorf("%s: %d results, want %d; estimate %+v", c.name, len(e.Run.TextSpeed), c.want, est)
		}
	}
	for p, want := range map[schema.Profile]bool{schema.ProfileQuick: false, schema.ProfileReasoning: false, schema.ProfileStandard: true, schema.ProfileFull: true} {
		if Profiles(p).enabled(P3c) != want {
			t.Errorf("%s: P3c enabled is not %v", p, want)
		}
	}
}

func TestTextSpeedSkips(t *testing.T) { synctest.Test(t, testTextSpeedSkips) }

func testTextSpeedSkips(t *testing.T) {
	short := func(n int) func(string, string, int) string {
		return func(string, string, int) string { return strings.Repeat("word", n) }
	}
	for _, c := range []struct {
		name, reason string
		cfg          fakeengine.Config
		nctx         int
	}{
		{"stops early", schema.SkipTooShort, fakeengine.Config{Reply: short(20)}, 0},
		{"thinks first", schema.SkipThinking, fakeengine.Config{Think: 100}, 0},
		{"does not count tokens", schema.SkipUnsupported, fakeengine.Config{HideCounts: true}, 0},
		{"holds the reply back", schema.SkipUnsupported, fakeengine.Config{Buffer: true, HideTimings: true}, 0},
		{"small context", schema.SkipCtx, fakeengine.Config{}, 256},
	} {
		c.cfg.Step = 200 * time.Microsecond
		e, _ := textEnv(t, schema.ProfileFull, c.cfg)
		if c.nctx > 0 {
			e.NCtx = c.nctx
		}
		if err := (TextSpeedPhase{}).Run(context.Background(), e); err != nil {
			t.Fatal(err)
		}
		for _, r := range e.Run.TextSpeed {
			if r.Skipped == nil || *r.Skipped != c.reason || r.TG != nil {
				t.Errorf("%s: %s skipped %v, speed %v; want %s", c.name, r.Kind, r.Skipped, r.TG, c.reason)
			}
		}
		if len(e.Run.TextSpeed) != 3 || len(e.Run.Skips) != 3 {
			t.Errorf("%s: %d results, %d skips", c.name, len(e.Run.TextSpeed), len(e.Run.Skips))
		}
	}
	// A reply that ends by itself but is long enough counts.
	e, _ := textEnv(t, schema.ProfileFull, fakeengine.Config{Step: 200 * time.Microsecond, Reply: short(90)})
	_ = TextSpeedPhase{}.Run(context.Background(), e)
	if r := e.Run.TextSpeed[0]; r.Skipped != nil || r.GenTokens != 90 {
		t.Errorf("a 90-token reply: %+v", r)
	}
}

func TestTimeReply(t *testing.T) {
	at := func(n int, tokens int) adapters.GenResult {
		r := adapters.GenResult{CompletionTokens: tokens, FinishReason: "stop", TFirst: time.Unix(100, 0)}
		for i := range n {
			r.Chunks = append(r.Chunks, adapters.ChunkMark{At: r.TFirst.Add(time.Duration(i) * 10 * time.Millisecond), Tokens: 1})
		}
		r.TLast = r.Chunks[n-1].At
		return r
	}
	if got := TimeReply(at(101, 101), 3); got == nil || got.GenTokens != 101 || got.DecodeMs != 1000 || got.InFlight != 3 {
		t.Errorf("timing %+v", got)
	}
	for name, r := range map[string]adapters.GenResult{
		"63 tokens": at(63, 63), "no token count": at(100, 0), "3 chunks": at(3, 100),
		"reasoning":         func() adapters.GenResult { r := at(100, 100); r.ReasoningTokens = 50; return r }(),
		"reasoning in text": func() adapters.GenResult { r := at(100, 100); r.Text = "<think>\nfirst"; return r }(),
		"engine timer is off": func() adapters.GenResult {
			r := at(100, 100)
			r.Native = &adapters.NativeTimings{TGTokPerSec: 2}
			return r
		}(),
	} {
		if got := TimeReply(r, 1); got != nil {
			t.Errorf("%s: timed as %+v", name, got)
		}
	}
}

// The added time is one request per kind of text, at the decode speed of the engine.
func TestTextSpeedAddedTime(t *testing.T) {
	var out []string
	for _, tps := range []float64{10, 50, 100} {
		e, _ := textEnv(t, schema.ProfileFull, fakeengine.Config{Step: time.Millisecond})
		e.Planner.SetBaseline(1000, tps)
		est, _ := TextSpeedPhase{}.Estimate(e)
		out = append(out, fmt.Sprintf("%.0f tok/s: %.0f s", tps, est.Time.Seconds()))
		if want := 3 * 256 / tps; est.Time.Seconds() < want || est.Time.Seconds() > want*1.05+2 {
			t.Errorf("at %.0f tok/s: %v, want about %.0f s", tps, est.Time, want)
		}
	}
	t.Log(strings.Join(out, ", "))
}
