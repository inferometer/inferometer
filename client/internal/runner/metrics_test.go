package runner

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/prompt"
	"github.com/inferometer/inferometer/schema"
)

// measuredGen builds a GenResult whose client-measured pp/tg are exactly pp/tg: TTFT is
// promptTokens/pp and the generated tokens arrive one per 1/tg. genTokens <= 1 has no decode
// interval, matching a real one-token request.
func measuredGen(promptTokens, genTokens int, pp, tg float64, native *adapters.NativeTimings) adapters.GenResult {
	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	res := adapters.GenResult{PromptTokens: promptTokens, CompletionTokens: genTokens, T0: t0}
	if pp > 0 && promptTokens > 0 {
		res.TFirst = t0.Add(time.Duration(float64(promptTokens) / pp * float64(time.Second)))
	} else {
		res.TFirst = t0
	}
	res.TLast = res.TFirst
	if genTokens > 0 {
		res.Chunks = []adapters.ChunkMark{{At: res.TFirst, Tokens: 1}}
	}
	if genTokens > 1 && tg > 0 {
		gap := time.Duration(float64(time.Second) / tg)
		for i := 1; i < genTokens; i++ {
			res.Chunks = append(res.Chunks, adapters.ChunkMark{At: res.TFirst.Add(time.Duration(i) * gap), Tokens: 1})
		}
		res.TLast = res.Chunks[len(res.Chunks)-1].At
	}
	res.Native = native
	return res
}

func nativeTiming(pp, tg float64, promptTokens, genTokens int) *adapters.NativeTimings {
	return &adapters.NativeTimings{
		PPTokPerSec: pp, TGTokPerSec: tg, PromptTokens: promptTokens, GenTokens: genTokens,
	}
}

func issueText(smp Samples, metric string) string {
	return strings.Join(nativeIssues([]Samples{smp}, metric), " ")
}

func closeTo(got, want float64) bool {
	return math.Abs(got-want) <= 1e-6*math.Max(1, math.Abs(want))
}

func TestNativeTimingSanity(t *testing.T) {
	tests := []struct {
		name        string
		prompt, gen int
		clientPP    float64
		clientTG    float64
		native      *adapters.NativeTimings
		wantPP      bool   // PPNative set
		wantTG      bool   // TGNative set
		wantPPWhy   string // substring expected in the pp issue, "" = none
		wantTGWhy   string // substring expected in the tg issue, "" = none
	}{
		{
			name:   "one-token generation sentinel rate rejected",
			prompt: 512, gen: 1, clientPP: 995, clientTG: 0,
			native: nativeTiming(995, 1e6, 512, 1),
			wantPP: true, wantTG: false,
			wantTGWhy: "generated tokens",
		},
		{
			name:   "native claims more tokens than the client saw rejected",
			prompt: 512, gen: 1, clientPP: 995, clientTG: 0,
			native: nativeTiming(995, 50, 512, 128),
			wantPP: true, wantTG: false,
			wantTGWhy: "generated tokens",
		},
		{
			name:   "eight tokens with sane rate accepted",
			prompt: 512, gen: 8, clientPP: 1000, clientTG: 50,
			native: nativeTiming(1000, 50, 512, 8),
			wantPP: true, wantTG: true,
		},
		{
			name:   "eight tokens with impossible rate rejected",
			prompt: 512, gen: 8, clientPP: 1000, clientTG: 50,
			native: nativeTiming(1000, 1e6, 512, 8),
			wantPP: true, wantTG: false,
			wantTGWhy: "ceiling",
		},
		{
			name:   "no native timing but valid client timing accepted",
			prompt: 512, gen: 8, clientPP: 1000, clientTG: 50,
			native: nil,
		},
		{
			name:   "native pp wildly above client rejected",
			prompt: 512, gen: 1, clientPP: 995, clientTG: 0,
			native: nativeTiming(118500, 1e6, 512, 1),
			wantPP: false, wantTG: false,
			wantPPWhy: "differs from client",
			wantTGWhy: "generated tokens",
		},
		{
			name:   "native and client within tolerance kept",
			prompt: 512, gen: 8, clientPP: 1000, clientTG: 50,
			native: nativeTiming(1200, 60, 512, 8),
			wantPP: true, wantTG: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			res := measuredGen(tc.prompt, tc.gen, tc.clientPP, tc.clientTG, tc.native)
			rep, smp := MeasureSamples(res, MeasureOpts{})
			if got := rep.PPNative != nil; got != tc.wantPP {
				t.Fatalf("PPNative set = %v, want %v (rep %+v)", got, tc.wantPP, rep)
			}
			if got := rep.TGNative != nil; got != tc.wantTG {
				t.Fatalf("TGNative set = %v, want %v (rep %+v)", got, tc.wantTG, rep)
			}
			for metric, want := range map[string]string{"pp": tc.wantPPWhy, "tg": tc.wantTGWhy} {
				text := issueText(smp, metric)
				if want == "" {
					if text != "" {
						t.Errorf("%s issues = %q, want none", metric, text)
					}
				} else if !strings.Contains(text, want) {
					t.Errorf("%s issues = %q, want %q", metric, text, want)
				}
			}

			// The published stat must be the native value only when it was accepted; otherwise it is
			// the client value, and a rep with neither is not published as 0 tok/s.
			pp := AggregateSamples("pp512", 0, 1, []schema.Rep{rep}, []Samples{smp}, true, false)
			if tc.wantPP {
				if pp.PP == nil || !closeTo(pp.PP.Median, *rep.PPNative) {
					t.Errorf("pp stat = %+v, want native %v", pp.PP, *rep.PPNative)
				}
			} else if pp.PP == nil || !closeTo(pp.PP.Median, tc.clientPP) {
				t.Errorf("pp stat = %+v, want client %v", pp.PP, tc.clientPP)
			}
			tg := AggregateSamples("tg128", 0, 1, []schema.Rep{rep}, []Samples{smp}, false, true)
			switch {
			case tc.wantTG:
				if tg.TG == nil || !closeTo(tg.TG.Median, *rep.TGNative) {
					t.Errorf("tg stat = %+v, want native %v", tg.TG, *rep.TGNative)
				}
			case tc.clientTG > 0:
				if tg.TG == nil || !closeTo(tg.TG.Median, tc.clientTG) {
					t.Errorf("tg stat = %+v, want client %v", tg.TG, tc.clientTG)
				}
			default:
				if tg.TG != nil {
					t.Errorf("tg stat = %+v, want nil (no usable sample)", tg.TG)
				}
			}
		})
	}
}

// The real-run false alarms: a prefill test's one-token tg sentinel, a decode test's tiny-prompt
// prefill rate, and a long prompt whose client wall clock includes a normal request round trip.
func TestNativeRateRealRunFalseAlarms(t *testing.T) {
	t.Run("prefill test does not cross-check its one-token tg", func(t *testing.T) {
		res := measuredGen(512, 1, 995, 0, nativeTiming(995, 1e6, 512, 1))
		rep, smp := MeasureSamples(res, MeasureOpts{Kind: "pp"})
		if text := issueText(smp, "tg"); text != "" {
			t.Fatalf("prefill test reported a tg issue: %q", text)
		}
		if rep.PPNative == nil {
			t.Fatal("sane native pp was not kept")
		}
	})

	t.Run("decode test with a short prompt does not cross-check pp", func(t *testing.T) {
		// 55-token prompt: the engine's 0.004 s prefill vs the client's 0.78 s wall clock is fixed
		// request/first-token latency, not a 188x disagreement about prefill speed.
		res := measuredGen(55, 128, 70.8, 50, nativeTiming(13333, 50, 55, 128))
		rep, smp := MeasureSamples(res, MeasureOpts{Kind: "tg"})
		if text := issueText(smp, "pp"); text != "" {
			t.Fatalf("short-prompt test reported a pp issue: %q", text)
		}
		if rep.PPNative == nil || !closeTo(*rep.PPNative, 13333) {
			t.Fatalf("native pp = %v, want 13333 (checked without a warning)", rep.PPNative)
		}
	})

	t.Run("pp512 accepts a normal request round trip", func(t *testing.T) {
		// native 2854 tok/s (0.18 s) vs client 913 tok/s (0.56 s): 0.38 s of overhead, within the floor.
		res := measuredGen(512, 1, 913, 0, nativeTiming(2854, 0, 512, 1))
		rep, smp := MeasureSamples(res, MeasureOpts{Kind: "pp"})
		if text := issueText(smp, "pp"); text != "" {
			t.Fatalf("pp512 reported a pp issue: %q", text)
		}
		if rep.PPNative == nil || !closeTo(*rep.PPNative, 2854) {
			t.Fatalf("native pp = %v, want 2854", rep.PPNative)
		}
	})

	t.Run("genuine 10x disagreement on a long prompt still warns", func(t *testing.T) {
		for _, tc := range []struct {
			name        string
			kind        string
			prompt, gen int
			clientPP    float64
			clientTG    float64
			native      *adapters.NativeTimings
			metric      string
		}{
			{"pp", "pp", 512, 1, 500, 0, nativeTiming(5000, 0, 512, 1), "pp"},
			{"tg", "tg", 512, 128, 1000, 50, nativeTiming(1000, 500, 512, 128), "tg"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				res := measuredGen(tc.prompt, tc.gen, tc.clientPP, tc.clientTG, tc.native)
				rep, smp := MeasureSamples(res, MeasureOpts{Kind: tc.kind})
				if text := issueText(smp, tc.metric); !strings.Contains(text, "differs from client") {
					t.Fatalf("%s issue = %q, want a disagreement", tc.metric, text)
				}
				if tc.metric == "pp" && rep.PPNative != nil || tc.metric == "tg" && rep.TGNative != nil {
					t.Fatalf("rejected native %s was still published", tc.metric)
				}
			})
		}
	})
}

func strp(s string) *string { return &s }

func TestRecordPerfMarksUnusableMeasurement(t *testing.T) {
	env := &Env{Run: &schema.Run{
		Perf: []schema.PerfResult{}, Skips: []schema.Skip{},
		Hardware: schema.Hardware{DetectionWarnings: []string{}},
	}}
	// No prompt tokens, no generated tokens, no native timing: neither pp nor tg is measurable.
	rep, smp := MeasureSamples(measuredGen(0, 0, 0, 0, nil), MeasureOpts{})
	it := Item{ID: "tg128", Tests: []string{"tg128"}, Kind: "tg", GenTokens: 128}
	env.recordPerf(it, []schema.Rep{rep}, []Samples{smp}, nil, schema.ContamUnavailable, false)

	if len(env.Run.Perf) != 1 {
		t.Fatalf("perf results = %d, want 1", len(env.Run.Perf))
	}
	pr := env.Run.Perf[0]
	if pr.Skipped == nil || *pr.Skipped != schema.SkipError {
		t.Fatalf("skipped = %v, want %q", pr.Skipped, schema.SkipError)
	}
	if pr.TG != nil {
		t.Errorf("unusable test published tg %+v", pr.TG)
	}
	if len(env.Run.Skips) != 1 || env.Run.Skips[0].Test != "tg128" || env.Run.Skips[0].Reason != schema.SkipError {
		t.Errorf("skips = %+v", env.Run.Skips)
	}
	if len(env.Run.Hardware.DetectionWarnings) == 0 ||
		!strings.Contains(strings.Join(env.Run.Hardware.DetectionWarnings, "\n"), "no usable tg rate") {
		t.Errorf("warnings = %v", env.Run.Hardware.DetectionWarnings)
	}
	if !noUsablePerf(env.Run.Perf) {
		t.Error("sweep with no usable rep must be reported unusable")
	}
}

func TestRecordPerfKeepsClientFallback(t *testing.T) {
	env := &Env{Run: &schema.Run{
		Perf: []schema.PerfResult{}, Skips: []schema.Skip{},
		Hardware: schema.Hardware{DetectionWarnings: []string{}},
	}}
	// Native pp/tg are absurd, but the client measured 1000 pp and 50 tg: the rep is still usable
	// through the client and the rejection reason is recorded.
	res := measuredGen(512, 8, 1000, 50, nativeTiming(118500, 1e6, 512, 8))
	rep, smp := MeasureSamples(res, MeasureOpts{})
	it := Item{ID: "tg128", Tests: []string{"tg128"}, Kind: "tg", GenTokens: 128}
	env.recordPerf(it, []schema.Rep{rep}, []Samples{smp}, nil, schema.ContamUnavailable, false)

	pr := env.Run.Perf[0]
	if pr.Skipped != nil {
		t.Fatalf("test skipped despite valid client timing: %v", *pr.Skipped)
	}
	if pr.TG == nil || !closeTo(pr.TG.Median, 50) {
		t.Fatalf("tg = %+v, want client 50", pr.TG)
	}
	text := strings.Join(env.Run.Hardware.DetectionWarnings, "\n")
	if !strings.Contains(text, "native tg rejected") || !strings.Contains(text, "native pp rejected") {
		t.Errorf("native rejection reasons not recorded: %v", env.Run.Hardware.DetectionWarnings)
	}
	if noUsablePerf(env.Run.Perf) {
		t.Error("client fallback is a usable measurement")
	}
}

// A spread that survives the retry budget must be an explicit unstable skip, not a wild median. When the
// hard cap is the reason, the skip reason is "budget" so the run says why the extra reps did not happen.
func TestRecordPerfSkipsUnstableSpread(t *testing.T) {
	env := &Env{Run: &schema.Run{
		Perf: []schema.PerfResult{}, Skips: []schema.Skip{},
		Hardware: schema.Hardware{DetectionWarnings: []string{}},
	}}
	rep := schema.Rep{PromptTokens: 32, GenTokens: 128, TGClient: 40}
	it := Item{ID: "tg128", Tests: []string{"tg128"}, Kind: "tg", GenTokens: 128}
	why := "spread 100% over 2 reps (median 40.0 tok/s); time cap reached before an extra rep"
	env.recordPerf(it, []schema.Rep{rep, rep}, []Samples{{}, {}}, map[string]string{"tg": why}, schema.ContamUnavailable, false)

	if len(env.Run.Perf) != 1 {
		t.Fatalf("perf results = %d, want 1", len(env.Run.Perf))
	}
	pr := env.Run.Perf[0]
	if pr.Skipped == nil || *pr.Skipped != schema.SkipBudget {
		t.Fatalf("skipped = %v, want %q", pr.Skipped, schema.SkipBudget)
	}
	if pr.TG != nil {
		t.Errorf("unstable test published tg %+v", pr.TG)
	}
	if pr.Repeatability != schema.RepUnstable {
		t.Errorf("repeatability = %q, want %q", pr.Repeatability, schema.RepUnstable)
	}
	if len(pr.Reps) != 2 {
		t.Errorf("partial reps must be kept for audit, got %d", len(pr.Reps))
	}
	if len(env.Run.Skips) != 1 || env.Run.Skips[0].Reason != schema.SkipBudget {
		t.Errorf("skips = %+v", env.Run.Skips)
	}
	if text := strings.Join(env.Run.Hardware.DetectionWarnings, "\n"); !strings.Contains(text, "unstable measurement") || !strings.Contains(text, "time cap") {
		t.Errorf("warning does not explain the unstable skip: %v", env.Run.Hardware.DetectionWarnings)
	}
}

func TestPerfPhaseFailsWhenNoRepIsUsable(t *testing.T) {
	f, clk := newFake(2000, 60, 32768, 4)
	f.empty = true // the engine returns no tokens and no timings
	def := Profiles(schema.ProfileQuick)
	busy := &busyAdapter{Adapter: f}
	env := &Env{
		Adapter: busy, Clock: clk, Prompts: prompt.New(), NCtx: 32768, busy: busy,
		Profile: def, Planner: NewPlanner(clk, def),
		Run: &schema.Run{
			Perf: []schema.PerfResult{}, Skips: []schema.Skip{},
			Hardware: schema.Hardware{DetectionWarnings: []string{}},
		},
	}
	env.Planner.BeginPhase(P3)
	err := (PerfPhase{}).Run(context.Background(), env)
	if !errors.Is(err, errNoUsablePerf) {
		t.Fatalf("err = %v, want errNoUsablePerf", err)
	}
	if len(env.Run.Perf) == 0 {
		t.Fatal("no perf results recorded")
	}
	for _, pr := range env.Run.Perf {
		if pr.Skipped == nil || *pr.Skipped != schema.SkipError {
			t.Errorf("%s not marked skipped: %+v", pr.Test, pr.Skipped)
		}
		if pr.PP != nil || pr.TG != nil {
			t.Errorf("%s published a rate: pp=%+v tg=%+v", pr.Test, pr.PP, pr.TG)
		}
	}
}

func TestNoUsablePerf(t *testing.T) {
	stat := func(v float64) *schema.Stat { return &schema.Stat{Median: v, Min: v, Max: v, N: 1} }
	tests := []struct {
		name string
		perf []schema.PerfResult
		want bool
	}{
		{"empty", nil, false},
		{"skipped before running", []schema.PerfResult{{Skipped: strp(schema.SkipCtx)}}, false},
		{"failed before a rep", []schema.PerfResult{{Skipped: strp(schema.SkipError)}}, true},
		{"attempted but no rate", []schema.PerfResult{{Reps: []schema.Rep{{}}}}, true},
		{"attempted pp", []schema.PerfResult{{Reps: []schema.Rep{{}}, PP: stat(100)}}, false},
		{"attempted tg", []schema.PerfResult{{Reps: []schema.Rep{{}}, TG: stat(50)}}, false},
		{"attempted but skipped", []schema.PerfResult{{Reps: []schema.Rep{{}}, Skipped: strp(schema.SkipError)}}, true},
		{"one bad one good", []schema.PerfResult{{Reps: []schema.Rep{{}}}, {Reps: []schema.Rep{{}}, TG: stat(50)}}, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := noUsablePerf(tc.perf); got != tc.want {
				t.Errorf("noUsablePerf = %v, want %v", got, tc.want)
			}
		})
	}
}
