package runner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/prompt"
	"github.com/inferometer/inferometer/schema"
)

// loadFake is a fakeAdapter that also exposes engine load counters. The finished-request counter follows the
// requests the fake served plus any injected foreign requests.
type loadFake struct {
	*fakeAdapter
	mu      sync.Mutex
	foreign int
	// inject is called with the 1-based completion count and the request, and returns foreign requests to add.
	inject  func(call int, r adapters.GenRequest) int
	calls   int
	loadErr error
	// busyReads: the first n Load calls report running=1 (an engine still busy with someone else's work).
	busyReads int
	reads     int
	gauge     bool
}

func (l *loadFake) Complete(ctx context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	res, err := l.fakeAdapter.Complete(ctx, r)
	l.mu.Lock()
	l.calls++
	if l.inject != nil {
		l.foreign += l.inject(l.calls, r)
	}
	l.mu.Unlock()
	return res, err
}

func (l *loadFake) Load(context.Context) (adapters.Load, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.loadErr != nil {
		return adapters.Load{}, l.loadErr
	}
	l.fakeAdapter.mu.Lock()
	served := l.fakeAdapter.requests
	l.fakeAdapter.mu.Unlock()
	out := adapters.Load{Requests: float64(served + l.foreign), HaveRequests: true}
	if l.gauge {
		out.HaveGauges = true
		l.reads++
		if l.reads <= l.busyReads {
			out.Running = 1
		}
	}
	return out, nil
}

func runLoad(t *testing.T, l *loadFake, clk *simClock, p schema.Profile) *schema.Run {
	t.Helper()
	run, err := New(Config{Adapter: l, Profile: p, Clock: clk, RunID: "test"}).Run(context.Background())
	if err != nil {
		t.Logf("run err: %v", err)
	}
	return run
}

func TestContaminationUnavailableWithoutCounters(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.rendezvous = true
	run := doRun(t, f, clk, schema.ProfileStandard)
	n := 0
	for _, p := range run.Perf {
		if p.Skipped != nil {
			continue
		}
		n++
		if p.ContaminationCheck != schema.ContamUnavailable || p.Contaminated {
			t.Errorf("%s: check %q contaminated %v", p.Test, p.ContaminationCheck, p.Contaminated)
		}
	}
	for _, c := range run.Concurrency {
		if c.Skipped == nil && (c.ContaminationCheck != schema.ContamUnavailable || c.EnginePeakRunning != nil) {
			t.Errorf("c=%d: check %q engine peak %v", c.C, c.ContaminationCheck, c.EnginePeakRunning)
		}
	}
	if n == 0 {
		t.Fatal("no perf measured")
	}
}

func TestContaminationCleanRun(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.rendezvous = true
	run := runLoad(t, &loadFake{fakeAdapter: f}, clk, schema.ProfileStandard)
	for _, p := range run.Perf {
		if p.Skipped == nil && (p.ContaminationCheck != schema.ContamOK || p.Contaminated) {
			t.Errorf("%s: check %q contaminated %v", p.Test, p.ContaminationCheck, p.Contaminated)
		}
	}
	for _, c := range run.Concurrency {
		if c.Skipped != nil {
			continue
		}
		if c.ContaminationCheck != schema.ContamOK {
			t.Errorf("c=%d check %q", c.C, c.ContaminationCheck)
		}
		if c.PeakInFlight == nil || *c.PeakInFlight != c.C || c.ConcurrencyNotReached {
			t.Errorf("c=%d peak %v not reached %v", c.C, c.PeakInFlight, c.ConcurrencyNotReached)
		}
	}
}

func TestForeignTrafficRemeasuredOnce(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	l := &loadFake{fakeAdapter: f}
	// Someone else sends 3 requests during the first pp512 rep only (identified by its 1-token ignore_eos
	// shape, not a fixed call number: the steady-state warmup now makes a variable number of requests).
	// The point is disturbed once; the re-measure is clean.
	injected := false
	l.inject = func(call int, r adapters.GenRequest) int {
		if !injected && r.IgnoreEOS && r.MaxTokens == 1 {
			injected = true
			return 3
		}
		return 0
	}
	run := runLoad(t, l, clk, schema.ProfileStandard)
	var disturbed []schema.PerfResult
	for _, p := range run.Perf {
		if p.ContaminationCheck == schema.ContamRemeasured {
			disturbed = append(disturbed, p)
		}
		if p.Contaminated {
			t.Errorf("%s must not be contaminated after a clean re-measure", p.Test)
		}
	}
	if len(disturbed) != 1 {
		t.Fatalf("want exactly one remeasured point, got %d", len(disturbed))
	}
	if got := len(disturbed[0].Reps); got != 3 {
		t.Errorf("remeasured point must hold only the re-measure's reps, got %d", got)
	}
}

func TestForeignTrafficPersistsIsContaminated(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	l := &loadFake{fakeAdapter: f}
	l.inject = func(int, adapters.GenRequest) int { return 2 } // a busy neighbour during every request
	run := runLoad(t, l, clk, schema.ProfileQuick)
	if len(run.Perf) == 0 {
		t.Fatal("no perf")
	}
	for _, p := range run.Perf {
		if p.Skipped != nil {
			continue
		}
		if !p.Contaminated || p.ContaminationCheck != schema.ContamContaminated {
			t.Errorf("%s: check %q contaminated %v", p.Test, p.ContaminationCheck, p.Contaminated)
		}
		if len(p.Reps) == 0 {
			t.Errorf("%s: contaminated points are still stored", p.Test)
		}
	}
	run.Client.Version, run.Hardware.CPU.Model, run.Engine.Backend = "test", "test cpu", "cpu"
	b, _ := json.Marshal(run)
	if _, err := schema.DecodeAndValidate(bytesReader(b)); err != nil {
		t.Fatalf("run must validate: %v", err)
	}
}

func TestLoadReadErrorIsUnavailable(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	l := &loadFake{fakeAdapter: f, loadErr: errors.New("no /metrics")}
	run := runLoad(t, l, clk, schema.ProfileQuick)
	for _, p := range run.Perf {
		if p.Skipped == nil && p.ContaminationCheck != schema.ContamUnavailable {
			t.Errorf("%s: %q", p.Test, p.ContaminationCheck)
		}
	}
}

func TestWaitIdle(t *testing.T) {
	for _, tc := range []struct {
		name      string
		busyReads int
		minWait   time.Duration
		maxWait   time.Duration
	}{
		{"already idle", 0, 2 * time.Second, 3 * time.Second},
		{"busy for a few reads", 4, 6 * time.Second, 14 * time.Second},
		{"never idle: 30 s cap then fixed cool-down", 1 << 30, 30 * time.Second, 36 * time.Second},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, clk := newFake(3000, 80, 65536, 8)
			l := &loadFake{fakeAdapter: f, gauge: true, busyReads: tc.busyReads}
			e := &Env{Clock: clk, Loader: l}
			before := clk.Now()
			e.waitIdle(context.Background())
			got := clk.Now().Sub(before)
			if got < tc.minWait || got > tc.maxWait {
				t.Fatalf("waited %v, want within [%v, %v]", got, tc.minWait, tc.maxWait)
			}
		})
	}
	t.Run("no counters: no wait", func(t *testing.T) {
		clk := newSimClock()
		e := &Env{Clock: clk}
		e.waitIdle(context.Background())
		if !clk.Now().Equal(newSimClock().Now()) {
			t.Fatal("engines without counters must not be waited on")
		}
	})
}

func TestForeignTrafficRule(t *testing.T) {
	req := func(n float64) adapters.Load { return adapters.Load{Requests: n, HaveRequests: true} }
	tok := func(n float64) adapters.Load { return adapters.Load{GenTokens: n, HaveTokens: true} }
	for _, tc := range []struct {
		name          string
		before, after adapters.Load
		sent, got     int64
		want          bool
	}{
		{"exact", req(10), req(13), 3, 0, false},
		{"fewer finished than sent (client errors)", req(10), req(11), 3, 0, false},
		{"one extra", req(10), req(14), 3, 0, true},
		{"tokens exact", tok(100), tok(100 + 384), 3, 384, false},
		{"tokens slack", tok(100), tok(100 + 385), 3, 384, false},
		{"tokens foreign", tok(100), tok(100 + 600), 3, 384, true},
		{"no counters", adapters.Load{HaveGauges: true}, adapters.Load{HaveGauges: true}, 3, 0, false},
		{"requests preferred over tokens", adapters.Load{Requests: 1, HaveRequests: true, GenTokens: 0, HaveTokens: true},
			adapters.Load{Requests: 4, HaveRequests: true, GenTokens: 9999, HaveTokens: true}, 3, 10, false},
	} {
		if got := foreignTraffic(tc.before, tc.after, tc.sent, tc.got); got != tc.want {
			t.Errorf("%s: got %v want %v", tc.name, got, tc.want)
		}
	}
}

func TestPeakTrackerAndNotReached(t *testing.T) {
	var p peakTracker
	var wg sync.WaitGroup
	gate := make(chan struct{})
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func() { defer wg.Done(); p.begin(); <-gate; p.end() }()
	}
	deadline := time.Now().Add(2 * time.Second)
	for p.cur.Load() < 6 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	close(gate)
	wg.Wait()
	if p.Peak() != 6 || p.cur.Load() != 0 {
		t.Fatalf("peak %d cur %d", p.Peak(), p.cur.Load())
	}
	for _, tc := range []struct {
		peak, c int
		want    bool
	}{{8, 8, false}, {7, 8, true}, {1, 1, false}, {0, 2, true}} {
		if got := notReached(tc.peak, tc.c, 0, false); got != tc.want {
			t.Errorf("notReached(%d,%d)=%v", tc.peak, tc.c, got)
		}
	}
}

type scriptedLoader struct {
	mu     sync.Mutex
	vals   []int
	i      int
	gauges bool
}

func (s *scriptedLoader) Load(context.Context) (adapters.Load, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	v := s.vals[min(s.i, len(s.vals)-1)]
	s.i++
	return adapters.Load{Running: v, HaveGauges: s.gauges}, nil
}

func TestGaugeSampler(t *testing.T) {
	old := gaugePollGap
	gaugePollGap = 2 * time.Millisecond
	defer func() { gaugePollGap = old }()
	f, clk := newFake(1, 1, 0, 0)
	_ = f
	e := &Env{Clock: clk, Loader: &scriptedLoader{vals: []int{0, 2, 5, 3, 1}, gauges: true}}
	g := e.startGaugeSampler(context.Background())
	time.Sleep(60 * time.Millisecond)
	peak, ok := g.Stop()
	if !ok || peak != 5 {
		t.Fatalf("peak %d ok %v", peak, ok)
	}
	e = &Env{Clock: clk, Loader: &scriptedLoader{vals: []int{9}, gauges: false}}
	g = e.startGaugeSampler(context.Background())
	time.Sleep(10 * time.Millisecond)
	if _, ok := g.Stop(); ok {
		t.Fatal("engine without a gauge must report no engine peak")
	}
	g = (&Env{Clock: clk}).startGaugeSampler(context.Background())
	if _, ok := g.Stop(); ok {
		t.Fatal("no loader, no gauge")
	}
}

func TestCacheVerification(t *testing.T) {
	ip := func(n int) *int { return &n }
	rep := func(prompt int, cached *int) schema.Rep {
		return schema.Rep{PromptTokens: prompt, GenTokens: 1, CachedTokens: cached}
	}
	for _, tc := range []struct {
		name       string
		reps       []schema.Rep
		wantCached *int
		wantHit    *bool
	}{
		{"engine reports nothing: unverified", []schema.Rep{rep(1000, nil), rep(1000, nil)}, nil, nil},
		{"verified miss", []schema.Rep{rep(1000, ip(0)), rep(1000, ip(0))}, ip(0), boolp(false)},
		{"exactly 5% is not a hit", []schema.Rep{rep(1000, ip(50))}, ip(50), boolp(false)},
		{"above 5% is a hit", []schema.Rep{rep(1000, ip(51))}, ip(51), boolp(true)},
		{"median decides: one outlier rep", []schema.Rep{rep(1000, ip(900)), rep(1000, ip(0)), rep(1000, ip(0))}, ip(0), boolp(false)},
		{"majority cached", []schema.Rep{rep(1000, ip(900)), rep(1000, ip(800)), rep(1000, ip(0))}, ip(800), boolp(true)},
		{"partial reporting uses what exists", []schema.Rep{rep(1000, nil), rep(1000, ip(990))}, ip(990), boolp(true)},
	} {
		pr := AggregateSamples("pp512", 0, 1, tc.reps, nil, true, false)
		switch {
		case tc.wantCached == nil && (pr.CachedTokens != nil || pr.CacheHit != nil):
			t.Errorf("%s: want unverified, got %v %v", tc.name, pr.CachedTokens, pr.CacheHit)
		case tc.wantCached != nil && (pr.CachedTokens == nil || *pr.CachedTokens != *tc.wantCached || pr.CacheHit == nil || *pr.CacheHit != *tc.wantHit):
			t.Errorf("%s: got %v %v", tc.name, pr.CachedTokens, pr.CacheHit)
		}
	}
}

func boolp(b bool) *bool { return &b }

func TestCacheAndEOSFlowThroughRun(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.cached = func(n int) *int { c := n; return &c } // everything came from a cache
	f.shortBy = 28                                    // 128-token requests stop at 100
	run := doRun(t, f, clk, schema.ProfileQuick)
	m := perfByTest(run)
	pp, tg := m["pp512"], m["tg128"]
	if pp.CacheHit == nil || !*pp.CacheHit || pp.CachedTokens == nil || *pp.CachedTokens == 0 {
		t.Fatalf("pp512 cache %v %v", pp.CachedTokens, pp.CacheHit)
	}
	if pp.IgnoreEOSHonored == nil || *pp.IgnoreEOSHonored != 1 { // pp tests request 1 token
		t.Fatalf("pp512 honored %v", pp.IgnoreEOSHonored)
	}
	if tg.IgnoreEOSHonored == nil || *tg.IgnoreEOSHonored != 0 {
		t.Fatalf("tg128 honored %v", tg.IgnoreEOSHonored)
	}
	if tg.Reps[0].CachedTokens == nil {
		t.Fatal("rep must carry cached_tokens")
	}
	warnings := strings.Join(run.Hardware.DetectionWarnings, "\n")
	if !strings.Contains(warnings, "cache_hit") {
		t.Fatalf("a cache hit must be logged loudly as a harness bug: %v", run.Hardware.DetectionWarnings)
	}
}

func TestNonceFallbackWhenEngineHasNoCacheControl(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.cacheControl, f.raw = "none", false
	run := &schema.Run{}
	e := &Env{Adapter: f, Prompts: prompt.New(), Clock: clk, Run: run, RunID: "test"}
	if _, _, err := e.Send(context.Background(), "hello", 1, 4); err != nil {
		t.Fatal(err)
	}
	if run.CacheBuster != CacheBusterNonce {
		t.Fatalf("cache_buster = %q, want %q", run.CacheBuster, CacheBusterNonce)
	}
	f.mu.Lock()
	msgs := append([]adapters.Message(nil), f.lastMessages...)
	f.mu.Unlock()
	if len(msgs) < 2 || msgs[0].Role != "system" || !strings.HasPrefix(msgs[0].Content, "[run test item ") {
		t.Fatalf("chat fallback must put a fresh nonce at the start of the system turn: %+v", msgs)
	}
}

func TestNonceFallbackWithLaunchFlag(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.cacheControl, f.cacheDisableArgs, f.cacheBuster, f.raw = "launch", []string{"--cache-ram", "0"}, "nonce", false
	run := &schema.Run{}
	e := &Env{Adapter: f, Prompts: prompt.New(), Clock: clk, Run: run, RunID: "test"}
	if _, _, err := e.Send(context.Background(), "hello", 1, 4); err != nil {
		t.Fatal(err)
	}
	if run.CacheBuster != CacheBusterNonce {
		t.Fatalf("cache_buster = %q, want %q with launch+nonce", run.CacheBuster, CacheBusterNonce)
	}
	f.mu.Lock()
	msgs := append([]adapters.Message(nil), f.lastMessages...)
	f.mu.Unlock()
	if len(msgs) < 2 || msgs[0].Role != "system" || !strings.HasPrefix(msgs[0].Content, "[run test item ") {
		t.Fatalf("launch+nonce fallback must prefix the system turn: %+v", msgs)
	}

	// A full run records the fallback and still keeps the launch flag; the policy warning stays quiet.
	f2, clk2 := newFake(3000, 80, 65536, 8)
	f2.cacheControl, f2.cacheDisableArgs, f2.cacheBuster, f2.raw = "launch", []string{"--cache-ram", "0"}, "nonce", false
	r, err := New(Config{Adapter: f2, Profile: schema.ProfileQuick, Clock: clk2,
		Engine: schema.EngineInfo{LaunchCmdRaw: "rustingstrata serve --cache-ram 0 --addr 127.0.0.1:8095"}}).Run(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if r.CacheBuster != CacheBusterNonce {
		t.Fatalf("run.cache_buster = %q, want %q", r.CacheBuster, CacheBusterNonce)
	}
	if !strings.Contains(r.Engine.LaunchCmdRaw, "--cache-ram 0") {
		t.Fatalf("launch command lost the flag: %q", r.Engine.LaunchCmdRaw)
	}
	for _, w := range r.Hardware.DetectionWarnings {
		if strings.Contains(w, "cache-policy") || strings.Contains(w, "lacks") {
			t.Fatalf("launch flag present, should not warn: %q", w)
		}
	}
}

func TestNoNonceFallbackWhenEngineHasACacheSwitch(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8) // default capability: toggle
	run := doRun(t, f, clk, schema.ProfileQuick)
	if run.CacheBuster != "" {
		t.Fatalf("cache_buster = %q, want empty when the engine has a cache switch", run.CacheBuster)
	}
}

func TestCachePolicyWarningForResidentEngine(t *testing.T) {
	runWith := func(cmd string) *schema.Run {
		f, clk := newFake(3000, 80, 65536, 8)
		f.cacheControl, f.cacheDisableArgs, f.cacheBuster = "launch", []string{"--prompt-cache", "0"}, "nonce"
		r, err := New(Config{Adapter: f, Profile: schema.ProfileQuick, Clock: clk,
			Engine: schema.EngineInfo{LaunchCmdRaw: cmd}}).Run(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	bad := strings.Join(runWith("strata serve --port 8095").Hardware.DetectionWarnings, "\n")
	if !strings.Contains(bad, "--prompt-cache 0") {
		t.Fatalf("missing cache flag must be warned about: %q", bad)
	}
	good := strings.Join(runWith("strata serve --prompt-cache 0 --port 8095").Hardware.DetectionWarnings, "\n")
	if strings.Contains(good, "cache-policy") || strings.Contains(good, "lacks") {
		t.Fatalf("flag present, should not warn: %q", good)
	}
}

func TestCacheFlagHonouredNoCacheHit(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.cacheControl, f.cacheDisableArgs = "launch", []string{"--cache-ram", "0"}
	f.cached = func(int) *int { z := 0; return &z } // engine honours --cache-ram 0: no cached prompt tokens
	r, err := New(Config{Adapter: f, Profile: schema.ProfileQuick, Clock: clk,
		Engine: schema.EngineInfo{LaunchCmdRaw: "rustingstrata serve --cache-ram 0 --addr 127.0.0.1:8095"}}).Run(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if r.CacheBuster != "" {
		t.Fatalf("cache_buster = %q, want empty for launch-only", r.CacheBuster)
	}
	for _, w := range r.Hardware.DetectionWarnings {
		if strings.Contains(w, "cache-policy") || strings.Contains(w, "lacks") {
			t.Fatalf("cache flag present, should not warn: %q", w)
		}
	}
	var tg *schema.PerfResult
	for i := range r.Perf {
		if r.Perf[i].Test == "tg128" {
			tg = &r.Perf[i]
		}
	}
	if tg == nil || tg.CacheHit == nil || *tg.CacheHit {
		t.Fatalf("tg128 cache_hit = %+v, want false when the engine reports no cached tokens", tg)
	}
}

func TestRepeatabilityVerdictInRun(t *testing.T) {
	mk := func(tg ...float64) []schema.Rep {
		var reps []schema.Rep
		for _, v := range tg {
			reps = append(reps, schema.Rep{PromptTokens: 32, GenTokens: 128, TGClient: v})
		}
		return reps
	}
	for _, tc := range []struct {
		name string
		reps []schema.Rep
		want string
	}{
		{"single rep", mk(50), ""},
		{"stable", mk(50, 50.5, 49.5), schema.RepStable},
		{"noisy", mk(50, 54, 46), schema.RepNoisy},
		{"unstable", mk(50, 70, 30), schema.RepUnstable},
	} {
		pr := AggregateSamples("tg128", 0, 1, tc.reps, nil, false, true)
		if pr.Repeatability != tc.want {
			t.Errorf("%s: verdict %q, want %q (cv %v)", tc.name, pr.Repeatability, tc.want, pr.CV)
		}
		if (pr.CV == nil) != (tc.want == "") {
			t.Errorf("%s: cv %v", tc.name, pr.CV)
		}
	}
	// a single rep stores stdev: null, never 0
	pr := AggregateSamples("tg128", 0, 1, mk(50), nil, false, true)
	b, _ := json.Marshal(pr.TG)
	var m map[string]any
	_ = json.Unmarshal(b, &m)
	if v, ok := m["stdev"]; !ok || v != nil {
		t.Fatalf("single-rep stdev must be null, got %s", b)
	}
}

func TestITLPercentilesPooledWithValidity(t *testing.T) {
	gaps := func(n int, base float64) []float64 {
		g := make([]float64, n)
		for i := range g {
			g[i] = base + float64(i%10)*0.1
		}
		return g
	}
	reps := make([]schema.Rep, 3)
	var smp []Samples
	for i := range reps {
		reps[i] = schema.Rep{PromptTokens: 32, GenTokens: 128, TGClient: 50, ITLp50ms: 10, ITLp99ms: 12}
		smp = append(smp, Samples{ITL: gaps(127, 10+float64(i)), ChunkITL: gaps(127, 10+float64(i))})
	}
	pr := AggregateSamples("tg128", 0, 1, reps, smp, false, true)
	if pr.ITLp50 == nil || pr.ITLChunkP50 == nil || pr.ITLp99 == nil || pr.ITLChunkP99 == nil {
		t.Fatalf("missing pctl: %+v", pr)
	}
	if !pr.ITLp50.Valid || pr.ITLp50.N != 381 {
		t.Errorf("p50 of 381 samples is valid: %+v", pr.ITLp50)
	}
	if pr.ITLp99.Valid {
		t.Errorf("p99 of 381 samples must be low confidence: %+v", pr.ITLp99)
	}
	if pr.ITLp99.CILo == nil || pr.ITLp99.CIHi == nil || *pr.ITLp99.CILo > pr.ITLp99.Value || *pr.ITLp99.CIHi < pr.ITLp99.Value-1e-9 {
		t.Errorf("p99 CI must bracket the value: %+v", pr.ITLp99)
	}
	// deterministic
	again := AggregateSamples("tg128", 0, 1, reps, smp, false, true)
	if *again.ITLp99.CILo != *pr.ITLp99.CILo {
		t.Error("bootstrap must be seeded and reproducible")
	}
	// one rep: no CI (cannot resample blocks)
	one := AggregateSamples("tg128", 0, 1, reps[:1], smp[:1], false, true)
	if one.ITLp50.CILo != nil || one.ITLp50.N != 127 {
		t.Errorf("single block: %+v", one.ITLp50)
	}
	// pp tests have no ITL
	if pp := AggregateSamples("pp512", 0, 1, reps, smp, true, false); pp.ITLp50 != nil {
		t.Error("pp test must not carry ITL")
	}
}

func TestChunkGapsKeepChunksWhole(t *testing.T) {
	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	ch := []adapters.ChunkMark{{At: t0, Tokens: 1}, {At: t0.Add(30 * time.Millisecond), Tokens: 3}, {At: t0.Add(40 * time.Millisecond), Tokens: 1}}
	cg := ChunkGaps(ch)
	if len(cg) != 2 || math.Abs(cg[0]-30) > 1e-6 || math.Abs(cg[1]-10) > 1e-6 {
		t.Fatalf("chunk gaps %v", cg)
	}
	if itl := ITL(ch); len(itl) != 4 { // 3 tokens share the 30 ms gap, then 1
		t.Fatalf("per-token gaps %v", itl)
	}
	rep, smp := MeasureSamples(adapters.GenResult{T0: t0, TFirst: t0, TLast: t0.Add(40 * time.Millisecond), Chunks: ch, CompletionTokens: 5, PromptTokens: 10}, MeasureOpts{})
	if rep.ITLChunkP50ms == nil || len(smp.ChunkITL) != 2 || len(smp.ITL) != 4 {
		t.Fatalf("rep %+v samples %+v", rep, smp)
	}
}

func TestConcurrencyFieldsAndTTFTValidity(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.rendezvous = true
	run := doRun(t, f, clk, schema.ProfileStandard)
	seen := 0
	for _, c := range run.Concurrency {
		if c.Skipped != nil {
			continue
		}
		seen++
		if c.TTFTP99 == nil || c.TTFTP99.Valid {
			t.Errorf("c=%d: ttft p99 of %d requests must be low confidence: %+v", c.C, c.C, c.TTFTP99)
		}
		if c.TTFTP50 == nil || c.TTFTP50.N != c.C {
			t.Errorf("c=%d ttft p50 %+v", c.C, c.TTFTP50)
		}
		if c.C >= 2 && (c.TTFTP99.CILo == nil) {
			t.Errorf("c=%d should carry a CI", c.C)
		}
	}
	if seen == 0 {
		t.Fatal("no concurrency levels")
	}
}

func bytesReader(b []byte) *bytes.Reader { return bytes.NewReader(b) }

func TestNotReachedWithEngineGauge(t *testing.T) {
	for _, tc := range []struct {
		name       string
		peak, c    int
		engine     int
		haveGauge  bool
		wantReason bool
	}{
		{"client and engine reached", 8, 8, 8, true, false},
		{"engine gauge below c sets the flag", 8, 8, 4, true, true},
		{"gauge unknown is ignored", 8, 8, 0, false, false},
		{"client peak below c", 3, 8, 8, true, true},
	} {
		if got := notReached(tc.peak, tc.c, tc.engine, tc.haveGauge); got != tc.wantReason {
			t.Errorf("%s: got %v", tc.name, got)
		}
	}
}

// A serialized engine (one request at a time) must not look like it reached c.
func TestSerializedEngineNotReached(t *testing.T) {
	for _, tc := range []struct {
		name      string
		serial    bool
		wantReach bool
	}{
		{"parallel engine", false, true},
		{"serialized engine", true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, clk := newFake(3000, 80, 65536, 8)
			f.rendezvous = !tc.serial
			f.serial = tc.serial
			run := doRun(t, f, clk, schema.ProfileStandard)
			n := 0
			for _, c := range run.Concurrency {
				if c.Skipped != nil || c.C < 2 {
					continue
				}
				n++
				if c.PeakInFlight == nil || (c.ConcurrencyNotReached == tc.wantReach) {
					t.Errorf("c=%d peak %v notReached %v", c.C, c.PeakInFlight, c.ConcurrencyNotReached)
				}
				if tc.serial && *c.PeakInFlight != 1 {
					t.Errorf("c=%d serialized peak %d", c.C, *c.PeakInFlight)
				}
			}
			if n == 0 {
				t.Fatal("no concurrency level measured")
			}
		})
	}
}

// SoloRequest is only ever set in the strictly sequential perf phase.
func TestSoloRequestOnlyInPerfPhase(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.rendezvous = true
	b := &busyAdapter{Adapter: f}
	for _, tc := range []struct {
		phase      string
		sequential bool
		wantSolo   bool
	}{{P2, false, false}, {P3, true, true}, {P4, false, false}, {"P7", false, false}} {
		b.sequential.Store(tc.sequential)
		before := f.soloSeen
		_, _ = b.Complete(context.Background(), adapters.GenRequest{Raw: true, Prompt: "x", MaxTokens: 1})
		if (f.soloSeen-before == 1) != tc.wantSolo {
			t.Errorf("%s: solo=%d want %v", tc.phase, f.soloSeen-before, tc.wantSolo)
		}
	}
	// and concurrently, even in a sequential phase, only one of them can be solo
	b.sequential.Store(true)
	before := f.soloSeen
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _ = b.Complete(withSim(context.Background(), clk.Now(), 4), adapters.GenRequest{Raw: true, Prompt: "x", MaxTokens: 1})
		}()
	}
	wg.Wait()
	if got := f.soloSeen - before; got > 1 {
		t.Errorf("%d concurrent requests marked solo", got)
	}
}

// A point cut by the cap with reps kept still gets its after-read: contamination is recorded, not "unavailable".
func TestGuardedCutPointStillChecked(t *testing.T) {
	for _, tc := range []struct {
		name       string
		foreign    int
		runErr     error
		wantCheck  string
		wantContam bool
	}{
		{"cut and clean", 0, errCapPartial, schema.ContamOK, false},
		{"cut and contaminated", 3, errCapPartial, schema.ContamContaminated, true},
		{"failed with nothing kept", 3, errors.New("boom"), schema.ContamUnavailable, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, clk := newFake(3000, 80, 65536, 8)
			l := &loadFake{fakeAdapter: f}
			e := &Env{Clock: clk, Loader: l, busy: &busyAdapter{Adapter: l}}
			runs := 0
			check, contam, err := e.guarded(context.Background(), "x", func() bool { return true }, func() error {
				runs++
				l.mu.Lock()
				l.foreign += tc.foreign
				l.mu.Unlock()
				return tc.runErr
			})
			if !errors.Is(err, tc.runErr) || check != tc.wantCheck || contam != tc.wantContam {
				t.Errorf("check %q contaminated %v err %v", check, contam, err)
			}
			if runs != 1 {
				t.Errorf("run called %d times (a cut point is not re-measured)", runs)
			}
		})
	}
}

type noLoadAdapter struct{ *fakeAdapter }

func (noLoadAdapter) Load(context.Context) (adapters.Load, error) {
	return adapters.Load{}, adapters.ErrLoadUnavailable
}
func (noLoadAdapter) HasLoad() bool { return false }

func TestNoLoadSpecMeansNoIdleWait(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	if adapters.LoaderFor(noLoadAdapter{f}) != nil {
		t.Fatal("adapter without counters must have no Loader")
	}
	if adapters.LoaderFor(&loadFake{fakeAdapter: f}) == nil {
		t.Fatal("adapter with counters must keep its Loader")
	}
	before := clk.Now()
	e := &Env{Clock: clk, Loader: adapters.LoaderFor(noLoadAdapter{f})}
	e.waitIdle(context.Background())
	if clk.Now() != before {
		t.Fatalf("idle wait spent %v with no counters", clk.Now().Sub(before))
	}
}
