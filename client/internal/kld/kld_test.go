package kld

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/klauspost/compress/zstd"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/oracle"
)

func lp(t string, p float64) schema.TokenLogprob { return schema.TokenLogprob{T: t, LP: math.Log(p)} }

func near(t *testing.T, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Fatalf("got %.9f want %.9f", got, want)
	}
}

func TestTruncKL(t *testing.T) {
	// identical -> 0
	near(t, TruncKL([]schema.TokenLogprob{lp("a", .5), lp("b", .5)}, []schema.TokenLogprob{lp("a", .5), lp("b", .5)}), 0, 1e-12)
	// hand computed: p=(.5,.25|.25) q=(.25,.5|.25) -> .5ln2 + .25ln(.5) = .25 ln 2
	got := TruncKL([]schema.TokenLogprob{lp("a", .5), lp("b", .25)}, []schema.TokenLogprob{lp("a", .25), lp("b", .5)})
	near(t, got, 0.25*math.Ln2, 1e-9)
	// binary: p=(.9,.1) q=(.5,.5)
	got = TruncKL([]schema.TokenLogprob{lp("a", .9), lp("b", .1)}, []schema.TokenLogprob{lp("a", .5), lp("b", .5)})
	near(t, got, .9*math.Log(.9/.5)+.1*math.Log(.1/.5), 1e-9)
}

func TestTruncKLRemainderBucket(t *testing.T) {
	// ref {a .6, b .2 | rest .2}, test {a .5, c .3 | rest .2}. c missing from ref gets min(.2,.2/1)=.2,
	// b missing from test gets min(.3,.2)=.2; both remainders are used up.
	got := TruncKL([]schema.TokenLogprob{lp("a", .6), lp("b", .2)}, []schema.TokenLogprob{lp("a", .5), lp("c", .3)})
	// b matches in both, so its term is log(1) = 0.
	near(t, got, .6*math.Log(.6/.5)+.2*math.Log(.2/.3), 1e-9)

	// Token the test never lists and no remainder anywhere: no log(0), finite result.
	got = TruncKL([]schema.TokenLogprob{lp("a", .7), lp("b", .3)}, []schema.TokenLogprob{lp("a", 1)})
	if math.IsInf(got, 0) || math.IsNaN(got) || got <= 0 {
		t.Fatalf("bad kl %v", got)
	}
	// SentencePiece marker is normalized.
	near(t, TruncKL([]schema.TokenLogprob{lp("▁the", .5), lp("b", .5)}, []schema.TokenLogprob{lp(" the", .5), lp("b", .5)}), 0, 1e-12)
}

func TestScorePosition(t *testing.T) {
	ref := []TopEntry{{"x", math.Log(.6)}, {"y", math.Log(.4)}}
	ps := ScorePosition(ref, "x", []schema.TokenLogprob{lp("y", .5), lp("x", .5)}) // tie: stable order -> y first? sorted stable keeps y
	if !ps.RefInTop5 {
		t.Fatal("ref should be in top5")
	}
	ps = ScorePosition(ref, "x", []schema.TokenLogprob{lp("y", .3), lp("x", .7)})
	if !ps.Top1 {
		t.Fatal("top1 expected")
	}
}

func TestAlignMismatchedTokenization(t *testing.T) {
	ref := []string{" The", " cat", " sat", " down", "."}
	// test merges " cat sat" is not possible by string; model: " cat"+" sat" -> " cat sat" (merged), so both skipped.
	test := []string{"Prompt:", " The", " cat sat", " down", "."}
	idx := AlignContinuation(test, len("Prompt:"), ref)
	want := []int{1, -1, -1, 3, 4}
	for i := range want {
		if idx[i] != want[i] {
			t.Fatalf("idx=%v want %v", idx, want)
		}
	}
	// Partial UTF-8 token: reference piece empty, test shows replacement chars; later tokens resync.
	ref = []string{"", " ok", " go"}
	test = []string{"P", "�", "�", " ok", " go"}
	idx = AlignContinuation(test, 1, ref)
	if idx[0] != -1 || idx[1] != 3 || idx[2] != 4 {
		t.Fatalf("idx=%v", idx)
	}
}

// ---- fake adapter ----

type fake struct {
	caps    adapters.Caps
	pack    *Pack
	perturb func(top []schema.TokenLogprob) []schema.TokenLogprob
	calls   int
	onCall  func()
}

func (f *fake) Name() string                                        { return "fake" }
func (f *fake) Detect(context.Context) (int, error)                 { return 100, nil }
func (f *fake) Capabilities() adapters.Caps                         { return f.caps }
func (f *fake) Tokenize(context.Context, string) (int, bool, error) { return 0, false, nil }
func (f *fake) Probe(context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	return schema.EngineInfo{}, schema.ModelInfo{}, nil
}
func (f *fake) ParseFlags(string) (map[string]any, map[string]any) { return nil, nil }

func (f *fake) dist(i int, pp *PackPrompt) []schema.TokenLogprob {
	var top []schema.TokenLogprob
	for _, e := range pp.Positions[i].Top {
		top = append(top, schema.TokenLogprob{T: e.T, LP: e.LP})
	}
	if f.perturb != nil {
		top = f.perturb(top)
	}
	return top
}

func (f *fake) Complete(_ context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	f.calls++
	if f.onCall != nil {
		f.onCall()
	}
	for pi := range f.pack.Prompts {
		pp := &f.pack.Prompts[pi]
		op, _ := oracle.ByID(pp.ID)
		if req.PromptLogprobs > 0 || req.Echo {
			if req.Prompt != op.Raw+pp.Text {
				continue
			}
			// prompt token (one token for the whole prompt) then one token per piece
			toks := []adapters.TokenTop{{Token: op.Raw}}
			for i, p := range pp.Positions {
				toks = append(toks, adapters.TokenTop{Token: p.T, Top: f.dist(i, pp)})
			}
			if req.Echo {
				toks = append(toks, adapters.TokenTop{Token: "<gen>"})
				return adapters.GenResult{Logprobs: toks}, nil
			}
			return adapters.GenResult{PromptLogprobs: toks}, nil
		}
		if !strings.HasPrefix(req.Prompt, op.Raw) {
			continue
		}
		rest := req.Prompt[len(op.Raw):]
		acc := ""
		for i := 0; i <= len(pp.Positions); i++ {
			if acc == rest && i < len(pp.Positions) {
				return adapters.GenResult{Logprobs: []adapters.TokenTop{{Top: f.dist(i, pp)}}}, nil
			}
			if i < len(pp.Positions) {
				acc += pp.Positions[i].T
			}
		}
	}
	return adapters.GenResult{}, nil
}

func mkPack() *Pack {
	p := &Pack{FormatVersion: 1, Pack: "tiny@1"}
	for _, id := range []string{"o01", "o02"} {
		pp := PackPrompt{ID: id}
		for i := 0; i < 10; i++ {
			piece := string(rune('a'+i)) + "_"
			pp.Text += piece
			pp.Positions = append(pp.Positions, PackPos{ID: i, T: piece, Top: []TopEntry{
				{piece, math.Log(.6)}, {"zz", math.Log(.2)}, {"yy", math.Log(.1)}}})
		}
		p.Prompts = append(p.Prompts, pp)
	}
	p.ContentSHA256 = p.ContentHash()
	return p
}

func TestStepwiseIdenticalAndPerturbed(t *testing.T) {
	pack := mkPack()
	f := &fake{pack: pack, caps: adapters.Caps{RawCompletions: true, Logprobs: true, LogprobSemantics: "raw"}}
	r, err := Score(context.Background(), f, pack, Options{StepsPerPrompt: 4})
	if err != nil || r.Unsupported != "" {
		t.Fatal(err, r.Unsupported)
	}
	if r.Ref.Method != MethodStepwise || r.Ref.PositionsScored != 8 || f.calls != 8 {
		t.Fatalf("%+v calls=%d", r.Ref, f.calls)
	}
	near(t, r.Ref.KLDMean, 0, 1e-9)
	near(t, r.Ref.Top1Agree, 1, 0)
	near(t, r.Ref.Coverage, 1, 0)
	if r.Ref.Pack != "tiny@1" {
		t.Fatal(r.Ref.Pack)
	}

	f2 := &fake{pack: pack, caps: f.caps, perturb: func(top []schema.TokenLogprob) []schema.TokenLogprob {
		out := append([]schema.TokenLogprob(nil), top...)
		out[0].LP, out[1].LP = out[1].LP, out[0].LP // swap top-1 and top-2 mass
		return out
	}}
	r, _ = Score(context.Background(), f2, pack, Options{StepsPerPrompt: 4})
	if r.Ref.KLDMean <= 0.05 || r.Ref.Top1Agree != 0 || r.Ref.RefInTop5 != 1 {
		t.Fatalf("%+v", r.Ref)
	}
}

func TestPromptLogprobsAndEchoPaths(t *testing.T) {
	pack := mkPack()
	for _, c := range []struct {
		caps   adapters.Caps
		method string
	}{
		{adapters.Caps{RawCompletions: true, Logprobs: true, PromptLogprobs: true, Echo: true}, MethodPromptLogprobs},
		{adapters.Caps{RawCompletions: true, Logprobs: true, Echo: true}, MethodEcho},
	} {
		f := &fake{pack: pack, caps: c.caps}
		r, err := Score(context.Background(), f, pack, Options{})
		if err != nil || r.Ref.Method != c.method || f.calls != 2 {
			t.Fatalf("%s: %v %+v calls=%d", c.method, err, r.Ref, f.calls)
		}
		if r.Ref.PositionsScored != 20 || r.Ref.Coverage != 1 || r.Ref.Top1Agree != 1 {
			t.Fatalf("%s: %+v", c.method, r.Ref)
		}
		near(t, r.Ref.KLDMean, 0, 1e-9)
	}
}

func TestBudgetEarlyStop(t *testing.T) {
	pack := mkPack()
	f := &fake{pack: pack, caps: adapters.Caps{RawCompletions: true, Logprobs: true}}
	f.onCall = func() {}
	stop := false
	f.onCall = func() {
		if f.calls >= 5 {
			stop = true
		}
	}
	r, err := Score(context.Background(), f, pack, Options{StepsPerPrompt: 10, Stop: func() bool { return stop }})
	if err != nil {
		t.Fatal(err)
	}
	if !r.Stopped || r.Ref.PositionsScored != 5 || f.calls != 5 {
		t.Fatalf("%+v calls=%d stopped=%v", r.Ref, f.calls, r.Stopped)
	}
}

func TestUnsupported(t *testing.T) {
	pack := mkPack()
	for _, c := range []adapters.Caps{
		{RawCompletions: false, Logprobs: false},
	} {
		r, err := Score(context.Background(), &fake{pack: pack, caps: c}, pack, Options{})
		if err != nil || r.Unsupported == "" || r.Ref.PositionsScored != 0 {
			t.Fatalf("%+v %v", r, err)
		}
	}
}

func TestPackRoundTrip(t *testing.T) {
	pack := mkPack()
	b, _ := json.Marshal(pack)
	enc, _ := zstd.NewWriter(nil)
	z := enc.EncodeAll(b, nil)
	got, err := Decode(z)
	if err != nil || len(got.Prompts) != 2 || got.Prompts[0].Positions[0].Top[0].T != "a_" {
		t.Fatalf("%v %+v", err, got)
	}
	pack.Prompts[0].Positions[0].T = "tampered"
	b, _ = json.Marshal(pack)
	if _, err := Decode(b); err == nil {
		t.Fatal("expected content hash error")
	}
}

// KLD_TEST_PACK=/path/pack.json.zst go test -run RealPack: cross-language check of a Python-built pack.
func TestRealPack(t *testing.T) {
	path := os.Getenv("KLD_TEST_PACK")
	if path == "" {
		t.Skip("KLD_TEST_PACK not set")
	}
	p, err := Load(context.Background(), path, "", "")
	if err != nil || len(p.Prompts) != 24 {
		t.Fatalf("%v", err)
	}
	t.Logf("%s: %d prompts, first text %q", p.Pack, len(p.Prompts), p.Prompts[0].Text[:20])
}

func oracleRaw(id string) (string, bool) {
	p, ok := oracle.ByID(id)
	return p.Raw, ok
}

func TestSelectPack(t *testing.T) {
	base := &Pack{Pack: "m@1"}
	f1 := &Pack{Pack: "file:aa@1", Kind: "file", FileSHA256: "AA"}
	f2 := &Pack{Pack: "file:bb@1", Kind: "file", FileSHA256: "bb"}
	for _, tc := range []struct {
		name  string
		packs []*Pack
		sha   string
		want  *Pack
	}{
		{"exact hash wins over base", []*Pack{base, f1, f2}, "aa", f1},
		{"exact hash wins regardless of pack order", []*Pack{f1, base}, "aa", f1},
		{"known non-matching hash falls back to base", []*Pack{f1, base}, "cc", base},
		{"known non-matching hash alone selects nothing", []*Pack{f1}, "cc", nil},
		{"no hash prefers base over a file candidate", []*Pack{f1, base}, "", base},
		{"no hash never scores an alias-selected file pack", []*Pack{f1}, "", nil},
		{"no hash with several file candidates is unresolved", []*Pack{f1, f2}, "", nil},
		{"nothing applies", []*Pack{nil}, "", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := SelectPack(tc.packs, tc.sha); got != tc.want {
				t.Fatalf("SelectPack(%v, %q) = %+v, want %+v", tc.packs, tc.sha, got, tc.want)
			}
		})
	}
}
