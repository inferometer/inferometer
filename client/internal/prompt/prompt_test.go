package prompt

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

// stub: tokens = overhead + ceil(chars/3.7)
type stub struct {
	caps     adapters.Caps
	tokCalls int
	probes   int
}

func (s *stub) cnt(t string) int                    { return 2 + int(math.Ceil(float64(len(t))/3.7)) }
func (s *stub) Name() string                        { return "stub" }
func (s *stub) Detect(context.Context) (int, error) { return 100, nil }
func (s *stub) Probe(context.Context) (schema.EngineInfo, schema.ModelInfo, error) {
	return schema.EngineInfo{}, schema.ModelInfo{}, nil
}
func (s *stub) Tokenize(_ context.Context, t string) (int, bool, error) {
	s.tokCalls++
	return s.cnt(t), true, nil
}
func (s *stub) Complete(_ context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	s.probes++
	t := r.Prompt
	for _, m := range r.Messages {
		t += m.Content
	}
	return adapters.GenResult{PromptTokens: s.cnt(t)}, nil
}
func (s *stub) Capabilities() adapters.Caps                        { return s.caps }
func (s *stub) ParseFlags(string) (map[string]any, map[string]any) { return nil, nil }

func TestTokenizeWithin1pct(t *testing.T) {
	s := &stub{caps: adapters.Caps{Tokenize: true, RawCompletions: true}}
	b := New()
	for _, target := range []int{32, 512, 2048, 4608, 33280} {
		nonce := NonceLine("abc", target)
		p, n, err := b.Build(context.Background(), s, target, nonce, "prose")
		if err != nil {
			t.Fatal(err)
		}
		if !strings.HasPrefix(p, nonce+"\n") {
			t.Fatal("nonce")
		}
		if math.Abs(float64(n-target))/float64(target) > 0.01 || n != s.cnt(p) {
			t.Fatalf("target %d got %d", target, n)
		}
	}
}

func TestCalibration(t *testing.T) {
	s := &stub{caps: adapters.Caps{}} // no tokenize, chat
	b := New()
	var got int
	for i := 0; i < 3; i++ {
		p, est, err := b.Build(context.Background(), s, 2048, NonceLine("x", i), "code")
		if err != nil {
			t.Fatal(err)
		}
		got = s.cnt("system" + p) // approximately
		_ = est
	}
	if s.probes != 2 {
		t.Fatalf("probes=%d want 2 (cached)", s.probes)
	}
	if math.Abs(float64(got-2048))/2048 > 0.05 {
		t.Fatalf("got %d", got)
	}
	req := Request(s, "hi", 8)
	if req.Raw || len(req.Messages) != 2 || !req.IgnoreEOS {
		t.Fatal("chat request")
	}
	s.caps.RawCompletions = true
	if r := Request(s, "hi", 8); !r.Raw || r.Prompt != "hi" {
		t.Fatal("raw request")
	}
}
