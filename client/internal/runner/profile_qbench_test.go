package runner

import (
	"context"
	"errors"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

func TestFullProfileIncludesP8Last(t *testing.T) {
	def := Profiles(schema.ProfileFull)
	if len(def.Phases) == 0 || def.Phases[len(def.Phases)-1] != P8 {
		t.Fatalf("full phases = %v, want P8 last", def.Phases)
	}
	if _, ok := def.Budgets[P8]; !ok {
		t.Error("full profile lacks a nominal P8 budget")
	}
	for _, p := range []schema.Profile{schema.ProfileQuick, schema.ProfileStandard, schema.ProfileReasoning} {
		for _, id := range Profiles(p).Phases {
			if id == P8 {
				t.Errorf("%s profile unexpectedly includes P8", p)
			}
		}
	}
}

type forceCapture struct {
	*fakeAdapter
	got adapters.GenRequest
}

func (c *forceCapture) Complete(ctx context.Context, r adapters.GenRequest) (adapters.GenResult, error) {
	c.got = r
	return c.fakeAdapter.Complete(ctx, r)
}

func TestForceThinkingOverridesProfilePolicy(t *testing.T) {
	yes, no := true, false
	for _, tc := range []struct {
		name      string
		reasoning bool
		effort    string
		maxTokens int
		force     *bool
		wantDis   bool
		wantMax   int
	}{
		{"standard clipped off is forced on", false, "off", 0, &yes, false, 8192},
		{"reasoning profile forced off", true, "none", 256, &no, true, 8192},
		{"profile policy unchanged without force", true, "none", 256, nil, false, 256},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, clk := newFake(3000, 80, 65536, 8)
			cap := &forceCapture{fakeAdapter: f}
			w := thinkingAdapter{Adapter: cap, reasoning: tc.reasoning, effort: tc.effort, maxTokens: tc.maxTokens}
			if _, err := w.Complete(context.Background(), adapters.GenRequest{
				Messages: []adapters.Message{{Role: "user", Content: "x"}}, MaxTokens: 8192, ForceThinking: tc.force,
			}); err != nil {
				t.Fatal(err)
			}
			_ = clk
			if cap.got.DisableThinking != tc.wantDis {
				t.Errorf("DisableThinking = %v, want %v", cap.got.DisableThinking, tc.wantDis)
			}
			if cap.got.MaxTokens != tc.wantMax {
				t.Errorf("MaxTokens = %d, want %d", cap.got.MaxTokens, tc.wantMax)
			}
			if tc.force != nil && *tc.force && cap.got.ThinkingEffort != "" {
				t.Errorf("forced-on ThinkingEffort = %q, want empty", cap.got.ThinkingEffort)
			}
			if tc.force != nil && !*tc.force && cap.got.ThinkingEffort != tc.effort {
				t.Errorf("forced-off ThinkingEffort = %q, want %q", cap.got.ThinkingEffort, tc.effort)
			}
		})
	}
}

type capPhase struct{}

func (capPhase) ID() string { return P4 }
func (capPhase) Run(context.Context, *Env) error {
	return ErrCap
}

type markerP8 struct{ ran *bool }

func (markerP8) ID() string { return P8 }
func (m markerP8) Run(_ context.Context, e *Env) error {
	*m.ran = true
	e.Run.Accuracy = &schema.Accuracy{Suite: "qbench", Version: "1.0"}
	return nil
}

// P8 is untimed accuracy work exempt from the cap: even when the concurrency phase ends at the
// wall-clock cap, a full run still enters P8 (and the run stays partial).
func TestFullRunReachesP8AfterCap(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	ran := false
	phases := map[string]Phase{}
	for _, id := range []string{P0, P1, P2, P3, P3b, P5, P6, P7} {
		phases[id] = StubPhase{Phase: id}
	}
	phases[P4] = capPhase{}
	phases[P8] = markerP8{ran: &ran}
	run, err := New(Config{Adapter: f, Profile: schema.ProfileFull, Clock: clk, RunID: "cap-p8", Phases: phases}).Run(context.Background())
	if !ran {
		t.Fatal("P8 did not run after the cap ended P4")
	}
	if run.Accuracy == nil || run.Accuracy.Suite != "qbench" {
		t.Fatalf("accuracy section missing: %+v", run.Accuracy)
	}
	if run.Complete || !errors.Is(err, ErrCap) {
		t.Fatalf("cap run: complete=%v err=%v", run.Complete, err)
	}
}
