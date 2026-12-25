package phases

import (
	"context"
	"testing"
	"testing/synctest"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/fakeengine"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/textspeed"
)

// A drafting engine that tells nobody must be suspected from its speeds, never labelled. One that does not draft must not
// even get the extra test.
func TestSuspectedDrafting(t *testing.T) {
	accept := map[string]float64{schema.TextProse: 0.3, schema.TextCode: 0.6, schema.TextJSON: 0.9}
	reply := func(kind, prompt string, limit int) string {
		n := min(limit, 100+len(prompt)%80)
		out := make([]byte, 4*n)
		for i := range out {
			out[i] = 'w'
		}
		return string(out)
	}
	for _, c := range []struct {
		name  string
		cmd   string
		cfg   fakeengine.Config
		texts int
		want  bool
	}{
		{"drafts in secret", "", fakeengine.Config{DraftMax: 4, Accept: accept, HideDrafts: true}, 3, true},
		{"drafts in secret, four at once", "", fakeengine.Config{DraftMax: 4, Accept: accept, HideDrafts: true, Slots: 4}, 3, true},
		{"its command hides a config file", "llama-server -m m.gguf", fakeengine.Config{DraftMax: 4, Accept: accept, HideDrafts: true}, 3, true},
		{"does not draft", "", fakeengine.Config{HideDrafts: true}, 0, false},
		{"does not draft, four at once", "", fakeengine.Config{HideDrafts: true, Slots: 4}, 0, false},
		{"drafts and says so", "", fakeengine.Config{DraftMax: 4, Accept: accept}, 0, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				c.cfg.Step, c.cfg.Reply = 20*time.Millisecond, reply
				eng := fakeengine.New(c.cfg)
				f, _ := adapters.Get("llama.cpp")
				res, err := runner.New(runner.Config{Adapter: f("http://fake", "", eng.Client()), Profile: schema.ProfileStandard, Clock: runner.RealClock,
					Engine: schema.EngineInfo{LaunchCmdRaw: c.cmd},
					Phases: map[string]runner.Phase{runner.P1: none(runner.P1), runner.P3: none(runner.P3), runner.P3b: none(runner.P3b), runner.P3c: none(runner.P3c), runner.P4: none(runner.P4), runner.P5: none(runner.P5),
						runner.P6: none(runner.P6), runner.P7: Tasks{}}}).Run(context.Background())
				if err != nil {
					t.Fatal(err)
				}
				d := res.Engine.Drafting
				if (d.Suspected != nil) != c.want || len(res.TextSpeed) != c.texts {
					t.Fatalf("suspected %+v after %d texts, want %v after %d; drafting %+v", d.Suspected, len(res.TextSpeed), c.want, c.texts, d)
				}
				if drafts := c.cfg.DraftMax > 0 && !c.cfg.HideDrafts; res.Engine.SpecDecoding != drafts || (d.State == schema.DraftingOn) != drafts {
					t.Errorf("spec_decoding %v, %+v", res.Engine.SpecDecoding, d)
				}
				if s := d.Suspected; s != nil {
					t.Logf("tasks %+v, texts %+v", s.Tasks, s.Texts)
					if s.Texts.Fast != schema.TextJSON || s.Texts.FastTG < textspeed.SuspectRatio*s.Texts.SlowTG {
						t.Errorf("texts %+v", s.Texts)
					}
				}
			})
		})
	}
}

type none string

func (p none) ID() string                           { return string(p) }
func (none) Run(context.Context, *runner.Env) error { return nil }
