package drafting

import (
	"encoding/json"
	"flag"
	"os"
	"testing"

	"github.com/inferometer/inferometer/data"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/drafting/savedruns"
)

var update = flag.Bool("update", false, "write the expected states of the saved runs")

const (
	on, off, unknown        = schema.DraftingOn, schema.DraftingOff, schema.DraftingUnknown
	counts, engine, command = schema.DraftingByCounts, schema.DraftingByEngine, schema.DraftingByCommand
)

// What a launch command alone says, per engine. The sources are named in the engine files (data/engines/*.yaml, drafting).
func TestCommands(t *testing.T) {
	covered := map[string]bool{}
	for _, tc := range []struct{ engine, cmd, want string }{
		{"llama.cpp", "llama-server -m m.gguf -ngl 99", off},
		{"llama.cpp", "llama-server -m m.gguf -md d.gguf", on},
		{"llama.cpp", "llama-server -m m.gguf -hfd org/draft:Q4_K_M", on},
		{"llama.cpp", "llama-server -m m.gguf --spec-type draft-mtp,ngram-mod", on},
		{"llama.cpp", "llama-server -m m.gguf --spec-type none", off},
		{"llama.cpp", "llama-server -m m.gguf --spec-default", on},
		{"llama.cpp", "llama-server --fim-qwen-7b-spec", on},
		{"llama.cpp", "LLAMA_ARG_SPEC_TYPE=ngram-simple llama-server -m m.gguf", on},
		{"llama.cpp", "llama-server -m m.gguf -lcs cache.bin", off}, // the file is read only with --spec-type ngram-cache
		{"llama.cpp", "llama-server -m m.gguf --draft-max 8", off},  // a length alone drafts nothing
		{"llama.cpp", "llama-server --models-preset models.ini", unknown},
		{"llamacpp-prism", "llama-server -m m.gguf --spec-type draft-simple -md d.gguf", on},
		{"llamafile", "llamafile --server -m m.gguf -md d.gguf", on},
		{"ik_llama.cpp", "llama-server -m m.gguf --spec-type mtp:n_max=1", on},
		{"ik_llama.cpp", "llama-server -m m.gguf", off},
		{"pxa", "llama-server -m m.gguf", unknown}, // drafts by itself since 5.1.0
		{"pxa", "llama-server -m m.gguf --spec-type none", off},
		{"pxa", "PXA_AUTO_SPEC=0 llama-server -m m.gguf", off},
		{"pxa", "llama-server -m m.gguf --spec-type mtp:n_max=2,p_min=0.6", on},
		{"koboldcpp", "koboldcpp --model m.gguf --usemtp", on},
		{"koboldcpp", "koboldcpp --model m.gguf --draftmodel d.gguf", on},
		{"koboldcpp", "koboldcpp --model m.gguf", off},
		{"koboldcpp", "koboldcpp --config my.kcpps", unknown},
		{"ollama", "ollama serve", unknown},
		{"lmstudio", "lms load m --speculative-draft-mtp", on},
		{"lmstudio", "lms load m", unknown},
		{"vllm", "vllm serve org/m --spec-method mtp --spec-tokens 2", on},
		{"vllm", `vllm serve org/m -sc '{"method":"mtp"}'`, on},
		{"vllm", "vllm serve org/m", off},
		{"vllm", "vllm serve --config c.yaml", unknown},
		{"sglang", "python -m sglang.launch_server --model-path m --speculative-algorithm EAGLE3", on},
		{"sglang", "python -m sglang.launch_server --model-path m", off},
		{"tgi", "docker run -e SPECULATE=3 ghcr.io/huggingface/text-generation-inference --model-id m", on},
		{"tgi", "text-generation-launcher --model-id m", unknown},
		{"tabbyapi", "python main.py --model-name m --draft-mode ngram", on},
		{"tabbyapi", "python main.py --model-name m --draft-mode disabled", off},
		{"tabbyapi", "python main.py --model-name m", unknown},
		{"mlx-lm", "mlx_lm.server --model m --draft-model d", on},
		{"mlx-lm", "mlx_lm.server --model m", off},
		{"strata", "strata --serve --pack m --spec 4", on}, // drafts from repeated text without a draft layer
		{"strata", "strata --serve --pack m --spec 0", off},
		{"strata", "strata --serve --pack m", unknown},
		{"strata", "strata launch --model m --drafting auto", unknown},
		{"polystrata", "strata-poly --serve --model m.gguf", unknown},
		{"polystrata", "strata-poly --serve --model m.gguf --no-draft", unknown}, // still drafts from repeated text
		{"polystrata", "strata-poly --serve --model m.gguf --no-draft --lookup 0", off},
		{"polystrata", "strata-poly --serve --model m.gguf --draft-model d.gguf", on},
		{"rustingstrata", "rustingstrata serve --model m.gguf --mtp 1", on},
		{"rustingstrata", "rustingstrata serve --model m.gguf --mtp", on},
		{"rustingstrata", "rustingstrata serve --model m.gguf --mtp 0", off},
		{"rustingstrata", "rustingstrata serve --model m.gguf", unknown},
		{"basalt", "basalt serve --model m.basalt --mtp d.basalt", on},
		{"basalt", "basalt serve --model m.basalt", unknown},
		{"tegel", "basalt serve --model m.basalt --mtp d.basalt", on},
		{"tegel", "basalt serve --model m.basalt", unknown},
		{"basalt-ampere", "basalt serve --model m.basalt --mtp d.basalt", on},
		{"basalt-ampere", "basalt serve --model m.basalt", unknown},
		{"basalt-ada", "basalt serve --model m.basalt --mtp d.basalt", on},
		{"basalt-ada", "basalt serve --model m.basalt", unknown},
		{"merlin", "merlin serve m --spec dflash2", on},
		{"merlin", "merlin serve m --spec off", off},
		{"merlin", "merlin serve m", unknown},
		{"ninfer", "ninfer-serve m --spec mtp --draft-tokens 3", on},
		{"ninfer", "ninfer-serve m", off},
		{"loominfer", "loom-server model", unknown},             // the loaded model determines the default
		{"loominfer", "loom-server model --draft-k 7", unknown}, // capped by the actual drafter
		{"not-in-the-catalog", "x --spec 3", unknown},
	} {
		covered[tc.engine] = true
		if a := Decide(Evidence{Engine: tc.engine, Command: tc.cmd}); a.State != tc.want {
			t.Errorf("%s: %q is %+v, want %s", tc.engine, tc.cmd, a, tc.want)
		}
	}
	cat, err := data.Load()
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range cat.Engines {
		if !covered[e.Engine] {
			t.Errorf("no command tested for %s", e.Engine)
		}
	}
}

func TestOrderOfEvidence(t *testing.T) {
	yes, no := true, false
	some, zero := &schema.DraftCounts{Offered: 9, Accepted: 4}, &schema.DraftCounts{}
	const drafts, plain = "llama-server -m m.gguf -md d.gguf", "llama-server -m m.gguf"
	for _, tc := range []struct {
		name      string
		e         Evidence
		state, by string
	}{
		{"counted, although the engine says no", Evidence{Reported: &no, Counts: some}, on, counts},
		{"the engine says yes", Evidence{Reported: &yes, Counts: zero}, on, engine},
		{"asked for, but the drafter was not loaded", Evidence{Command: drafts, Reported: &no}, off, engine},
		{"asked for, nothing drafted yet", Evidence{Command: drafts, Counts: zero}, on, command},
		{"asked for, and nothing drafted in the whole run", Evidence{Command: drafts, Counts: zero, Recorded: true, NoneDrafted: true}, off, counts},
		{"the engine says yes, and counts nothing", Evidence{Reported: &yes, Counts: zero, NoneDrafted: true}, on, engine},
		{"counts of zero prove nothing was drafted", Evidence{Counts: zero}, off, counts},
		{"an old run that says it drafted", Evidence{Command: plain, Recorded: true}, on, engine},
		{"a command without drafting", Evidence{Command: plain}, off, command},
		{"no command", Evidence{Flags: map[string]any{"gpu_layers": 99}}, unknown, ""},
		{"no command, but a drafting setting", Evidence{Flags: map[string]any{"draft_model": "d.gguf"}}, on, command},
		{"a flag that was unknown when the run was made", Evidence{Engine: "ik_llama.cpp", Extra: map[string]any{"spec-type": "mtp"}}, on, command},
	} {
		if tc.e.Engine == "" {
			tc.e.Engine = "llama.cpp"
		}
		if a := Decide(tc.e); a.State != tc.state || a.By != tc.by {
			t.Errorf("%s: %+v, want %s by %q", tc.name, a, tc.state, tc.by)
		}
	}
}

// Strata needs --spec for some model files, and then drafts nothing.
func TestFinishedRun(t *testing.T) {
	run := func(replies, drafted int, complete bool) *schema.Run {
		r := &schema.Run{Complete: complete, LongTasks: &schema.LongTasks{Tasks: []schema.LongTask{{}}}}
		r.Engine = schema.EngineInfo{Name: "strata", LaunchCmdRaw: "strata --serve --model m.strata --spec 2", SpecDecoding: true,
			Drafting: &schema.Drafting{State: on, By: command, Counts: &schema.DraftCounts{}}}
		for i := range replies {
			d := &schema.DraftCounts{}
			if i < drafted {
				d.Offered = 3
			}
			r.LongTasks.Tasks[0].Rounds = append(r.LongTasks.Tasks[0].Rounds, schema.LongRound{Timing: &schema.ReplyTiming{Draft: d}})
		}
		return r
	}
	for _, tc := range []struct {
		name string
		r    *schema.Run
		want string
	}{
		{"no draft in 38 replies", run(38, 0, true), off},
		{"too few replies", run(5, 0, true), on},
		{"not finished", run(38, 0, false), on},
		{"one reply drafted", run(38, 1, true), on},
	} {
		if a := Decide(OfRun(tc.r)); a.State != tc.want {
			t.Errorf("%s: %+v", tc.name, a)
		}
		if SettleRun(tc.r); tc.r.Engine.SpecDecoding != (tc.want == on) || tc.r.Engine.Drafting.State != tc.want {
			t.Errorf("%s: settled as %+v", tc.name, tc.r.Engine.Drafting)
		}
	}
}

// The rule on every public run. A run that recorded drafting keeps it; the expected states are reviewed by hand.
func TestSavedRuns(t *testing.T) {
	runs, err := savedruns.All()
	if err != nil {
		t.Fatal(err)
	}
	n := map[string]int{}
	for i := range runs {
		r := &runs[i]
		a := Decide(Evidence{Engine: r.Engine, Command: r.Command, Recorded: r.Recorded})
		n[a.State] += r.Runs
		if r.Recorded && !a.On() {
			t.Errorf("%s: %q lost its label", r.Engine, r.Command)
		}
		if a.On() != r.Recorded {
			t.Logf("label changes: %d run(s) of %s, setting %s: %s", r.Runs, r.Engine, a.Detail, r.Command)
		}
		if *update {
			r.State = a.State
		} else if a.State != r.State {
			t.Errorf("%s: %q is %+v, want %s", r.Engine, r.Command, a, r.State)
		}
	}
	t.Logf("%v", n)
	if n[on]+n[off]+n[unknown] != 702 {
		t.Errorf("%v runs, want 702", n)
	}
	if *update {
		b, _ := json.MarshalIndent(runs, "", " ")
		if err := os.WriteFile("savedruns/runs.json", append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
