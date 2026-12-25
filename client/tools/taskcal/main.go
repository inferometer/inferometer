// Command taskcal measures the difficulty of the task suite (BENCHMARK_SPEC §8) against a local engine. It runs the
// normal detection and task phases of the standard profile and nothing else, so prompts, limits, order, thinking-off
// and grading are those of a real run. It has no upload code and accepts only a loopback address; the results go to
// one JSON file.
//
//	go run ./tools/taskcal -url http://127.0.0.1:8191 -label qwen-9b-q4 -out qwen-9b-q4.json
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/phases"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/tasks"
)

// attempt is one request of an item. A reply that was all reasoning adds a second one.
type attempt struct {
	MaxTokens int     `json:"max_tokens"`
	Prompt    int     `json:"prompt_tokens"`
	Generated int     `json:"generated_tokens"`
	Finish    string  `json:"finish"`
	PromptS   float64 `json:"prompt_s"`
	GenS      float64 `json:"gen_s"`
	Err       string  `json:"err,omitempty"`
}

type itemResult struct {
	schema.TaskItem
	Prompt   string    `json:"prompt"`
	Answer   string    `json:"answer"`
	Attempts []attempt `json:"attempts"`
}

type result struct {
	Label    string            `json:"label"`
	Note     string            `json:"note"` // engine commit, model file, flags
	Suite    string            `json:"suite"`
	Started  time.Time         `json:"started"`
	WallS    float64           `json:"wall_s"`
	Engine   schema.EngineInfo `json:"engine"`
	Complete bool              `json:"complete"`
	Items    []itemResult      `json:"items"`
}

// recorder keeps the cost of every request, keyed by prompt.
type recorder struct {
	adapters.Adapter
	mu sync.Mutex
	by map[string][]attempt
}

func (r *recorder) Complete(ctx context.Context, req adapters.GenRequest) (adapters.GenResult, error) {
	res, err := r.Adapter.Complete(ctx, req)
	if len(req.Messages) == 0 {
		return res, err
	}
	a := attempt{MaxTokens: req.MaxTokens, Prompt: res.PromptTokens, Generated: res.CompletionTokens, Finish: res.FinishReason}
	if n := res.Native; n != nil {
		a.PromptS, a.GenS = n.PromptMs/1000, n.GenMs/1000
	}
	if err != nil {
		a.Err = err.Error()
	}
	key := req.Messages[len(req.Messages)-1].Content
	r.mu.Lock()
	r.by[key] = append(r.by[key], a)
	r.mu.Unlock()
	return res, err
}

func main() {
	base := flag.String("url", "", "engine address (loopback only)")
	engine := flag.String("engine", "llama.cpp", "engine adapter")
	label := flag.String("label", "", "name of this configuration")
	note := flag.String("note", "", "engine commit, model file and flags, stored as given")
	out := flag.String("out", "", "result file")
	families := flag.String("families", "", "comma-separated families (default: all)")
	first := flag.Int("first", 0, "first item index")
	n := flag.Int("n", tasks.FixedPerFamily, "items per family")
	flag.Parse()
	u, err := url.Parse(*base)
	if err != nil || (u.Hostname() != "127.0.0.1" && u.Hostname() != "localhost") || *out == "" || *label == "" {
		log.Fatal("need -url http://127.0.0.1:<port>, -label and -out")
	}
	names := tasks.Names(2)
	if *families != "" {
		names = strings.Split(*families, ",")
	}
	var set []tasks.Item
	for _, f := range names {
		for i := *first; i < *first+*n; i++ {
			it, ok := tasks.ItemAt(2, f, i)
			if !ok {
				log.Fatalf("unknown family %q", f)
			}
			set = append(set, it)
		}
	}
	factory, ok := adapters.ForEngine(*engine)
	if !ok {
		log.Fatalf("unknown engine %q", *engine)
	}
	rec := &recorder{Adapter: factory(*base, "", nil), by: map[string][]attempt{}}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	// The runner needs the model's identity before the first request to pick its thinking-off spelling.
	_, model, err := rec.Probe(ctx)
	if err != nil {
		log.Fatal(err)
	}
	res := result{Label: *label, Note: *note, Suite: schema.SuiteVersion, Started: time.Now()}
	last := time.Now()
	run, rerr := runner.New(runner.Config{
		Adapter: rec, Profile: schema.ProfileStandard, Model: model,
		Phases: map[string]runner.Phase{
			runner.P2: runner.StubPhase{Phase: runner.P2}, runner.P3: runner.StubPhase{Phase: runner.P3},
			runner.P3b: runner.StubPhase{Phase: runner.P3b}, runner.P4: runner.StubPhase{Phase: runner.P4},
			runner.P5: runner.StubPhase{Phase: runner.P5}, runner.P7: phases.Tasks{Set: set},
		},
		Progress: func(ev runner.Event) {
			if ev.Phase == runner.P7 && time.Since(last) > 20*time.Second {
				last = time.Now()
				fmt.Printf("%s %s %d/%d\n", time.Now().Format("15:04:05"), ev.Name, ev.Done, ev.Total)
			}
		},
	}).Run(ctx)
	res.WallS, res.Engine, res.Complete = time.Since(res.Started).Seconds(), run.Engine, run.Complete
	if run.Tasks != nil {
		for _, ti := range run.Tasks.Items {
			it, _ := tasks.ItemAt(2, ti.Family, ti.Index)
			res.Items = append(res.Items, itemResult{TaskItem: ti, Prompt: it.Prompt, Answer: it.Answer, Attempts: rec.by[it.Prompt]})
		}
		for _, f := range names {
			s := run.Tasks.Summary[f]
			fmt.Printf("%-13s %3d/%-3d cut off %d, errors %d\n", f, s.Correct, s.N, s.Truncated, s.Errors)
		}
	}
	b, err := json.MarshalIndent(res, "", " ")
	if err != nil {
		log.Fatal(err)
	}
	if err := os.WriteFile(*out, b, 0o644); err != nil {
		log.Fatal(err)
	}
	if rerr != nil {
		log.Fatal(rerr)
	}
}
