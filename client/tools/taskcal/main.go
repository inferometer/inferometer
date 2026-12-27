// Command taskcal runs the quick questions and the long tasks (BENCHMARK_SPEC §8) against a local engine, exactly as a standard run asks
// them, and nothing else. With -profile reasoning it runs only the long tasks, with the model's thinking. It has no upload code and accepts only a loopback address; every reply goes to one JSON file.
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
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/phases"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/schema"
)

type result struct {
	Label     string            `json:"label"`
	Note      string            `json:"note"` // engine commit, model file, flags
	Suite     string            `json:"suite"`
	Started   time.Time         `json:"started"`
	WallS     float64           `json:"wall_s"`
	Engine    schema.EngineInfo `json:"engine"`
	Complete  bool              `json:"complete"`
	Tasks     *schema.Tasks     `json:"tasks"`
	LongTasks *schema.LongTasks `json:"long_tasks"`
}

func main() {
	base := flag.String("url", "", "engine address (loopback only)")
	engine := flag.String("engine", "llama.cpp", "engine adapter")
	profile := flag.String("profile", string(schema.ProfileStandard), "standard | reasoning")
	label := flag.String("label", "", "name of this configuration")
	note := flag.String("note", "", "engine commit, model file and flags, stored as given")
	out := flag.String("out", "", "result file")
	noLimit := flag.Bool(taskgrade.NoTimeLimitFlag, false, "run the questions however long they are predicted to take")
	flag.Parse()
	u, err := url.Parse(*base)
	if err != nil || (u.Hostname() != "127.0.0.1" && u.Hostname() != "localhost") || *out == "" || *label == "" {
		log.Fatal("need -url http://127.0.0.1:<port>, -label and -out")
	}
	if p := schema.Profile(*profile); p != schema.ProfileStandard && p != schema.ProfileReasoning {
		log.Fatal("-profile must be standard or reasoning")
	}
	factory, ok := adapters.ForEngine(*engine)
	if !ok {
		log.Fatalf("unknown engine %q", *engine)
	}
	ad := factory(*base, "", nil)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	// The runner needs the model's identity before the first request to pick its thinking-off spelling.
	_, model, err := ad.Probe(ctx)
	if err != nil {
		log.Fatal(err)
	}
	parts := map[string]runner.Phase{runner.P7: phases.Tasks{}}
	for _, id := range []string{runner.P2, runner.P3, runner.P3b, runner.P3c, runner.P4, runner.P5, runner.P7b} {
		parts[id] = runner.StubPhase{Phase: id}
	}
	started := time.Now()
	run, rerr := runner.New(runner.Config{Adapter: ad, Profile: schema.Profile(*profile), Model: model, Phases: parts, NoTimeLimit: *noLimit,
		Progress: func(ev runner.Event) {
			switch at := time.Now().Format("15:04:05"); {
			case ev.Phase == runner.P7 && ev.Kind == "item":
				fmt.Printf("%s %s %d/%d\n", at, ev.Name, ev.Done, ev.Total)
			case ev.Phase == runner.P7 && ev.Kind == "note":
				fmt.Println(at, ev.Msg)
			}
		},
	}).Run(ctx)
	if run.Tasks != nil {
		fmt.Println(strings.Join(taskgrade.QuickLines(run.Tasks), "\n"))
	}
	if run.LongTasks != nil {
		fmt.Println(strings.Join(taskgrade.LongLines(run.LongTasks), "\n"))
	}
	b, err := json.MarshalIndent(result{Label: *label, Note: *note, Suite: schema.SuiteVersion, Started: started, WallS: time.Since(started).Seconds(),
		Engine: run.Engine, Complete: run.Complete, Tasks: run.Tasks, LongTasks: run.LongTasks}, "", " ")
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
