// Command draftcheck asks a running engine whether it drafts and times the three fixed texts of BENCHMARK_SPEC §6.7. It uses
// the client's own code, sends nothing anywhere else and records no run. For checking detection against a real engine:
//
//	go run ./tools/draftcheck -endpoint http://127.0.0.1:8080 -cmd "llama-server -m m.gguf" -n 3
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/benchinfo"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
)

type result struct {
	Label        string             `json:"label"`
	Engine       string             `json:"engine"`
	Version      string             `json:"version"`
	Command      string             `json:"command,omitempty"`
	SpecDecoding bool               `json:"spec_decoding"`
	Drafting     *schema.Drafting   `json:"drafting"`
	TextSpeed    []schema.TextSpeed `json:"text_speed"`
	Warnings     []string           `json:"warnings"`
	Seconds      float64            `json:"seconds"`
}

func main() {
	endpoint := flag.String("endpoint", "http://127.0.0.1:8080", "engine address")
	cmd := flag.String("cmd", "", "launch command of the engine, as a person would give it (optional)")
	label := flag.String("label", "", "name of this check in the output")
	n := flag.Int("n", 1, "times to repeat")
	flag.Parse()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	hc := &http.Client{}
	url := strings.TrimRight(*endpoint, "/")
	a, scores := adapters.DetectBest(ctx, url, hc)
	if a == nil {
		log.Fatalf("no engine found at %s (%v)", url, scores)
	}
	doc, _ := benchinfo.Fetch(ctx, hc, url)
	a = benchinfo.Wrap(a, doc)
	phases := map[string]runner.Phase{}
	for _, id := range []string{runner.P1, runner.P3, runner.P3b, runner.P4, runner.P5, runner.P6, runner.P7, runner.P7b, runner.P8} {
		phases[id] = nothing(id)
	}
	enc := json.NewEncoder(os.Stdout)
	for i := range *n {
		start := time.Now()
		run, err := runner.New(runner.Config{Adapter: a, Profile: schema.ProfileFull, Engine: schema.EngineInfo{LaunchCmdRaw: *cmd}, RunID: fmt.Sprintf("draftcheck-%d-%d", start.UnixNano(), i), Phases: phases}).Run(ctx)
		if err != nil {
			log.Fatal(err)
		}
		_ = enc.Encode(result{*label, run.Engine.Name, run.Engine.Version, *cmd, run.Engine.SpecDecoding, run.Engine.Drafting, run.TextSpeed, run.Hardware.DetectionWarnings, time.Since(start).Seconds()})
	}
}

// nothing stands in for the phases this check leaves out.
type nothing string

func (p nothing) ID() string                           { return string(p) }
func (nothing) Run(context.Context, *runner.Env) error { return nil }
