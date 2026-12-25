// Command enginecheck runs only the graded engine checks of BENCHMARK_SPEC §6.5 (chat over several turns, tool calls, JSON output) against a
// running engine and prints the grades and every reply. It uses the client's own code, sends nothing anywhere else and records no run:
//
//	go run ./tools/enginecheck -endpoint http://127.0.0.1:8080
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
	"github.com/inferometer/inferometer/suite/checks"
)

func main() {
	endpoint := flag.String("endpoint", "http://127.0.0.1:8080", "engine address")
	cmd := flag.String("cmd", "", "launch command of the engine, as a person would give it (optional)")
	label := flag.String("label", "", "name of this check in the output")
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
	for _, id := range []string{runner.P1, runner.P3, runner.P3b, runner.P4, runner.P6, runner.P7, runner.P7b, runner.P8} {
		phases[id] = nothing(id)
	}
	start := time.Now()
	run, err := runner.New(runner.Config{Adapter: a, Profile: schema.ProfileStandard, Engine: schema.EngineInfo{LaunchCmdRaw: *cmd},
		RunID: fmt.Sprintf("enginecheck-%d", start.UnixNano()), Phases: phases}).Run(ctx)
	if err != nil {
		log.Fatal(err)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", " ")
	_ = enc.Encode(map[string]any{"label": *label, "engine": run.Engine.Name, "version": run.Engine.Version, "seconds": time.Since(start).Seconds(),
		"summary": checks.Summary(run), "replies": run.EngineChecks, "skips": run.Skips, "warnings": run.Hardware.DetectionWarnings})
}

// nothing stands in for the phases this check leaves out.
type nothing string

func (p nothing) ID() string                           { return string(p) }
func (nothing) Run(context.Context, *runner.Env) error { return nil }
