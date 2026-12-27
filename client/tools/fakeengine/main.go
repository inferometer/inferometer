// Command fakeengine serves a fake llama.cpp that writes text at a known speed, for trying the client without a model
// or a GPU: go run ./tools/fakeengine -addr 127.0.0.1:8080 -tps 50 -draft 4
package main

import (
	"flag"
	"log"
	"net/http"
	"time"

	"github.com/inferometer/inferometer/client/internal/fakeengine"
	"github.com/inferometer/inferometer/schema"
)

func main() {
	addr := flag.String("addr", "127.0.0.1:8080", "listen address")
	tps := flag.Float64("tps", 50, "steps per second (the speed without drafting)")
	draft := flag.Int("draft", 0, "most tokens drafted per step (0 = no drafting)")
	slots := flag.Int("slots", 1, "requests served at once")
	think := flag.Int("think", 0, "tokens of reasoning before every reply, although the request says no")
	opens := flag.Bool("opens", false, "serve /apply-template, and don't think when the reply is already opened")
	block := flag.Bool("block", false, "with -opens: stop thinking only after an empty thinking block")
	flag.Parse()
	e := fakeengine.New(fakeengine.Config{Step: time.Duration(float64(time.Second) / *tps), Prefill: 20 * time.Millisecond, Slots: *slots, DraftMax: *draft, Think: *think, Opens: *opens, NeedsBlock: *block,
		Accept: map[string]float64{schema.TextProse: 0.35, schema.TextCode: 0.65, schema.TextJSON: 0.85}})
	log.Printf("fake engine on http://%s", *addr)
	log.Fatal(http.ListenAndServe(*addr, e))
}
