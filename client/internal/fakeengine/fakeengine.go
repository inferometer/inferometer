// Package fakeengine is an HTTP server that looks like llama.cpp's and writes text at a known speed, with or without
// drafting. Tests compare what the client measures with what the engine really did. It runs no model.
package fakeengine

import (
	"encoding/json"
	"fmt"
	"hash/fnv"
	"math/rand/v2"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/longtasks"
	"github.com/inferometer/inferometer/suite/tasks"
)

// Config describes the engine. Decoding is a series of steps of fixed length; a step writes one token, plus the
// drafted tokens the model accepts.
type Config struct {
	Step    time.Duration // time of one step when a single request runs
	Prefill time.Duration // time to the first token
	// PerToken is added to Prefill for every prompt token. Warm: a prompt that came before is read at once, whatever the request says.
	PerToken time.Duration
	Warm     bool
	Slots    int // requests served at once; the others wait
	NCtx     int

	DraftMax int                // most tokens drafted per step; 0 = no drafting
	Accept   map[string]float64 // chance that a drafted token is accepted, by kind of text

	MergeSteps  bool // send the tokens of a step in one chunk (vLLM) instead of one chunk per token (llama.cpp)
	FirstStep   bool // the first chunk already is a whole step, instead of the single token that prefill yields
	HideCounts  bool // report no usage, timings or draft counts
	HideTimings bool // report usage, but no timings or draft counts
	HideDrafts  bool // timings without draft counts, and no /slots: nothing tells that it drafts
	ZeroDrafts  bool // send draft counts of 0 when nothing was drafted (Strata) instead of none (llama.cpp)
	Buffer      bool // hold the whole reply back and send it at the end

	// Reply writes every reply.
	Reply func(kind, prompt string, limit int) string // nil = the right reply to a question of the suite, else filler
	Think int                                         // tokens of reasoning before every reply
	// InText: the reasoning is in the text of the reply. Its opening tag is in the prompt (DeepSeek R1's template), so only the closing one shows.
	InText bool
	// Hidden: the engine sends nothing of the reasoning and does not say that there was any.
	Hidden bool
	// ThinkRaw is Think for raw prompts only. ThinkFor, when set, gives it for a token limit.
	ThinkRaw int
	ThinkFor func(limit int) int
	// Hang: the reply to the n-th request, counted from 1, never comes.
	Hang func(n int) bool
	// SaysStop: the finish reason is "stop" also at the token limit.
	SaysStop bool
	// Opens serves /apply-template. A raw prompt that ends with an opened reply is then answered without the reasoning.
	Opens bool
	// Stubborn: it thinks even then.
	Stubborn bool
	// NeedsBlock: it stops thinking only when the opened reply starts with an empty thinking block. ShowsBlock: its template begins a new reply
	// with the thinking tag; otherwise only the replies to raw prompts show it.
	NeedsBlock, ShowsBlock bool
	// Fail is asked for every generation. n is its number, times how often this prompt has come so far, both from 1. An HTTP status other
	// than 0 is sent instead of a reply; 200 breaks the reply off in the middle.
	Fail func(n, times int) int
}

// EmptyBlock is the empty thinking block that NeedsBlock wants.
const EmptyBlock = "<think>\n\n</think>\n\n"

// Truth is what the engine really did for one request.
type Truth struct {
	Kind   string
	Prompt string
	Tokens int // tokens sent
	// Rate is the decode speed over the whole steps after the first token, in tokens per second, by the engine's clock.
	Rate     float64
	Together int // most requests being written at once
}

// Engine is a running fake.
type Engine struct {
	cfg   Config
	slots chan struct{}

	mu     sync.Mutex
	active int
	asked  int
	times  map[string]int // by prompt
	done   []Truth
	right  map[string]known // by the text of a question
}

// known is a question of the suite with a right reply.
type known struct{ kind, reply string }

func New(cfg Config) *Engine {
	cfg.Slots = max(1, cfg.Slots)
	if cfg.NCtx == 0 {
		cfg.NCtx = 32768
	}
	e := &Engine{cfg: cfg, slots: make(chan struct{}, cfg.Slots), right: map[string]known{}, times: map[string]int{}}
	for _, it := range tasks.QuickItems() {
		e.right[it.Prompt] = known{schema.TextProse, tasks.QuickReply(it)}
	}
	for _, id := range longtasks.IDs {
		kind := schema.TextCode
		if id == longtasks.Boxes {
			kind = schema.TextJSON // lists of numbers: as easy to guess as JSON
		}
		for round := range longtasks.Rounds(id) {
			if id == longtasks.Cheaper && round%2 == 1 {
				continue // the second try has the question of the first one in front of it
			}
			ms := longtasks.Messages(id, round, "")
			e.right[ms[len(ms)-1].Content] = known{kind, longtasks.Reference(id, round)}
		}
	}
	return e
}

// lookup finds the question that a conversation ends with. A second try at a question follows the first reply.
func (e *Engine) lookup(users []string) (known, bool) {
	for i := len(users) - 1; i >= 0 && i >= len(users)-2; i-- {
		if k, ok := e.right[users[i]]; ok {
			return k, true
		}
	}
	return known{}, false
}

// Served returns what the engine did for every generation so far, in the order they ended.
func (e *Engine) Served() []Truth {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]Truth(nil), e.done...)
}

// KindOf guesses the kind of text a prompt asks for.
func KindOf(prompt string) string {
	switch {
	case strings.Contains(prompt, "JSON"):
		return schema.TextJSON
	case strings.Contains(prompt, "Python"):
		return schema.TextCode
	}
	return schema.TextProse
}

// filler is text of any length.
func filler(tokens int) string {
	const s = "The next step follows from the one before it. "
	return strings.Repeat(s, 1+tokens*4/len(s))[:tokens*4]
}

func split(s string, n int) []string {
	var out []string
	r := []rune(s)
	for i := 0; i < len(r); i += n {
		out = append(out, string(r[i:min(len(r), i+n)]))
	}
	return out
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func (e *Engine) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/health":
		writeJSON(w, map[string]string{"status": "ok"})
	case "/props":
		writeJSON(w, map[string]any{"default_generation_settings": map[string]any{"n_ctx": e.cfg.NCtx}, "total_slots": e.cfg.Slots,
			"model_path": "/models/Fake-8B-Q4_K_M.gguf", "chat_template": "{{ messages }}", "build_info": "b12833-1a2b3c4d"})
	case "/slots":
		if e.cfg.HideDrafts {
			http.NotFound(w, r)
			return
		}
		writeJSON(w, []any{map[string]any{"id": 0, "speculative": e.cfg.DraftMax > 0}})
	case "/v1/models":
		writeJSON(w, map[string]any{"object": "list", "data": []any{map[string]any{"id": "Fake-8B-Q4_K_M.gguf"}}})
	case "/tokenize":
		var body struct{ Content string }
		_ = json.NewDecoder(r.Body).Decode(&body)
		writeJSON(w, map[string]any{"tokens": make([]int, len(split(body.Content, 4)))})
	case "/apply-template":
		if !e.cfg.Opens {
			http.NotFound(w, r)
			return
		}
		var body struct{ Messages []adapters.Message }
		_ = json.NewDecoder(r.Body).Decode(&body)
		var sb strings.Builder
		for _, m := range body.Messages {
			sb.WriteString("<|" + m.Role + "|>" + m.Content + "<|end|>")
		}
		if n := len(body.Messages); n > 0 && body.Messages[n-1].Role == "user" {
			sb.WriteString("<|assistant|>")
			if e.cfg.ShowsBlock {
				sb.WriteString("<think>\n")
			}
		}
		writeJSON(w, map[string]string{"prompt": sb.String()})
	case "/v1/completions", "/v1/chat/completions":
		e.generate(w, r, strings.Contains(r.URL.Path, "chat"))
	default:
		http.NotFound(w, r)
	}
}

func (e *Engine) generate(w http.ResponseWriter, r *http.Request, chat bool) {
	var req struct {
		Prompt   string
		Messages []struct {
			Role    string
			Content any
		}
		MaxTokens int  `json:"max_tokens"`
		IgnoreEOS bool `json:"ignore_eos"`
		Continue  bool `json:"continue_final_message"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	prompt, think := req.Prompt, e.cfg.Think
	begun, blocked := strings.CutSuffix(prompt, EmptyBlock)
	opened := !chat && strings.HasSuffix(begun, "<|assistant|>") // from /apply-template
	var users []string
	if chat {
		if n := len(req.Messages); n > 0 && req.Continue && req.Messages[n-1].Role == "assistant" {
			opened, blocked = true, req.Messages[n-1].Content == EmptyBlock
		}
		for _, m := range req.Messages {
			if text, _ := m.Content.(string); m.Role != "assistant" {
				users = append(users, text)
			}
		}
	} else if opened {
		for _, part := range strings.Split(prompt, "<|end|>") {
			if text, ok := strings.CutPrefix(part, "<|user|>"); ok {
				users = append(users, text)
			}
		}
	}
	if !chat && e.cfg.ThinkRaw > 0 {
		think = e.cfg.ThinkRaw
	}
	if e.cfg.ThinkFor != nil {
		think = e.cfg.ThinkFor(req.MaxTokens)
	}
	if opened && !e.cfg.Stubborn && (blocked || !e.cfg.NeedsBlock) {
		think = 0
	}
	if len(users) > 0 {
		prompt = users[len(users)-1]
	}
	e.mu.Lock()
	e.asked++
	e.times[prompt]++
	number, times := e.asked, e.times[prompt]
	e.mu.Unlock()
	status := 0
	if e.cfg.Fail != nil {
		status = e.cfg.Fail(number, times)
	}
	if status != 0 && status != http.StatusOK {
		http.Error(w, `{"error":{"message":"the fake engine fails on purpose"}}`, status)
		return
	}
	if e.cfg.Hang != nil && e.cfg.Hang(number) {
		<-r.Context().Done()
		return
	}
	limit := max(1, req.MaxTokens)
	q, isKnown := e.lookup(users)
	kind := q.kind
	switch {
	case len(users) == 0:
		kind = schema.TextProse // the speed tests continue book text
	case !isKnown:
		kind = KindOf(prompt)
	}
	text := q.reply
	switch {
	case e.cfg.Reply != nil:
		text = e.cfg.Reply(kind, prompt, limit)
	case !isKnown:
		text = filler(limit + 50)
	}
	pieces := split(text, 4)
	if think > 0 && (e.cfg.InText || !chat) {
		pieces = append([]string{"</think>\n\n"}, pieces...)
	}
	for i := 0; i < think; i++ {
		pieces = append([]string{"hmm "}, pieces...)
	}
	if think > 0 && !chat && !e.cfg.ShowsBlock {
		pieces[0] = "<think>\n"
	}
	for req.IgnoreEOS && len(pieces) < limit {
		pieces = append(pieces, "and ")
	}
	finish := "stop"
	if len(pieces) > limit {
		pieces, finish = pieces[:limit], "length"
	}
	if e.cfg.SaysStop {
		finish = "stop"
	}

	e.slots <- struct{}{}
	defer func() { <-e.slots }()
	e.count(1)
	defer e.count(-1)

	h := fnv.New64a()
	h.Write([]byte(prompt))
	rng := rand.New(rand.NewPCG(h.Sum64(), 1))
	w.Header().Set("Content-Type", "text/event-stream")
	fl := w.(http.Flusher)
	field := func(i int) string {
		if i < think && !e.cfg.InText && !e.cfg.Hidden {
			return "reasoning_content"
		}
		return "content"
	}
	send := func(from, to int, more map[string]any) {
		ch := map[string]any{}
		if from < to {
			s := strings.Join(pieces[from:to], "")
			if e.cfg.Hidden && from < think {
				s = ""
			}
			if chat {
				ch["delta"] = map[string]string{field(from): s}
			} else {
				ch["text"] = s
			}
		}
		obj := map[string]any{"object": "chunk", "choices": []any{ch}}
		for k, v := range more {
			if k == "finish_reason" {
				ch[k] = v
			} else {
				obj[k] = v
			}
		}
		b, _ := json.Marshal(obj)
		fmt.Fprintf(w, "data: %s\n\n", b)
	}

	breakAt := len(pieces) + 1
	if status == http.StatusOK {
		breakAt = len(pieces) / 2
	}
	next := time.Now()
	if !e.cfg.Warm || times == 1 {
		next = next.Add(e.cfg.Prefill + time.Duration(len(split(prompt, 4)))*e.cfg.PerToken)
	}
	var firstAt, lastAt time.Time
	pos, offered, accepted, steps, after, together := 0, 0, 0, 0, 0, 1
	for first := true; pos < len(pieces); first = false {
		n := 1
		if e.cfg.DraftMax > 0 && (!first || e.cfg.FirstStep) {
			offered += e.cfg.DraftMax
			for k := 0; k < e.cfg.DraftMax && rng.Float64() < e.cfg.Accept[kind]; k++ {
				n++
				accepted++
			}
		}
		if !first {
			d, now := e.stepTime()
			together = max(together, now)
			next = next.Add(d)
			steps++
			after += n
		}
		time.Sleep(time.Until(next))
		if lastAt = time.Now(); first {
			firstAt = lastAt
		}
		if r.Context().Err() != nil || pos >= breakAt {
			return
		}
		to := min(len(pieces), pos+n)
		if !e.cfg.Buffer {
			if e.cfg.MergeSteps {
				send(pos, to, nil)
			} else {
				for ; pos < to; pos++ {
					send(pos, pos+1, nil)
				}
			}
			fl.Flush()
		}
		pos = to
	}
	if e.cfg.Buffer {
		for i := range pieces {
			send(i, i+1, nil)
		}
	}
	busy := lastAt.Sub(firstAt)
	last := map[string]any{"finish_reason": finish}
	if !e.cfg.HideCounts {
		last["usage"] = map[string]int{"prompt_tokens": len(split(prompt, 4)), "completion_tokens": len(pieces)}
		if !e.cfg.HideTimings {
			t := map[string]any{"prompt_n": len(split(prompt, 4)), "prompt_ms": e.cfg.Prefill.Seconds() * 1000, "predicted_n": len(pieces), "cache_n": 0}
			if busy > 0 {
				t["predicted_ms"] = busy.Seconds() * 1000
				t["predicted_per_second"] = float64(len(pieces)) / busy.Seconds()
			}
			if offered > 0 && !e.cfg.HideDrafts || e.cfg.ZeroDrafts {
				t["draft_n"], t["draft_n_accepted"] = offered, accepted
			}
			last["timings"] = t
		}
	}
	tr := Truth{Kind: kind, Prompt: prompt, Tokens: len(pieces), Together: together}
	if steps > 0 {
		tr.Rate = float64(after) / busy.Seconds()
	}
	e.mu.Lock()
	e.done = append(e.done, tr)
	e.mu.Unlock()
	send(0, 0, last)
	fmt.Fprint(w, "data: [DONE]\n\n")
	fl.Flush()
}

func (e *Engine) count(d int) {
	e.mu.Lock()
	e.active += d
	e.mu.Unlock()
}

// stepTime is the length of the next step and the number of requests that share the engine: each further one makes every
// step half a step longer.
func (e *Engine) stepTime() (time.Duration, int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return time.Duration(float64(e.cfg.Step) * (1 + 0.5*float64(e.active-1))), e.active
}

// Rate is the speed the engine is set to for a kind of text when it serves one request.
func (c Config) Rate(kind string) float64 {
	perStep, p := 1.0, 1.0
	for k := 0; k < c.DraftMax; k++ {
		p *= c.Accept[kind]
		perStep += p
	}
	return perStep / c.Step.Seconds()
}
