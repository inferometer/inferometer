package adapters

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/iotest"
	"time"
)

// mkAd builds an adapter through the registry (declarative profiles or Go engines).
func mkAd(t *testing.T, name, url, model string) Adapter {
	t.Helper()
	f, ok := Get(name)
	if !ok {
		t.Fatalf("adapter %q not registered", name)
	}
	return f(url, model, nil)
}

func fixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func fx(t *testing.T, name, ctype string) http.HandlerFunc {
	b := fixture(t, name)
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", ctype)
		_, _ = w.Write(b)
	}
}

// fake starts a server with exact-path routes; unknown paths 404. It records request bodies per path.
type fakeSrv struct {
	*httptest.Server
	mu     sync.Mutex
	bodies map[string][]map[string]any
}

func fake(t *testing.T, routes map[string]http.HandlerFunc) *fakeSrv {
	f := &fakeSrv{bodies: map[string][]map[string]any{}}
	f.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			var m map[string]any
			b, _ := io.ReadAll(r.Body)
			_ = json.Unmarshal(b, &m)
			f.mu.Lock()
			f.bodies[r.URL.Path] = append(f.bodies[r.URL.Path], m)
			f.mu.Unlock()
			r.Body = io.NopCloser(strings.NewReader(string(b)))
		}
		h, ok := routes[r.URL.Path]
		if !ok {
			http.NotFound(w, r)
			return
		}
		h(w, r)
	}))
	t.Cleanup(f.Close)
	return f
}

func (f *fakeSrv) last(path string) map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	b := f.bodies[path]
	if len(b) == 0 {
		return nil
	}
	return b[len(b)-1]
}

func llamaRoutes(t *testing.T) map[string]http.HandlerFunc {
	return map[string]http.HandlerFunc{
		"/props":               fx(t, "llamacpp/props.json", "application/json"),
		"/health":              fx(t, "llamacpp/health.json", "application/json"),
		"/v1/models":           fx(t, "llamacpp/models.json", "application/json"),
		"/tokenize":            fx(t, "llamacpp/tokenize.json", "application/json"),
		"/v1/chat/completions": fx(t, "llamacpp/chat_stream.sse", "text/event-stream"),
		"/v1/completions":      fx(t, "llamacpp/chat_stream.sse", "text/event-stream"),
	}
}

func ollamaRoutes(t *testing.T) map[string]http.HandlerFunc {
	return map[string]http.HandlerFunc{
		"/api/version":  fx(t, "ollama/version.json", "application/json"),
		"/api/tags":     fx(t, "ollama/tags.json", "application/json"),
		"/api/show":     fx(t, "ollama/show.json", "application/json"),
		"/api/ps":       fx(t, "ollama/ps.json", "application/json"),
		"/api/chat":     fx(t, "ollama/chat_stream.ndjson", "application/x-ndjson"),
		"/api/generate": fx(t, "ollama/chat_stream.ndjson", "application/x-ndjson"),
		"/v1/models": func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen3:8b","owned_by":"library"}]}`))
		},
	}
}

func vllmRoutes(t *testing.T) map[string]http.HandlerFunc {
	return map[string]http.HandlerFunc{
		"/version":             fx(t, "vllm/version.json", "application/json"),
		"/v1/models":           fx(t, "vllm/models.json", "application/json"),
		"/tokenize":            fx(t, "vllm/tokenize.json", "application/json"),
		"/metrics":             fx(t, "vllm/metrics.txt", "text/plain"),
		"/v1/completions":      fx(t, "vllm/completions_stream.sse", "text/event-stream"),
		"/v1/chat/completions": fx(t, "vllm/completions_stream.sse", "text/event-stream"),
	}
}

// ---------- SSE parser ----------

func TestReadSSE(t *testing.T) {
	cases := []struct {
		name, in string
		want     []string
	}{
		{"basic", "data: a\n\ndata: b\n\n", []string{"a", "b"}},
		{"crlf", "data: a\r\n\r\ndata: b\r\n\r\n", []string{"a", "b"}},
		{"comments", ": keepalive\n\ndata: a\n: note\n\n", []string{"a"}},
		{"multiline", "data: a\ndata: b\n\n", []string{"a\nb"}},
		{"nospace", "data:a\n\n", []string{"a"}},
		{"no trailing blank", "data: a\n\ndata: b", []string{"a", "b"}},
		{"event field", "event: ping\ndata: x\n\n", []string{"x"}},
		{"done stops", "data: a\n\ndata: [DONE]\n\ndata: after\n\n", []string{"a", "[DONE]"}},
		{"empty events skipped", "\n\n\ndata: a\n\n\n", []string{"a"}},
		{"long line", "data: " + strings.Repeat("x", 300000) + "\n\n", []string{strings.Repeat("x", 300000)}},
	}
	for _, c := range cases {
		for _, wrap := range []string{"plain", "onebyte"} {
			t.Run(c.name+"/"+wrap, func(t *testing.T) {
				var r io.Reader = strings.NewReader(c.in)
				if wrap == "onebyte" {
					r = iotest.OneByteReader(r)
				}
				var got []string
				err := readSSE(r, func(ev sseEvent) (bool, error) {
					got = append(got, ev.Data)
					return ev.Data == "[DONE]", nil
				})
				if err != nil {
					t.Fatal(err)
				}
				if strings.Join(got, "|") != strings.Join(c.want, "|") {
					t.Fatalf("got %d events %q want %q", len(got), got, c.want)
				}
			})
		}
	}
}

func TestReadSSEReaderError(t *testing.T) {
	boom := errors.New("boom")
	r := io.MultiReader(strings.NewReader("data: a\n\n"), iotest.ErrReader(boom))
	n := 0
	err := readSSE(r, func(sseEvent) (bool, error) { n++; return false, nil })
	if !errors.Is(err, boom) || n != 1 {
		t.Fatalf("err=%v n=%d", err, n)
	}
}

// ---------- OAI client ----------

func TestOAIBodyChatVsCompletions(t *testing.T) {
	seed := 7
	req := GenRequest{Messages: []Message{{Role: "user", Content: "hi"}}, Prompt: "p", MaxTokens: 5, Temperature: 0, TopK: 1, Seed: &seed,
		Logprobs: true, TopLogprobs: 5, ResponseFormat: json.RawMessage(`{"type":"json_object"}`), DisableThinking: true,
		Extra: map[string]any{"foo": "bar"}}
	chat := buildOAIBody(req, "m", true)
	if chat["logprobs"] != true || chat["top_logprobs"] != 5 || chat["stream"] != true {
		t.Fatalf("chat body %v", chat)
	}
	if _, ok := chat["messages"]; !ok {
		t.Fatal("no messages")
	}
	if so := chat["stream_options"].(map[string]any); so["include_usage"] != true {
		t.Fatal("include_usage")
	}
	kw := chat["chat_template_kwargs"].(map[string]any)
	if kw["enable_thinking"] != false {
		t.Fatal("thinking")
	}
	comp := buildOAIBody(req, "m", false)
	if comp["logprobs"] != 5 || comp["prompt"] != "p" {
		t.Fatalf("completions body %v", comp)
	}
	if _, ok := comp["chat_template_kwargs"]; ok {
		t.Fatal("completions must not carry chat_template_kwargs")
	}
	if _, ok := comp["top_logprobs"]; ok {
		t.Fatal("completions must not carry top_logprobs")
	}
}

func TestOAIStreamErrors(t *testing.T) {
	t.Run("http status", func(t *testing.T) {
		f := fake(t, map[string]http.HandlerFunc{"/v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, `{"error":"model not loaded"}`, http.StatusServiceUnavailable)
		}})
		_, err := mkAd(t, "generic", f.URL, "m").Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}})
		var he *HTTPError
		if !errors.As(err, &he) || he.Status != 503 || !strings.Contains(he.Body, "model not loaded") {
			t.Fatalf("err=%v", err)
		}
	})
	t.Run("mid-stream error", func(t *testing.T) {
		f := fake(t, map[string]http.HandlerFunc{"/v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: {\"error\":{\"message\":\"OOM\",\"type\":\"server_error\"}}\n\n")
		}})
		res, err := mkAd(t, "generic", f.URL, "m").Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}})
		if err == nil || !strings.Contains(err.Error(), "OOM") {
			t.Fatalf("err=%v", err)
		}
		if res.Text != "a" {
			t.Fatalf("partial text %q", res.Text)
		}
	})
	t.Run("cancel", func(t *testing.T) {
		f := fake(t, map[string]http.HandlerFunc{"/v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n")
			w.(http.Flusher).Flush()
			<-r.Context().Done()
		}})
		ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
		defer cancel()
		_, err := mkAd(t, "generic", f.URL, "m").Complete(ctx, GenRequest{Messages: []Message{{Role: "user", Content: "x"}}})
		if err == nil || !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("err=%v", err)
		}
	})
	t.Run("non-stream json fallback", func(t *testing.T) {
		f := fake(t, map[string]http.HandlerFunc{"/v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"choices":[{"message":{"content":"whole"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`)
		}})
		res, err := mkAd(t, "generic", f.URL, "m").Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}})
		if err != nil || res.Text != "whole" || res.CompletionTokens != 1 {
			t.Fatalf("res=%+v err=%v", res, err)
		}
	})
}

// TestOAITimingScripted replays a scripted stream with known delays and checks the recorded marks.
func TestOAITimingScripted(t *testing.T) {
	const tol = 15 * time.Millisecond
	f := fake(t, map[string]http.HandlerFunc{"/v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl := w.(http.Flusher)
		w.WriteHeader(200)
		time.Sleep(80 * time.Millisecond) // prompt processing
		// role-only chunk first: must not count as first token
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n")
		fl.Flush()
		for i := 0; i < 3; i++ {
			io.WriteString(w, ": ping\n\n")
			io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"r\"}}]}\n\n")
			fl.Flush()
			time.Sleep(30 * time.Millisecond)
		}
		// chunk with 2 tokens (logprobs content len 2)
		io.WriteString(w, `data: {"choices":[{"delta":{"content":"ab"},"logprobs":{"content":[{"token":"a","logprob":-0.1,"top_logprobs":[{"token":"a","logprob":-0.1}]},{"token":"b","logprob":-0.2,"top_logprobs":[]}]}}]}`+"\r\n\r\n")
		fl.Flush()
		time.Sleep(40 * time.Millisecond)
		io.WriteString(w, `data: {"choices":[{"delta":{"content":"c"},"finish_reason":"stop"}]}`+"\n\n")
		io.WriteString(w, `data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":6,"completion_tokens_details":{"reasoning_tokens":3}}}`+"\n\n")
		io.WriteString(w, "data: [DONE]\n\n")
	}})
	res, err := mkAd(t, "generic", f.URL, "m").Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}, Logprobs: true})
	if err != nil {
		t.Fatal(err)
	}
	near := func(name string, got, want time.Duration) {
		if d := got - want; d < -tol || d > tol {
			t.Errorf("%s = %v want %v +-%v", name, got, want, tol)
		}
	}
	// TTFT recorded at first reasoning token (documented choice) ~ 80ms (role-only chunk ignored).
	near("TTFT", res.TFirst.Sub(res.T0), 80*time.Millisecond)
	near("TLast-TFirst", res.TLast.Sub(res.TFirst), 3*30*time.Millisecond+40*time.Millisecond)
	if len(res.Chunks) != 5 {
		t.Fatalf("chunks=%d", len(res.Chunks))
	}
	tok := 0
	for _, c := range res.Chunks {
		tok += c.Tokens
	}
	if tok != 6 || res.Chunks[3].Tokens != 2 {
		t.Fatalf("chunk tokens %d %+v", tok, res.Chunks)
	}
	near("gap", res.Chunks[1].At.Sub(res.Chunks[0].At), 30*time.Millisecond)
	if res.Text != "abc" || res.FinishReason != "stop" {
		t.Fatalf("text=%q fr=%q", res.Text, res.FinishReason)
	}
	if res.PromptTokens != 9 || res.CompletionTokens != 6 || res.ReasoningTokens != 3 {
		t.Fatalf("usage %+v", res)
	}
	if len(res.Logprobs) != 2 || res.Logprobs[0].Token != "a" || len(res.Logprobs[0].Top) != 1 {
		t.Fatalf("logprobs %+v", res.Logprobs)
	}
}

func TestOAIReasoningTokensFromChunksWhenNoUsageDetail(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{"/v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"t\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"reasoning\":\"u\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n")
	}})
	res, err := mkAd(t, "generic", f.URL, "m").Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}})
	if err != nil || res.ReasoningTokens != 2 || res.Text != "x" {
		t.Fatalf("%+v %v", res, err)
	}
}

func TestCompletionLogprobsShape(t *testing.T) {
	tops := parseLogprobs(json.RawMessage(`{"tokens":["a","b"],"token_logprobs":[-0.5,null],"top_logprobs":[{"a":-0.5,"c":-1},null]}`))
	if len(tops) != 2 || tops[0].Logprob != -0.5 || tops[0].Top[0].T != "a" || tops[0].Top[1].T != "c" {
		t.Fatalf("%+v", tops)
	}
}

// ---------- generic + detection ----------

func TestGenericDetect(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{"/v1/models": fx(t, "vllm/models.json", "application/json")})
	g := mkAd(t, "generic", f.URL, "")
	if s, err := g.Detect(context.Background()); err != nil || s != 10 {
		t.Fatalf("s=%d err=%v", s, err)
	}
	f2 := fake(t, nil)
	if s, _ := mkAd(t, "generic", f2.URL, "").Detect(context.Background()); s != 0 {
		t.Fatal("404 should score 0")
	}
}

// A zero sampling value is "unset", not a request for nucleus 0. TGI answers 400 for top_p <= 0, so
// every serialisation path must omit it (the final body is sanitised after profile knobs and Extra).
func TestSamplingNeverSerialisesZero(t *testing.T) {
	routes := map[string]http.HandlerFunc{
		"/v1/chat/completions": fx(t, "llamacpp/chat_stream.sse", "text/event-stream"),
		"/v1/completions":      fx(t, "llamacpp/chat_stream.sse", "text/event-stream"),
	}
	msgs := []Message{{Role: "user", Content: "hi"}}
	cases := []struct {
		name string
		req  GenRequest
	}{
		{"zero", GenRequest{Messages: msgs, MaxTokens: 1}},
		{"negative", GenRequest{Messages: msgs, MaxTokens: 1, TopP: -1, TopK: -2}},
		{"extra zero", GenRequest{Messages: msgs, MaxTokens: 1, Extra: map[string]any{"top_p": 0, "top_k": 0}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := fake(t, routes)
			a := mkAd(t, "generic", f.URL, "m")
			if _, err := a.Complete(context.Background(), tc.req); err != nil {
				t.Fatal(err)
			}
			b := f.last("/v1/chat/completions")
			if _, ok := b["top_p"]; ok {
				t.Fatalf("body carried top_p: %v", b["top_p"])
			}
			if _, ok := b["top_k"]; ok {
				t.Fatalf("body carried top_k: %v", b["top_k"])
			}
		})
	}
	t.Run("positive survives", func(t *testing.T) {
		f := fake(t, routes)
		a := mkAd(t, "generic", f.URL, "m")
		if _, err := a.Complete(context.Background(), GenRequest{Messages: msgs, MaxTokens: 1, TopP: 0.9, TopK: 40}); err != nil {
			t.Fatal(err)
		}
		b := f.last("/v1/chat/completions")
		if b["top_p"] != 0.9 || b["top_k"] != float64(40) {
			t.Fatalf("positive sampling fields were lost: %v", b)
		}
	})
}

func TestOllamaSamplingNeverSerialisesZero(t *testing.T) {
	_, body := buildOllamaBody("m", GenRequest{
		Messages: []Message{{Role: "user", Content: "hi"}}, MaxTokens: 1, TopP: 0, TopK: 0,
		Extra: map[string]any{"top_p": 0, "top_k": 0},
	}, false)
	opts, _ := body["options"].(map[string]any)
	for _, m := range []map[string]any{opts, body} {
		if _, ok := m["top_p"]; ok {
			t.Fatalf("ollama body carried top_p: %v", m)
		}
		if _, ok := m["top_k"]; ok {
			t.Fatalf("ollama body carried top_k: %v", m)
		}
	}
}

func TestDetectBest(t *testing.T) {
	cases := []struct {
		name   string
		routes map[string]http.HandlerFunc
		want   string
	}{
		{"llama.cpp beats generic", llamaRoutes(t), "llama.cpp"},
		{"ollama", ollamaRoutes(t), "ollama"},
		{"vllm", vllmRoutes(t), "vllm"},
		{"lmstudio", map[string]http.HandlerFunc{"/api/v0/models": fx(t, "lmstudio/models.json", "application/json"), "/v1/models": fx(t, "vllm/models.json", "application/json")}, "lmstudio"},
		{"sglang", map[string]http.HandlerFunc{"/get_server_info": fx(t, "sglang/server_info.json", "application/json"), "/version": fx(t, "vllm/version.json", "application/json"), "/v1/models": fx(t, "sglang/models.json", "application/json")}, "sglang"},
		{"koboldcpp", map[string]http.HandlerFunc{"/api/extra/version": fx(t, "koboldcpp/version.json", "application/json")}, "koboldcpp"},
		{"tabbyapi", map[string]http.HandlerFunc{"/v1/model": fx(t, "tabbyapi/model.json", "application/json")}, "tabbyapi"},
		{"generic only", map[string]http.HandlerFunc{"/v1/models": fx(t, "sglang/models.json", "application/json")}, "generic"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			f := fake(t, c.routes)
			a, scores := DetectBest(context.Background(), f.URL, nil)
			if a == nil || a.Name() != c.want {
				t.Fatalf("got %v scores=%v want %s", a, scores, c.want)
			}
			if len(scores) != len(Names()) {
				t.Fatalf("scores %v", scores)
			}
		})
	}
	t.Run("nothing", func(t *testing.T) {
		a, _ := DetectBest(context.Background(), fake(t, nil).URL, nil)
		if a != nil {
			t.Fatal("expected nil")
		}
	})
	t.Run("slow adapter times out", func(t *testing.T) {
		f := fake(t, map[string]http.HandlerFunc{"/props": func(w http.ResponseWriter, r *http.Request) { time.Sleep(3 * time.Second) },
			"/v1/models": fx(t, "sglang/models.json", "application/json")})
		start := time.Now()
		a, _ := DetectBest(context.Background(), f.URL, nil)
		if time.Since(start) > 2800*time.Millisecond || a.Name() != "generic" {
			t.Fatalf("took %v, adapter %v", time.Since(start), a)
		}
	})
}

// ---------- llama.cpp ----------

func TestLlamaProbe(t *testing.T) {
	f := fake(t, llamaRoutes(t))
	a := mkAd(t, "llama.cpp", f.URL, "")
	ei, mi, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ei.Name != "llama.cpp" || ei.Version != "b4567" || ei.Commit != "1a2b3c4d" || ei.NCtx != 8192 || ei.Slots != 4 {
		t.Fatalf("%+v", ei)
	}
	if mi.Evidence.FileName != "Qwen3-8B-Q4_K_M.gguf" || len(mi.Evidence.ServedIDs) != 1 {
		t.Fatalf("%+v", mi)
	}
	if p, ok := a.(LocalModelPathProvider); !ok {
		t.Fatal("llama.cpp adapter does not expose a local model path")
	} else if got := p.LocalModelPath(); got != "/home/someuser/models/Qwen3-8B-Q4_K_M.gguf" {
		t.Fatalf("local model path = %q", got)
	}
	if a.Capabilities().MaxSlots != 4 || !a.Capabilities().CachePromptToggle {
		t.Fatal("caps")
	}
	n, ok, err := a.Tokenize(context.Background(), "Hello, world!")
	if err != nil || !ok || n != 4 {
		t.Fatalf("tokenize %d %v %v", n, ok, err)
	}
}

func TestLlamaVariants(t *testing.T) {
	probe := func(props string) (engineInfo, modelInfo) {
		f := fake(t, map[string]http.HandlerFunc{"/props": func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, props) }})
		ei, mi, err := mkAd(t, "llama.cpp", f.URL, "").Probe(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		return ei, mi
	}
	for in, want := range map[string]string{"b1-abc1234": "llama.cpp", "ik_llama b3-abcdef1": "ik_llama.cpp", "llamafile 0.9": "llamafile"} {
		if ei, _ := probe(`{"build_info":"` + in + `"}`); ei.Name != want {
			t.Errorf("%q -> %q", in, ei.Name)
		}
	}
	ei, _ := probe(`{"build_info":"version: 4567 (1a2b3c4) built with cuda 12"}`)
	if ei.Version != "4567" || ei.Commit != "1a2b3c4" || ei.Backend != "cuda" {
		t.Fatalf("%q %q %q", ei.Version, ei.Commit, ei.Backend)
	}
}

func TestLlamaCompleteTimingsAndParams(t *testing.T) {
	f := fake(t, llamaRoutes(t))
	a := mkAd(t, "llama.cpp", f.URL, "")
	res, err := a.Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "hi"}}, MaxTokens: 8, NoCache: true, IgnoreEOS: true, Logprobs: true, TopLogprobs: 3})
	if err != nil {
		t.Fatal(err)
	}
	b := f.last("/v1/chat/completions")
	if b["cache_prompt"] != false || b["ignore_eos"] != true || b["n_probs"] != float64(3) {
		t.Fatalf("body %v", b)
	}
	if res.Text != "Hello world" || res.PromptTokens != 12 || res.CompletionTokens != 2 {
		t.Fatalf("%+v", res)
	}
	n := res.Native
	if n == nil || n.PPTokPerSec != 200 || n.TGTokPerSec != 100 || n.PromptTokens != 12 || n.GenTokens != 2 || n.GenMs != 20 {
		t.Fatalf("native %+v", n)
	}
	// without NoCache the key must be absent
	_, _ = a.Complete(context.Background(), GenRequest{Raw: true, Prompt: "p"})
	if _, ok := f.last("/v1/completions")["cache_prompt"]; ok {
		t.Fatal("cache_prompt should be absent")
	}
	nt := parseLlamaTimings(fixture(t, "llamacpp/completion_native.json")[0:0])
	if nt != nil {
		t.Fatal("empty input")
	}
	var obj map[string]json.RawMessage
	_ = json.Unmarshal(fixture(t, "llamacpp/completion_native.json"), &obj)
	if nt := parseLlamaTimings(obj["timings"]); nt == nil || nt.PPTokPerSec != 200 || nt.GenTokens != 10 {
		t.Fatalf("native-style %+v", nt)
	}
}

// ---------- ollama ----------

func TestOllamaProbe(t *testing.T) {
	f := fake(t, ollamaRoutes(t))
	a := &ollama{base: newBase(f.URL, "", nil)}
	ei, mi, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ei.Version != "0.12.11" || len(ei.WrapperChain) != 2 || ei.WrapperChain[0].Name != "ollama" || ei.WrapperChain[1].Name != "llama.cpp" {
		t.Fatalf("%+v", ei)
	}
	if ei.NCtx != 4096 {
		t.Fatalf("nctx %d", ei.NCtx)
	}
	e := mi.Evidence
	if !strings.HasPrefix(e.OllamaDigest, "500a1f") || e.GGUF == nil || e.GGUF.Architecture != "qwen3" || e.GGUF.ContextLength != 40960 || e.GGUF.FileType != "Q4_K_M" {
		t.Fatalf("%+v %+v", e, e.GGUF)
	}
	if e.Raw["family"] != "qwen3" || e.Raw["parameter_size"] != "8.2B" || e.Raw["size_vram"] != 6.5e9 {
		t.Fatalf("raw %v", e.Raw)
	}
	if !a.Capabilities().Logprobs {
		t.Fatal("0.12.11 should have logprobs")
	}
}

func TestOllamaModelFileAndSize(t *testing.T) {
	blob := filepath.Join(t.TempDir(), "sha256-"+strings.Repeat("0", 64))
	show := func(extra string) http.HandlerFunc {
		return func(w http.ResponseWriter, _ *http.Request) {
			io.WriteString(w, `{"modelfile":`+strconv.Quote("# FROM qwen3:8b\n\nFROM "+blob+"\nFROM /x/projector\nTEMPLATE x")+`,"details":{"format":"gguf"}`+extra+`}`)
		}
	}
	for _, c := range []struct {
		name, extra string
		want        int64
	}{
		{"weights only", `,"model_info":{"general.architecture":"qwen3"}`, 5225388164},
		{"total includes a projector", `,"projector_info":{"general.architecture":"clip"}`, 0},
		{"total includes an engram table", `,"model_info":{"general.architecture":"q","q.ple.ngram_size":3}`, 0},
	} {
		routes := ollamaRoutes(t)
		routes["/api/show"] = show(c.extra)
		a := &ollama{base: newBase(fake(t, routes).URL, "qwen3:8b", nil)}
		_, mi, err := a.Probe(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		if got := a.ReportedModelBytes(); got != c.want {
			t.Errorf("%s: %d bytes, want %d", c.name, got, c.want)
		}
		if a.LocalModelPath() != blob {
			t.Errorf("%s: path %q", c.name, a.LocalModelPath())
		}
		if b, _ := json.Marshal(mi); strings.Contains(string(b), blob) || mi.Evidence.Size != nil {
			t.Errorf("%s: Probe recorded the path or a size: %s", c.name, b)
		}
	}
	if got := ollamaModelPath("FROM qwen3:8b\nFROM /a/b"); got != "" {
		t.Errorf("a model name was taken for a path: %q", got)
	}
}

func TestOllamaCompleteNativeStream(t *testing.T) {
	f := fake(t, ollamaRoutes(t))
	a := &ollama{base: newBase(f.URL, "qwen3:8b", nil)}
	seed := 3
	res, err := a.Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "hi"}}, MaxTokens: 16, Temperature: 0, TopK: 1, Seed: &seed, DisableThinking: true,
		Extra: map[string]any{"num_ctx": 4096}})
	if err != nil {
		t.Fatal(err)
	}
	b := f.last("/api/chat")
	opts := b["options"].(map[string]any)
	if b["think"] != false || opts["num_predict"] != float64(16) || opts["top_k"] != float64(1) || opts["seed"] != float64(3) || opts["num_ctx"] != float64(4096) {
		t.Fatalf("body %v", b)
	}
	if res.Text != "Hello there" || res.ReasoningTokens != 1 || res.PromptTokens != 20 || res.CompletionTokens != 3 || res.FinishReason != "stop" {
		t.Fatalf("%+v", res)
	}
	n := res.Native
	if n == nil || n.PromptMs != 200 || n.GenMs != 30 || n.PPTokPerSec != 100 || n.TGTokPerSec != 100 {
		t.Fatalf("native %+v", n)
	}
	if len(res.Chunks) != 3 {
		t.Fatalf("chunks %d", len(res.Chunks))
	}
	// raw prompt goes to /api/generate with raw:true; think absent without DisableThinking
	if _, err := a.Complete(context.Background(), GenRequest{Raw: true, Prompt: "p"}); err != nil {
		t.Fatal(err)
	}
	g := f.last("/api/generate")
	if g["raw"] != true || g["prompt"] != "p" {
		t.Fatalf("%v", g)
	}
	if _, ok := g["think"]; ok {
		t.Fatal("think must be absent")
	}
}

func TestOllamaLogprobsVersion(t *testing.T) {
	for v, want := range map[string]bool{"0.12.11": true, "0.12.10": false, "0.13.0": true, "0.5.1": false, "1.0.0": true, "bad": false, "0.12.11-rc1": true} {
		if ollamaHasLogprobs(v) != want {
			t.Errorf("%s", v)
		}
	}
}

func TestOllamaDetectNotConfusedWithoutTags(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{"/api/version": fx(t, "ollama/version.json", "application/json")})
	s, _ := (&ollama{base: newBase(f.URL, "", nil)}).Detect(context.Background())
	if s != 70 {
		t.Fatal(s)
	}
}

// ---------- vLLM ----------

func TestVLLMProbeAndTokenize(t *testing.T) {
	f := fake(t, vllmRoutes(t))
	a := &vllm{base: newBase(f.URL, "", nil)}
	ei, mi, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ei.Version != "0.11.0" || ei.NCtx != 32768 || mi.Evidence.HFRepo != "Qwen/Qwen3-8B" {
		t.Fatalf("%+v %+v", ei, mi)
	}
	if got := a.LocalModelPath(); got != "" {
		t.Fatalf("HF root must not be exposed as a local path: %q", got)
	}
	if cc, _ := mi.Evidence.Raw["cache_config"].(map[string]string); cc["block_size"] != "16" {
		t.Fatalf("raw %v", mi.Evidence.Raw)
	}
	a.modelRoot = "/models/qwen3-8b"
	if got := a.LocalModelPath(); got != "/models/qwen3-8b" {
		t.Fatalf("local root = %q", got)
	}
	n, ok, err := a.Tokenize(context.Background(), "x")
	if err != nil || !ok || n != 4 {
		t.Fatal(n, ok, err)
	}
	if !a.Capabilities().PromptLogprobs {
		t.Fatal("caps")
	}
	if looksLikeHFRepo("/models/qwen") || looksLikeHFRepo("C:\\m\\q") || !looksLikeHFRepo("a/b") {
		t.Fatal("hf repo heuristic")
	}
}

func TestVLLMSlotsFromConfigMetric(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{
		"/version":   fx(t, "vllm/version.json", "application/json"),
		"/v1/models": fx(t, "vllm/models.json", "application/json"),
		"/metrics": func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, "vllm:config_info{max_num_seqs=\"8\"} 1\n")
		},
	})
	a := mkAd(t, "vllm", f.URL, "")
	ei, _, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ei.Slots != 8 || a.Capabilities().MaxSlots != 8 {
		t.Fatalf("slots = %d caps = %d", ei.Slots, a.Capabilities().MaxSlots)
	}
}

func TestOllamaSlotsFromParameters(t *testing.T) {
	if got := ollamaSlots("num_ctx 4096\nnum_parallel 3\n", nil); got != 3 {
		t.Fatalf("parameters slots = %d", got)
	}
	if got := ollamaSlots("", map[string]any{"num_parallel": float64(5)}); got != 5 {
		t.Fatalf("model_info slots = %d", got)
	}
}

func TestGenericProbeReadsEngineSlotLimit(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{
		"/v1/models": fx(t, "sglang/models.json", "application/json"),
		"/info": func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, `{"max_concurrent_requests":6,"max_total_tokens":8192}`)
		},
	})
	a := mkAd(t, "generic", f.URL, "")
	ei, _, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ei.Slots != 6 {
		t.Fatalf("generic slots = %d", ei.Slots)
	}
}

func TestVLLMPromptLogprobsAndParams(t *testing.T) {
	f := fake(t, vllmRoutes(t))
	a := &vllm{base: newBase(f.URL, "Qwen/Qwen3-8B", nil)}
	res, err := a.Complete(context.Background(), GenRequest{Raw: true, Prompt: "The cat", MaxTokens: 2, IgnoreEOS: true, MinTokens: 2, PromptLogprobs: 1, Logprobs: true, TopLogprobs: 2})
	if err != nil {
		t.Fatal(err)
	}
	b := f.last("/v1/completions")
	if b["ignore_eos"] != true || b["min_tokens"] != float64(2) || b["prompt_logprobs"] != float64(1) || b["logprobs"] != float64(2) {
		t.Fatalf("%v", b)
	}
	pl := res.PromptLogprobs
	if len(pl) != 3 {
		t.Fatalf("prompt logprobs %+v", pl)
	}
	if pl[0].Token != "" || pl[1].Token != "The" || pl[1].Logprob != -2.0 {
		t.Fatalf("%+v", pl[:2])
	}
	// k=1, two entries: the actual token is the one with higher rank (dog), not the top-1 (cat).
	if pl[2].Token != " dog" || pl[2].Logprob != -3.2 || len(pl[2].Top) != 2 || pl[2].Top[0].T != " cat" {
		t.Fatalf("%+v", pl[2])
	}
	if len(res.Logprobs) != 2 || res.Logprobs[0].Top[0].T != " a" || res.CompletionTokens != 2 || res.FinishReason != "length" {
		t.Fatalf("%+v", res)
	}
	if len(res.Chunks) != 2 {
		t.Fatal("chunks")
	}
}

func TestParseProm(t *testing.T) {
	pm := ParseProm(strings.NewReader(string(fixture(t, "vllm/metrics.txt"))))
	if pm.Values["vllm:prompt_tokens_total"] != 1234 || pm.Labels["vllm:cache_config_info"]["num_gpu_blocks"] != "12000" {
		t.Fatalf("%+v", pm)
	}
}

// ---------- thinking disable per engine ----------

func TestThinkingDisableParams(t *testing.T) {
	req := GenRequest{Messages: []Message{{Role: "user", Content: "hi"}}, DisableThinking: true, MaxTokens: 1}
	for name, mk := range map[string]func(u string) Adapter{
		"vllm":    func(u string) Adapter { return &vllm{base: newBase(u, "m", nil)} },
		"sglang":  func(u string) Adapter { return mkAd(t, "sglang", u, "m") },
		"llama":   func(u string) Adapter { return mkAd(t, "llama.cpp", u, "m") },
		"generic": func(u string) Adapter { return mkAd(t, "generic", u, "m") },
	} {
		t.Run(name, func(t *testing.T) {
			f := fake(t, map[string]http.HandlerFunc{"/v1/chat/completions": fx(t, "vllm/completions_stream.sse", "text/event-stream")})
			if _, err := mk(f.URL).Complete(context.Background(), req); err != nil {
				t.Fatal(err)
			}
			kw, _ := f.last("/v1/chat/completions")["chat_template_kwargs"].(map[string]any)
			if kw["enable_thinking"] != false {
				t.Fatalf("%v", f.last("/v1/chat/completions"))
			}
		})
	}
}

// ---------- LM Studio ----------

func TestLMStudio(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{
		"/api/v0/models":           fx(t, "lmstudio/models.json", "application/json"),
		"/api/v0/chat/completions": fx(t, "lmstudio/chat_stream.sse", "text/event-stream"),
	})
	a := mkAd(t, "lmstudio", f.URL, "")
	ei, mi, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(ei.WrapperChain) != 2 || ei.WrapperChain[1].Name != "llama.cpp-win-x86_64-nvidia-cuda12-avx2" || ei.WrapperChain[1].Version != "1.50.2" || ei.Backend != "cuda" {
		t.Fatalf("%+v", ei)
	}
	if mi.Evidence.LMStudioQuant != "Q4_K_M" || ei.NCtx != 4096 || mi.Evidence.ServedIDs[0] != "qwen3-8b" {
		t.Fatalf("%+v %+v", ei, mi)
	}
	res, err := a.Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}})
	if err != nil {
		t.Fatal(err)
	}
	n := res.Native
	if n == nil || n.TGTokPerSec != 50 || n.PromptTokens != 10 || n.PPTokPerSec != 20 || n.GenTokens != 2 {
		t.Fatalf("%+v", n)
	}
}

// ---------- SGLang / KoboldCpp / TabbyAPI ----------

func TestSGLangProbe(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{
		"/get_server_info": fx(t, "sglang/server_info.json", "application/json"),
		"/get_model_info":  fx(t, "sglang/model_info.json", "application/json"),
		"/v1/models":       fx(t, "sglang/models.json", "application/json"),
	})
	a := mkAd(t, "sglang", f.URL, "")
	ei, mi, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ei.Version != "0.4.9" || ei.NCtx != 32768 || ei.Slots != 128 || mi.Evidence.HFRepo != "Qwen/Qwen3-8B" || a.Capabilities().MaxSlots != 128 {
		t.Fatalf("%+v %+v", ei, mi)
	}
	if p, ok := a.(LocalModelPathProvider); !ok {
		t.Fatal("sglang adapter does not expose a local model path")
	} else if p.LocalModelPath() != "" {
		t.Fatalf("HF repo must not be exposed as a local path: %q", p.LocalModelPath())
	}
}

// A local SGLang --model-path must survive as the local path hint while the
// run document still gets only the basename.
func TestSGLangLocalModelPath(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{
		"/get_server_info": func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, `{"version":"0.4.9"}`) },
		"/get_model_info": func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, `{"model_path":"/srv/models/qwen3-8b"}`)
		},
		"/v1/models": func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, `{"data":[{"id":"qwen3-8b"}]}`) },
	})
	a := mkAd(t, "sglang", f.URL, "")
	_, mi, err := a.Probe(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if p, ok := a.(LocalModelPathProvider); !ok {
		t.Fatal("sglang adapter does not expose a local model path")
	} else if p.LocalModelPath() != "/srv/models/qwen3-8b" {
		t.Fatalf("local model path = %q", p.LocalModelPath())
	}
	if mi.Evidence.FileName != "qwen3-8b" {
		t.Fatalf("evidence file name = %q", mi.Evidence.FileName)
	}
}

func TestKoboldCpp(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{
		"/api/extra/version":                fx(t, "koboldcpp/version.json", "application/json"),
		"/api/v1/model":                     fx(t, "koboldcpp/model.json", "application/json"),
		"/api/v1/config/max_context_length": fx(t, "koboldcpp/ctx.json", "application/json"),
		"/api/extra/tokencount":             fx(t, "koboldcpp/tokencount.json", "application/json"),
		"/api/extra/perf":                   fx(t, "koboldcpp/perf.json", "application/json"),
		"/v1/models":                        fx(t, "sglang/models.json", "application/json"),
		"/v1/chat/completions":              fx(t, "llamacpp/chat_stream.sse", "text/event-stream"),
	})
	a := mkAd(t, "koboldcpp", f.URL, "")
	ei, mi, err := a.Probe(context.Background())
	if err != nil || ei.Version != "1.80.3" || ei.NCtx != 8192 || mi.Evidence.FileName != "Qwen3-8B-Q4_K_M" {
		t.Fatalf("%+v %+v %v", ei, mi, err)
	}
	if n, ok, err := a.Tokenize(context.Background(), "x"); n != 4 || !ok || err != nil {
		t.Fatal(n, ok, err)
	}
	res, err := a.Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}})
	if err != nil {
		t.Fatal(err)
	}
	// perf token count (10) != usage completion tokens (2): not attributed to this request
	if res.Native != nil {
		t.Fatalf("native should be rejected: %+v", res.Native)
	}
}

func TestTabbyAPI(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{
		"/v1/model":            fx(t, "tabbyapi/model.json", "application/json"),
		"/v1/token/encode":     fx(t, "tabbyapi/encode.json", "application/json"),
		"/v1/chat/completions": fx(t, "vllm/completions_stream.sse", "text/event-stream"),
	})
	a := mkAd(t, "tabbyapi", f.URL, "")
	ei, mi, err := a.Probe(context.Background())
	if err != nil || ei.NCtx != 16384 || ei.Slots != 8 || mi.Evidence.ServedIDs[0] != "Qwen3-8B-exl3" {
		t.Fatalf("%+v %+v %v", ei, mi, err)
	}
	if n, ok, _ := a.Tokenize(context.Background(), "x"); n != 4 || !ok {
		t.Fatal(n)
	}
	if _, err := a.Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}, IgnoreEOS: true}); err != nil {
		t.Fatal(err)
	}
	if f.last("/v1/chat/completions")["ban_eos_token"] != true {
		t.Fatal("ban_eos_token")
	}
}

func TestRegistry(t *testing.T) {
	want := []string{"basalt", "generic", "koboldcpp", "llama.cpp", "llamacpp-prism", "lmstudio", "loominfer", "merlin", "mlx-lm", "ninfer", "ollama", "polystrata", "pxa", "rustingstrata", "sglang", "strata", "tabbyapi", "tgi", "vllm"}
	got := Names()
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("%v", got)
	}
}

// TestStreamEndSignals checks which endings count as finished (GenResult.Finished) and which are truncated.
func TestStreamEndSignals(t *testing.T) {
	const chunk = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n"
	for _, tc := range []struct {
		name, body string
		want       bool
	}{
		{"cut after partial text", chunk, false},
		{"done marker only", chunk + "data: [DONE]\n\n", true},
		{"finish_reason in final chunk, no done", chunk + "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n", true},
		{"finish_reason then usage then done", chunk + "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"completion_tokens\":1}}\n\ndata: [DONE]\n\n", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := fake(t, map[string]http.HandlerFunc{"/v1/chat/completions": func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				io.WriteString(w, tc.body)
			}})
			res, err := mkAd(t, "generic", f.URL, "m").Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}})
			if err != nil {
				t.Fatal(err)
			}
			if res.Finished() != tc.want {
				t.Fatalf("Finished=%v want %v (%+v)", res.Finished(), tc.want, res)
			}
		})
	}
	t.Run("ollama cut", func(t *testing.T) {
		f := fake(t, map[string]http.HandlerFunc{"/api/chat": func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, `{"message":{"content":"a"},"done":false}`+"\n")
		}})
		a := &ollama{base: newBase(f.URL, "m", nil)}
		res, err := a.Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}})
		if err != nil || res.Finished() {
			t.Fatalf("res=%+v err=%v", res, err)
		}
	})
	t.Run("ollama done with empty reason", func(t *testing.T) {
		f := fake(t, map[string]http.HandlerFunc{"/api/chat": func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, `{"message":{"content":"a"},"done":false}`+"\n"+`{"message":{"content":""},"done":true}`+"\n")
		}})
		a := &ollama{base: newBase(f.URL, "m", nil)}
		res, err := a.Complete(context.Background(), GenRequest{Messages: []Message{{Role: "user", Content: "x"}}})
		if err != nil || !res.Finished() {
			t.Fatalf("res=%+v err=%v", res, err)
		}
	})
}

// Compare resolves a manifest entry to its catalog adapter without probing: a fork/wrapper without its
// own api profile inherits its core engine's adapter.
func TestForEngineResolvesCatalogAndCore(t *testing.T) {
	tests := []struct{ name, want string }{
		{"rustingstrata", "rustingstrata"},
		{"llama.cpp", "llama.cpp"},
		{"llamafile", "llama.cpp"},    // wrapper of llama.cpp, no api profile
		{"ik_llama.cpp", "llama.cpp"}, // fork of llama.cpp, no api profile
	}
	for _, tc := range tests {
		f, ok := ForEngine(tc.name)
		if !ok {
			t.Errorf("ForEngine(%q) not found", tc.name)
			continue
		}
		if a := f("http://127.0.0.1:1", "", nil); a.Name() != tc.want {
			t.Errorf("ForEngine(%q) = %q, want %q", tc.name, a.Name(), tc.want)
		}
	}
	if _, ok := ForEngine("no-such-engine"); ok {
		t.Error("ForEngine found an unregistered engine")
	}
	if _, ok := ForEngine(""); ok {
		t.Error("ForEngine(\"\") found an adapter")
	}
}

func TestLlamaCppThinkingDisableSendsReasoningEffort(t *testing.T) {
	f := fake(t, map[string]http.HandlerFunc{"/v1/chat/completions": fx(t, "vllm/completions_stream.sse", "text/event-stream")})
	req := GenRequest{Messages: []Message{{Role: "user", Content: "hi"}}, DisableThinking: true, ThinkingEffort: "none", MaxTokens: 1}
	if _, err := mkAd(t, "llama.cpp", f.URL, "m").Complete(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	kw, _ := f.last("/v1/chat/completions")["chat_template_kwargs"].(map[string]any)
	if kw["enable_thinking"] != false || kw["reasoning_effort"] != "none" {
		t.Fatalf("llama.cpp thinking kwargs = %v", kw)
	}
}
