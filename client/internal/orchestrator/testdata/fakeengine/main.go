// fakeengine is a stand-in inference server for tests: GET /health and /v1/models.
//
//	fakeengine --port N [--mode ok|oom|slow] [--pidfile F] [--ignore-term]
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

func main() {
	port := flag.Int("port", 0, "")
	mode := flag.String("mode", "ok", "")
	pidfile := flag.String("pidfile", "", "")
	ignoreTerm := flag.Bool("ignore-term", false, "")
	child := flag.Bool("child", false, "")
	_ = flag.String("model", "", "")
	ollama := flag.Bool("ollama", false, "emulate the Ollama blob/create/delete API")
	oplog := flag.String("oplog", "", "ollama mode: append one 'METHOD path' line per request to this file")
	createErr := flag.String("create-error", "", "ollama mode: /api/create streams this error")
	haveBlob := flag.Bool("have-blob", false, "ollama mode: every blob already exists")
	haveModel := flag.String("have-model", "", "ollama mode: this model name already exists")
	chatOnly := flag.Bool("chatonly", false, "emulate a llama.cpp-lookalike that only serves /v1/chat/completions (RustingStrata)")
	reqlog := flag.String("reqlog", "", "chatonly mode: append 'METHOD path body' lines to this file")
	_ = flag.Int("ctx", 0, "")
	// Launch flags the compare launcher may append; accepted and ignored so a fake engine does not fail on
	// an unknown flag (real engines accept them).
	_ = flag.String("cache-ram", "", "")
	_ = flag.Bool("jinja", false, "")
	_ = flag.Bool("flashattention", false, "")
	flag.Parse()
	if *child {
		time.Sleep(time.Hour)
		return
	}
	if *mode == "oom" {
		fmt.Fprintln(os.Stderr, "ggml_cuda_init: found 1 CUDA devices")
		fmt.Fprintln(os.Stderr, "CUDA error: out of memory")
		os.Exit(1)
	}
	if *ignoreTerm {
		signal.Ignore(syscall.SIGTERM)
	}
	if *pidfile != "" {
		c := exec.Command(os.Args[0], "--child")
		if err := c.Start(); err == nil {
			os.WriteFile(*pidfile, []byte(strconv.Itoa(c.Process.Pid)), 0o644)
		}
	}
	if *mode == "slow" {
		time.Sleep(time.Hour)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("ok")) })
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) { w.Write([]byte(`{"data":[{"id":"fake"}]}`)) })
	if *ollama {
		(&fakeOllama{oplog: *oplog, createErr: *createErr, haveBlob: *haveBlob, models: map[string]bool{}, blobs: map[string]bool{}}).register(mux, *haveModel)
	}
	var chat *fakeChat
	if *chatOnly {
		chat = &fakeChat{reqlog: *reqlog}
		chat.register(mux)
	}
	fmt.Println("listening")
	var handler http.Handler = mux
	if chat != nil {
		handler = chat.wrap(mux)
	}
	http.ListenAndServe(fmt.Sprintf("127.0.0.1:%d", *port), handler)
}

type fakeOllama struct {
	mu        sync.Mutex
	oplog     string
	createErr string
	haveBlob  bool
	models    map[string]bool
	blobs     map[string]bool
}

func (o *fakeOllama) log(r *http.Request) {
	if o.oplog == "" {
		return
	}
	f, err := os.OpenFile(o.oplog, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err == nil {
		fmt.Fprintf(f, "%s %s\n", r.Method, r.URL.Path)
		f.Close()
	}
}

func (o *fakeOllama) register(mux *http.ServeMux, haveModel string) {
	if haveModel != "" {
		o.models[haveModel+":latest"] = true
	}
	mux.HandleFunc("/debug/env", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]string{"OLLAMA_HOST": os.Getenv("OLLAMA_HOST"), "OLLAMA_MODELS": os.Getenv("OLLAMA_MODELS"),
			"OLLAMA_CONTEXT_LENGTH": os.Getenv("OLLAMA_CONTEXT_LENGTH")})
	})
	mux.HandleFunc("/api/version", func(w http.ResponseWriter, r *http.Request) { w.Write([]byte(`{"version":"0.40.19"}`)) })
	mux.HandleFunc("/api/tags", func(w http.ResponseWriter, r *http.Request) {
		o.mu.Lock()
		defer o.mu.Unlock()
		o.log(r)
		var ms []map[string]string
		for m := range o.models {
			ms = append(ms, map[string]string{"name": m, "model": m})
		}
		json.NewEncoder(w).Encode(map[string]any{"models": ms})
	})
	mux.HandleFunc("/api/blobs/", func(w http.ResponseWriter, r *http.Request) {
		o.mu.Lock()
		defer o.mu.Unlock()
		o.log(r)
		d := strings.TrimPrefix(r.URL.Path, "/api/blobs/")
		switch r.Method {
		case http.MethodHead:
			if o.haveBlob || o.blobs[d] {
				return
			}
			w.WriteHeader(http.StatusNotFound)
		case http.MethodPost:
			h := sha256.New()
			io.Copy(h, r.Body)
			if "sha256:"+hex.EncodeToString(h.Sum(nil)) != d {
				http.Error(w, `{"error":"digest mismatch"}`, http.StatusBadRequest)
				return
			}
			o.blobs[d] = true
			w.WriteHeader(http.StatusCreated)
		}
	})
	mux.HandleFunc("/api/create", func(w http.ResponseWriter, r *http.Request) {
		o.mu.Lock()
		defer o.mu.Unlock()
		o.log(r)
		var req struct {
			Model      string            `json:"model"`
			Files      map[string]string `json:"files"`
			Parameters map[string]any    `json:"parameters"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		fmt.Fprintln(w, `{"status":"parsing GGUF"}`)
		if o.createErr != "" {
			json.NewEncoder(w).Encode(map[string]string{"error": o.createErr})
			return
		}
		for _, d := range req.Files {
			if !o.haveBlob && !o.blobs[d] {
				json.NewEncoder(w).Encode(map[string]string{"error": "blob not found"})
				return
			}
		}
		o.models[req.Model+":latest"] = true
		fmt.Fprintf(w, "{\"status\":\"success\"}\n")
	})
	mux.HandleFunc("/api/delete", func(w http.ResponseWriter, r *http.Request) {
		o.mu.Lock()
		defer o.mu.Unlock()
		o.log(r)
		var req struct{ Model string }
		json.NewDecoder(r.Body).Decode(&req)
		delete(o.models, req.Model+":latest")
	})
}

// fakeChat emulates a RustingStrata-like server: it mimics llama.cpp's /props (so naive detection says
// llama.cpp), serves only /v1/chat/completions, and records every request so a test can prove which
// routes the benchmark used.
type fakeChat struct {
	reqlog string
}

func (f *fakeChat) wrap(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body []byte
		if r.Body != nil {
			body, _ = io.ReadAll(r.Body)
			r.Body = io.NopCloser(bytes.NewReader(body))
		}
		if f.reqlog != "" {
			line := r.Method + " " + r.URL.Path
			if len(body) > 0 {
				line += " " + string(bytes.ReplaceAll(body, []byte("\n"), []byte(" ")))
			}
			if fh, err := os.OpenFile(f.reqlog, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644); err == nil {
				fmt.Fprintln(fh, line)
				fh.Close()
			}
		}
		next.ServeHTTP(w, r)
	})
}

func (f *fakeChat) register(mux *http.ServeMux) {
	// A llama.cpp-shaped /props: enough for the llama.cpp adapter to score high and win detection.
	mux.HandleFunc("/props", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"default_generation_settings":{"n_ctx":8192,"n_parallel":4},`+
			`"total_slots":4,"build_info":"b1234-abcdef0","model_path":"/tmp/fake.gguf"}`)
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var b struct {
			Messages  []struct{ Content string } `json:"messages"`
			MaxTokens int                        `json:"max_tokens"`
		}
		json.NewDecoder(r.Body).Decode(&b)
		chars := 0
		for _, m := range b.Messages {
			chars += len(m.Content)
		}
		promptTokens := chars / 4
		if promptTokens < 1 {
			promptTokens = 1
		}
		n := b.MaxTokens
		if n < 1 {
			n = 1
		}
		const perToken = 5 * time.Millisecond
		w.Header().Set("Content-Type", "text/event-stream")
		fl, _ := w.(http.Flusher)
		io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`+"\n\n")
		if fl != nil {
			fl.Flush()
		}
		for i := 0; i < n; i++ {
			time.Sleep(perToken)
			io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]}`+"\n\n")
			if fl != nil {
				fl.Flush()
			}
		}
		genMs := float64(n) * perToken.Seconds() * 1000
		promptMs := 50.0
		fmt.Fprintf(w, `data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}],`+
			`"usage":{"prompt_tokens":%d,"completion_tokens":%d,"total_tokens":%d},`+
			`"timings":{"prompt_n":%d,"prompt_ms":%g,"prompt_per_second":%g,"predicted_n":%d,`+
			`"predicted_ms":%g,"predicted_per_second":%g,"cache_n":0}}`+"\n\n",
			promptTokens, n, promptTokens+n, promptTokens, promptMs, float64(promptTokens)/promptMs*1000,
			n, genMs, float64(n)/genMs*1000)
		io.WriteString(w, "data: [DONE]\n\n")
	})
}
