package adapters

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// endlessEngine answers every request with one piece of a stream, over and over, until the client leaves.
func endlessEngine(t *testing.T, contentType, piece string) string {
	t.Helper()
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", contentType)
		for r.Context().Err() == nil {
			if _, err := io.WriteString(w, piece); err != nil {
				return
			}
		}
	}))
	t.Cleanup(s.Close)
	return s.URL
}

func complete(t *testing.T, engine, url string, max int) (GenResult, error) {
	t.Helper()
	f, ok := Get(engine)
	if !ok {
		t.Fatalf("no adapter %q", engine)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	res, err := f(url, "m", nil).Complete(ctx, GenRequest{Prompt: "x", Raw: true, MaxTokens: max})
	if errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("only the time limit stopped the reply: %v", err)
	}
	return res, err
}

func TestEndlessReplyIsStopped(t *testing.T) {
	for engine, u := range map[string]string{
		"generic": endlessEngine(t, "text/event-stream", `data: {"choices":[{"delta":{"content":"aaaa"}}]}`+"\n\n"),
		"ollama":  endlessEngine(t, "application/x-ndjson", `{"response":"aaaa"}`+"\n"),
	} {
		res, err := complete(t, engine, u, 16)
		if err == nil || !strings.Contains(err.Error(), "did not stop") || len(res.Chunks) > maxChunks(16)+1 {
			t.Errorf("%s: %d chunks, err %v", engine, len(res.Chunks), err)
		}
	}
}

func TestToolCallIndexIsLimited(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":20000000,"function":{"name":"x"}}]}}]}`+"\n\ndata: [DONE]\n\n")
	}))
	defer s.Close()
	res, err := complete(t, "generic", s.URL, 16)
	if err == nil || len(res.ToolCalls) != 0 {
		t.Errorf("%d tool calls, err %v", len(res.ToolCalls), err)
	}
}

func TestLimitStream(t *testing.T) {
	b, err := io.ReadAll(limitStream(strings.NewReader("0123456789"), 4))
	if err == nil || string(b) != "0123" {
		t.Errorf("read %q, err %v; want the first 4 bytes and an error", b, err)
	}
	if b, err = io.ReadAll(limitStream(strings.NewReader("0123"), 5)); err != nil || string(b) != "0123" {
		t.Errorf("read %q, err %v", b, err)
	}
	// One line without an end, as readSSE sees it.
	if err := readSSE(limitStream(strings.NewReader("data: "+strings.Repeat("a", 1<<20)), 1<<10), func(sseEvent) (bool, error) { return false, nil }); err == nil {
		t.Error("a line over the limit was accepted")
	}
}
