package fakeengine

import (
	"io"
	"net/http"
)

// Client returns an HTTP client that calls the engine in memory. Without a socket the whole exchange can run in a
// testing/synctest bubble, where time is virtual: a slow or paused test machine cannot change a measured speed.
func (e *Engine) Client() *http.Client { return &http.Client{Transport: memory{e}} }

type memory struct{ h http.Handler }

func (m memory) RoundTrip(req *http.Request) (*http.Response, error) {
	pr, pw := io.Pipe()
	w := &pipeWriter{header: http.Header{}, body: pw, started: make(chan int, 1)}
	if req.Body == nil {
		req = req.Clone(req.Context())
		req.Body = http.NoBody
	}
	go func() {
		m.h.ServeHTTP(w, req)
		w.WriteHeader(http.StatusOK)
		pw.Close()
	}()
	select {
	case code := <-w.started:
		return &http.Response{StatusCode: code, Status: http.StatusText(code), Header: w.header, Body: pr, Request: req, Proto: "HTTP/1.1", ProtoMajor: 1, ProtoMinor: 1}, nil
	case <-req.Context().Done():
		pr.Close()
		return nil, req.Context().Err()
	}
}

type pipeWriter struct {
	header  http.Header
	body    *io.PipeWriter
	started chan int
	sent    bool
}

func (w *pipeWriter) Header() http.Header { return w.header }
func (w *pipeWriter) Flush()              {}
func (w *pipeWriter) WriteHeader(code int) {
	if !w.sent {
		w.sent = true
		w.started <- code
	}
}
func (w *pipeWriter) Write(b []byte) (int, error) {
	w.WriteHeader(http.StatusOK)
	return w.body.Write(b)
}
