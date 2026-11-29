package orchestrator

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/manifest"
)

// This file implements the manifest's post-launch setup step (manifest.Setup). Only "ollama_import" exists: Ollama takes no
// model path on its command line, so after `ollama serve` is ready the GGUF is imported through its HTTP API
// (https://github.com/ollama/ollama/blob/main/docs/api.md: HEAD/POST /api/blobs/:digest, POST /api/create, DELETE /api/delete).

// OllamaModelPrefix starts every model name created by the import; the rest is the first 12 hex digits of the file's sha256.
const OllamaModelPrefix = "inferometer-"

// setupResult is what a setup step hands back to the session.
type setupResult struct {
	Model   string                          // served model id the benchmark must use
	Cleanup func(ctx context.Context) error // undoes what setup created (nil = nothing to undo)
}

// runSetup performs e.Setup against the running engine. Unknown kinds are an error (the session maps them to install_failed).
func (s *Session) runSetup(ctx context.Context, e *manifest.Engine, endpoint string) (*setupResult, error) {
	switch e.Setup.Kind {
	case manifest.SetupOllamaImport:
		return s.ollamaImport(ctx, endpoint)
	}
	return nil, fmt.Errorf("unsupported setup kind %q (this client does not know it; update inferometer)", e.Setup.Kind)
}

// progressLogger returns a callback that logs "<what>: N%" whenever the percentage advances by at least step.
func (s *Session) progressLogger(what string, step int64) func(done, total int64) {
	last := int64(-step)
	return func(done, total int64) {
		if total <= 0 {
			return
		}
		pct := done * 100 / total
		if pct >= last+step || (pct == 100 && last < 100) {
			last = pct
			s.logf("%s: %d%%", what, pct)
		}
	}
}

type countReader struct {
	r        io.Reader
	done     int64
	total    int64
	progress func(done, total int64)
}

func (c *countReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.done += int64(n)
	if n > 0 && c.progress != nil {
		c.progress(c.done, c.total)
	}
	return n, err
}

// hashFile streams path through sha256 (the model can be tens of GB; it is never held in memory).
func hashFile(ctx context.Context, path string, progress func(done, total int64)) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return "", 0, err
	}
	h := sha256.New()
	cr := &countReader{r: &ctxReader{ctx: ctx, r: f}, total: fi.Size(), progress: progress}
	if _, err := io.CopyBuffer(h, cr, make([]byte, 4<<20)); err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), fi.Size(), nil
}

type ctxReader struct {
	ctx context.Context
	r   io.Reader
}

func (c *ctxReader) Read(p []byte) (int, error) {
	if err := c.ctx.Err(); err != nil {
		return 0, err
	}
	return c.r.Read(p)
}

// ollamaModelName is the deterministic name a GGUF is served under.
func ollamaModelName(sha string) string { return OllamaModelPrefix + sha[:12] }

// ollamaImport hashes the model, uploads it unless the (private) server already has the blob, creates the model and returns
// its name. The model is only deleted afterwards when this call created it.
func (s *Session) ollamaImport(ctx context.Context, endpoint string) (*setupResult, error) {
	base := strings.TrimRight(endpoint, "/")
	hc := &http.Client{} // no overall timeout: uploads of tens of GB; every call is bound to ctx
	s.logf("ollama import: hashing model file")
	sha, size, err := hashFile(ctx, s.Model, s.progressLogger("ollama import: hashing", 10))
	if err != nil {
		return nil, fmt.Errorf("hash model file: %w", err)
	}
	name := ollamaModelName(sha)
	digest := "sha256:" + sha

	// Never delete a model we did not create: an existing one (left by an interrupted run) is reused as is.
	exists, err := ollamaHasModel(ctx, hc, base, name)
	if err != nil {
		return nil, err
	}
	if exists {
		s.logf("ollama import: model %s already in the private store; reusing it", name)
		return &setupResult{Model: name}, nil
	}

	blob, err := ollamaHasBlob(ctx, hc, base, digest)
	if err != nil {
		return nil, err
	}
	if blob {
		s.logf("ollama import: blob %s already present; skipping upload", sha[:12])
	} else {
		s.logf("ollama import: uploading %.1f GB to the engine's private store", float64(size)/(1<<30))
		if err := ollamaPushBlob(ctx, hc, base, digest, s.Model, size, s.progressLogger("ollama import: uploading", 5)); err != nil {
			return nil, err
		}
	}
	s.logf("ollama import: creating model %s", name)
	if err := ollamaCreate(ctx, hc, base, name, filepath.Base(s.Model), digest, s.Ctx, s.logf); err != nil {
		return nil, err
	}
	return &setupResult{Model: name, Cleanup: func(ctx context.Context) error { return ollamaDelete(ctx, hc, base, name) }}, nil
}

func ollamaErrText(resp *http.Response) string {
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
	var e struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(b, &e) == nil && e.Error != "" {
		return e.Error
	}
	return strings.TrimSpace(string(b))
}

func ollamaDo(ctx context.Context, hc *http.Client, method, url string, body io.Reader, length int64, js bool) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, url, body)
	if err != nil {
		return nil, err
	}
	if length > 0 {
		req.ContentLength = length
	}
	if js {
		req.Header.Set("Content-Type", "application/json")
	}
	return hc.Do(req)
}

func ollamaHasModel(ctx context.Context, hc *http.Client, base, name string) (bool, error) {
	resp, err := ollamaDo(ctx, hc, http.MethodGet, base+"/api/tags", nil, 0, false)
	if err != nil {
		return false, fmt.Errorf("GET /api/tags: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false, fmt.Errorf("GET /api/tags: %s: %s", resp.Status, ollamaErrText(resp))
	}
	var tags struct {
		Models []struct {
			Name  string `json:"name"`
			Model string `json:"model"`
		} `json:"models"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&tags); err != nil {
		return false, fmt.Errorf("GET /api/tags: decode: %w", err)
	}
	for _, m := range tags.Models {
		for _, n := range []string{m.Name, m.Model} {
			if n == name || n == name+":latest" {
				return true, nil
			}
		}
	}
	return false, nil
}

func ollamaHasBlob(ctx context.Context, hc *http.Client, base, digest string) (bool, error) {
	resp, err := ollamaDo(ctx, hc, http.MethodHead, base+"/api/blobs/"+digest, nil, 0, false)
	if err != nil {
		return false, fmt.Errorf("HEAD /api/blobs: %w", err)
	}
	resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusOK:
		return true, nil
	case http.StatusNotFound:
		return false, nil
	}
	return false, fmt.Errorf("HEAD /api/blobs/%s: unexpected %s", digest[:19], resp.Status)
}

func ollamaPushBlob(ctx context.Context, hc *http.Client, base, digest, path string, size int64, progress func(done, total int64)) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open model file: %w", err)
	}
	defer f.Close()
	body := &countReader{r: f, total: size, progress: progress}
	resp, err := ollamaDo(ctx, hc, http.MethodPost, base+"/api/blobs/"+digest, body, size, false)
	if err != nil {
		return fmt.Errorf("POST /api/blobs: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusCreated && resp.StatusCode != http.StatusOK {
		return fmt.Errorf("model upload rejected: %s: %s", resp.Status, ollamaErrText(resp))
	}
	return nil
}

// ollamaCreate creates name from one GGUF blob and waits for the streamed {"status":"success"}. A {"error": ...} line or a
// non-2xx answer is a failure carrying the server's text.
func ollamaCreate(ctx context.Context, hc *http.Client, base, name, file, digest string, numCtx int, logf func(string, ...any)) error {
	req := map[string]any{"model": name, "files": map[string]string{file: digest}, "stream": true}
	if numCtx > 0 {
		req["parameters"] = map[string]any{"num_ctx": numCtx}
	}
	b, _ := json.Marshal(req)
	resp, err := ollamaDo(ctx, hc, http.MethodPost, base+"/api/create", bytes.NewReader(b), 0, true)
	if err != nil {
		return fmt.Errorf("POST /api/create: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		return fmt.Errorf("model import rejected: %s: %s", resp.Status, ollamaErrText(resp))
	}
	sc := bufio.NewReaderSize(resp.Body, 64<<10)
	ok := false
	for {
		line, rerr := sc.ReadBytes('\n')
		if l := bytes.TrimSpace(line); len(l) > 0 {
			var ev struct {
				Status string `json:"status"`
				Error  string `json:"error"`
			}
			if json.Unmarshal(l, &ev) == nil {
				if ev.Error != "" {
					return fmt.Errorf("model import failed: %s", ev.Error)
				}
				if ev.Status != "" {
					logf("ollama import: %s", ev.Status)
				}
				if ev.Status == "success" {
					ok = true
				}
			}
		}
		if rerr != nil {
			if rerr != io.EOF {
				return fmt.Errorf("model import: reading create stream: %w", rerr)
			}
			break
		}
	}
	if !ok {
		return fmt.Errorf("model import ended without success")
	}
	return nil
}

func ollamaDelete(ctx context.Context, hc *http.Client, base, name string) error {
	b, _ := json.Marshal(map[string]string{"model": name})
	resp, err := ollamaDo(ctx, hc, http.MethodDelete, base+"/api/delete", bytes.NewReader(b), 0, true)
	if err != nil {
		return fmt.Errorf("DELETE /api/delete: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusNotFound {
		return nil
	}
	return fmt.Errorf("DELETE /api/delete: %s: %s", resp.Status, ollamaErrText(resp))
}

// cleanupTimeout bounds the model deletion after a run (it must work even when the run's ctx was cancelled).
const cleanupTimeout = 60 * time.Second
