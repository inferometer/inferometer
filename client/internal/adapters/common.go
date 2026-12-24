package adapters

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"path"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/schema"
)

const (
	probeTimeout   = 5 * time.Second
	detectTimeout  = 2 * time.Second
	tokenizeDur    = 60 * time.Second // a 256k-token prompt is over a megabyte of text
	maxCompleteDur = 30 * time.Minute // cap applied when the caller's ctx has no deadline
)

// Short aliases keep adapter files readable.
type (
	engineInfo  = schema.EngineInfo
	modelInfo   = schema.ModelInfo
	wrapperLink = schema.WrapperLink
)

// base holds what every engine adapter needs: URL, model id, HTTP client.
type base struct {
	url   string
	hc    *http.Client
	mu    sync.Mutex
	model string
}

func newBase(baseURL, model string, hc *http.Client) base {
	if hc == nil {
		hc = &http.Client{}
	}
	return base{url: strings.TrimRight(baseURL, "/"), model: model, hc: hc}
}

// HTTPError is returned for non-2xx responses.
type HTTPError struct {
	Method, URL string
	Status      int
	Body        string // truncated snippet
}

func (e *HTTPError) Error() string {
	// The path only: this text is stored in the run, and the host is the user's machine.
	p := e.URL
	if u, err := url.Parse(e.URL); err == nil && u.Host != "" {
		p = u.Path
	}
	return fmt.Sprintf("%s %s: HTTP %d: %s", e.Method, p, e.Status, e.Body)
}

func snippet(b []byte) string {
	s := strings.TrimSpace(string(b))
	if strings.HasPrefix(s, "<") { // a proxy's HTML error page, which often shows the visitor's IP address
		return "(HTML error page)"
	}
	if len(s) > 300 {
		s = s[:300] + "..."
	}
	return s
}

// sanitizeSampling removes sampling fields that a strict engine rejects when they are 0. TGI validates
// `top_p` and answers 400 for `top_p <= 0`; a zero value in GenRequest means "unset", not "nucleus 0".
// The body is the final request body (generic fields, profile knobs and Extra already merged), so this
// also stops an engine profile or a caller's Extra map from putting a 0 back in.
func sanitizeSampling(body map[string]any) {
	for _, k := range []string{"top_p", "top_k"} {
		if v, ok := body[k]; ok && !positiveNumber(v) {
			delete(body, k)
		}
	}
}

// positiveNumber reports whether v is a sampling value greater than zero. JSON-decoded values are
// float64; profile knobs and Extra can also carry ints or json.Number.
func positiveNumber(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case float64:
		return x > 0
	case float32:
		return x > 0
	case int:
		return x > 0
	case int32:
		return x > 0
	case int64:
		return x > 0
	case uint:
		return x > 0
	case uint32:
		return x > 0
	case uint64:
		return x > 0
	case json.Number:
		f, err := x.Float64()
		return err == nil && f > 0
	case string:
		f, err := strconv.ParseFloat(strings.TrimSpace(x), 64)
		return err == nil && f > 0
	default:
		return true // unknown shape: leave it to the engine rather than silently dropping a valid value
	}
}

func (b *base) do(ctx context.Context, method, p string, body any, out any, timeout time.Duration) error {
	if timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	var rd io.Reader
	if body != nil {
		bs, err := json.Marshal(body)
		if err != nil {
			return fmt.Errorf("marshal %s: %w", p, err)
		}
		rd = bytes.NewReader(bs)
	}
	req, err := http.NewRequestWithContext(ctx, method, b.url+p, rd)
	if err != nil {
		return fmt.Errorf("build request %s: %w", p, err)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := b.hc.Do(req)
	if err != nil {
		return fmt.Errorf("%s %s: %w", method, p, err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return fmt.Errorf("read %s: %w", p, err)
	}
	if resp.StatusCode/100 != 2 {
		return &HTTPError{Method: method, URL: b.url + p, Status: resp.StatusCode, Body: snippet(data)}
	}
	if out == nil {
		return nil
	}
	if err := json.Unmarshal(data, out); err != nil {
		return fmt.Errorf("decode %s: %w (body: %s)", p, err, snippet(data))
	}
	return nil
}

func (b *base) getJSON(ctx context.Context, p string, out any) error {
	return b.do(ctx, http.MethodGet, p, nil, out, probeTimeout)
}

func (b *base) postJSON(ctx context.Context, p string, body, out any) error {
	return b.do(ctx, http.MethodPost, p, body, out, probeTimeout)
}

type modelsList struct {
	Data []map[string]any `json:"data"`
}

// listModels reads GET /v1/models.
func (b *base) listModels(ctx context.Context) ([]map[string]any, error) {
	var ml modelsList
	if err := b.getJSON(ctx, "/v1/models", &ml); err != nil {
		return nil, err
	}
	return ml.Data, nil
}

// servedModel returns the configured model id, or the first /v1/models id (cached).
func (b *base) servedModel(ctx context.Context) string {
	b.mu.Lock()
	m := b.model
	b.mu.Unlock()
	if m != "" {
		return m
	}
	ms, err := b.listModels(ctx)
	if err != nil || len(ms) == 0 {
		return ""
	}
	id, _ := ms[0]["id"].(string)
	b.setModelIfEmpty(id)
	return id
}

func (b *base) setModelIfEmpty(id string) {
	b.mu.Lock()
	if b.model == "" {
		b.model = id
	}
	b.mu.Unlock()
}

func str(m map[string]any, k string) string {
	s, _ := m[k].(string)
	return s
}

func num(m map[string]any, k string) float64 {
	f, _ := m[k].(float64)
	return f
}

// baseName returns the last path element for both / and \ separators (never keep full paths).
func baseName(p string) string {
	p = strings.ReplaceAll(p, "\\", "/")
	return path.Base(p)
}

// DetectBest runs Detect on every registered adapter concurrently (2s each) and returns the
// highest-scoring adapter (ties broken by name) plus all scores. The adapter is nil if nothing scored > 0.
func DetectBest(ctx context.Context, baseURL string, hc *http.Client) (Adapter, map[string]int) {
	names := Names()
	scores := make(map[string]int, len(names))
	adapters := make(map[string]Adapter, len(names))
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, n := range names {
		f, _ := Get(n)
		a := f(baseURL, "", hc)
		adapters[n] = a
		wg.Add(1)
		go func(n string, a Adapter) {
			defer wg.Done()
			dctx, cancel := context.WithTimeout(ctx, detectTimeout)
			defer cancel()
			s, err := a.Detect(dctx)
			if err != nil || s < 0 {
				s = 0
			}
			mu.Lock()
			scores[n] = s
			mu.Unlock()
		}(n, a)
	}
	wg.Wait()
	best, bestScore := "", 0
	for _, n := range names { // sorted
		if scores[n] > bestScore {
			best, bestScore = n, scores[n]
		}
	}
	if best == "" {
		return nil, scores
	}
	return adapters[best], scores
}

func contains(ss []string, s string) bool {
	for _, x := range ss {
		if x == s {
			return true
		}
	}
	return false
}

// postTokenize is postJSON for a tokenize endpoint, whose input can be a very long prompt.
func (b *base) postTokenize(ctx context.Context, p string, body, out any) error {
	return b.do(ctx, http.MethodPost, p, body, out, tokenizeDur)
}
