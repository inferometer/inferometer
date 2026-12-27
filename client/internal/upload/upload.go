// Package upload scrubs, previews and uploads a run document and its telemetry blob.
package upload

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/install"
	"github.com/inferometer/inferometer/schema"
)

// ErrDisabled is returned when no server is configured.
var ErrDisabled = errors.New("upload is disabled: no server URL configured")

// Result is what the server returned for a submission.
type Result struct {
	ID                 string `json:"id"`
	URL                string `json:"url"`
	ClaimToken         string `json:"claim_token"`
	TelemetryUploadURL string `json:"telemetry_upload_url"`
	TelemetryUploaded  bool   `json:"-"`
}

// APIError is a non-success response carrying the server's message.
type APIError struct {
	Status  int
	Message string
}

func (e *APIError) Error() string { return fmt.Sprintf("server returned %d: %s", e.Status, e.Message) }

// Client talks to the Inferometer API.
type Client struct {
	Server     string // base URL; empty disables uploads
	HTTP       *http.Client
	Scrub      ScrubOptions
	MaxRetries int                 // default 4
	Sleep      func(time.Duration) // default time.Sleep; tests override
	Backoff    func(attempt int) time.Duration
	// Challenge, when set and matching run.challenge.id, is bound into the signature.
	Challenge *Challenge
	// NoSign uploads without an identity signature (the server labels the run "unsigned").
	NoSign bool
}

func (c *Client) base() (string, error) {
	s := strings.TrimRight(strings.TrimSpace(c.Server), "/")
	if s == "" {
		return "", ErrDisabled
	}
	return s, nil
}

func (c *Client) httpc() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	return &http.Client{Timeout: 5 * time.Minute}
}

// do sends the request built by mk, retrying 429/5xx/network errors with backoff.
func (c *Client) do(ctx context.Context, mk func() (*http.Request, error)) (*http.Response, error) {
	max := c.MaxRetries
	if max == 0 {
		max = 4
	}
	sleep := c.Sleep
	if sleep == nil {
		sleep = time.Sleep
	}
	var lastErr error
	for attempt := 0; ; attempt++ {
		req, err := mk()
		if err != nil {
			return nil, err
		}
		req = req.WithContext(ctx)
		resp, err := c.httpc().Do(req)
		var wait time.Duration
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			lastErr = err
		} else if resp.StatusCode == 429 || resp.StatusCode >= 500 {
			lastErr = readAPIError(resp)
			wait = retryAfter(resp.Header.Get("Retry-After"))
		} else {
			return resp, nil
		}
		if attempt >= max {
			return nil, fmt.Errorf("giving up after %d attempts: %w", attempt+1, lastErr)
		}
		if wait == 0 {
			if c.Backoff != nil {
				wait = c.Backoff(attempt)
			} else {
				wait = time.Duration(1<<attempt) * time.Second
			}
		}
		if wait > 2*time.Minute {
			return nil, fmt.Errorf("server asks to retry in %s, not waiting: %w", wait, lastErr)
		}
		sleep(wait)
	}
}

func retryAfter(h string) time.Duration {
	if n, err := strconv.Atoi(strings.TrimSpace(h)); err == nil && n >= 0 {
		return time.Duration(n) * time.Second
	}
	if t, err := http.ParseTime(h); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}

// readAPIError consumes and closes resp, returning an *APIError.
func readAPIError(resp *http.Response) error {
	defer resp.Body.Close()
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	var e struct {
		Error string `json:"error"`
	}
	msg := strings.TrimSpace(string(b))
	if json.Unmarshal(b, &e) == nil && e.Error != "" {
		msg = e.Error
	}
	if msg == "" {
		msg = http.StatusText(resp.StatusCode)
	}
	return &APIError{Status: resp.StatusCode, Message: msg}
}

// Prepare scrubs run with the client's options and returns the exact document that will be sent.
func (c *Client) Prepare(run *schema.Run) (*schema.Run, error) {
	out, _, err := Scrub(run, c.Scrub)
	return out, err
}

// Check returns the exact document Upload would send and the first problem that would make the
// server reject it: an output over its per-field cap (with the exact field and byte count) or a
// document over schema.MaxDocBytes. It does not scrub; call it on the scrubbed run.
func Check(run *schema.Run) ([]byte, error) {
	doc, err := json.Marshal(run)
	if err != nil {
		return nil, fmt.Errorf("encoding run: %w", err)
	}
	if err := run.CheckSizes(); err != nil {
		return nil, fmt.Errorf("run has output over the upload limit: %w", err)
	}
	if err := run.Validate(); err != nil {
		return nil, fmt.Errorf("run does not validate: %w", err)
	}
	if err := schema.CheckDocSize(len(doc)); err != nil {
		return nil, err
	}
	return doc, nil
}

// Separate says why the server will mark an upload of run as "uploaded separately", or "" when it will not. The server
// grades the run either way.
func (c *Client) Separate(run *schema.Run) string {
	if run.Challenge == nil {
		return ""
	}
	if pk, err := install.PublicKey(); c.NoSign || err != nil || (run.Client.Pubkey != "" && run.Client.Pubkey != pk) {
		return "this run was made on another PC or by another user"
	}
	if c.Challenge == nil || c.Challenge.ID() != run.Challenge.ID {
		return "the start code of this run is missing or older than 6 hours"
	}
	return ""
}

// Upload scrubs and uploads run (gzip JSON), then PUTs telemetry (an already-zstd-compressed
// blob from telemetry.WriteBlob; nil to skip) to the presigned URL, and records the claim token.
// A telemetry failure does not fail the upload: Result.TelemetryUploaded stays false and the
// error is returned alongside the Result.
func (c *Client) Upload(ctx context.Context, run *schema.Run, telemetry io.Reader) (*Result, error) {
	base, err := c.base()
	if err != nil {
		return nil, err
	}
	// Reject an output that was already over the cap before scrubbing. Scrubbing caps text it
	// lengthened (a short username becomes "<redacted>"), but it must not paper over a producer
	// that wrote an oversized output in the first place.
	if err := run.CheckSizes(); err != nil {
		return nil, fmt.Errorf("run has output over the upload limit: %w", err)
	}
	clean, err := c.Prepare(run)
	if err != nil {
		return nil, err
	}
	doc, err := Check(clean)
	if err != nil {
		return nil, err
	}
	var gz bytes.Buffer
	zw := gzip.NewWriter(&gz)
	if _, err := zw.Write(doc); err != nil {
		return nil, err
	}
	if err := zw.Close(); err != nil {
		return nil, err
	}
	body := gz.Bytes()
	// A retried POST can reach the server twice (the first response was lost). The same body always has
	// the same key, so the server can deduplicate instead of creating a second submission.
	idem := sha256.Sum256(body)
	var pubkey, sig, chal string
	if !c.NoSign {
		if pk, perr := install.PublicKey(); perr == nil && (clean.Client.Pubkey == "" || clean.Client.Pubkey == pk) {
			if c.Challenge != nil && clean.Challenge != nil && clean.Challenge.ID == c.Challenge.ID() {
				chal = c.Challenge.Challenge
			}
			if s, serr := install.Sign(schema.SigningMessage(body, chal, clean.Client.Version, clean.Client.BuildHash)); serr == nil {
				pubkey, sig = pk, s
			}
		}
	}
	resp, err := c.do(ctx, func() (*http.Request, error) {
		r, err := http.NewRequest(http.MethodPost, base+"/v1/submissions", bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		r.Header.Set("Content-Type", "application/json")
		r.Header.Set("Content-Encoding", "gzip")
		r.Header.Set("Idempotency-Key", hex.EncodeToString(idem[:]))
		if sig != "" {
			r.Header.Set(schema.HeaderPubkey, pubkey)
			r.Header.Set(schema.HeaderSignature, sig)
			if chal != "" {
				r.Header.Set(schema.HeaderChallenge, chal)
			}
		}
		return r, nil
	})
	if err != nil {
		return nil, fmt.Errorf("uploading run: %w", err)
	}
	if resp.StatusCode != http.StatusCreated && resp.StatusCode != http.StatusOK {
		return nil, readAPIError(resp)
	}
	var res Result
	err = json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&res)
	resp.Body.Close()
	if err != nil || res.ID == "" {
		return nil, fmt.Errorf("unexpected server response: %v", err)
	}
	if err := install.SaveUpload(install.Upload{ID: res.ID, ClaimToken: res.ClaimToken, URL: res.URL, Server: base}); err != nil {
		// Never echo the token: this error is printed verbatim to the terminal, and the token is a
		// bearer credential for deleting the submission. The Result still carries it for callers.
		return &res, fmt.Errorf("uploaded as %s but could not save the claim token; it must be claimed manually: %w", res.ID, err)
	}
	if telemetry != nil && res.TelemetryUploadURL != "" {
		if err := c.putTelemetry(ctx, res.TelemetryUploadURL, telemetry); err != nil {
			return &res, fmt.Errorf("run uploaded, telemetry blob failed: %w", err)
		}
		res.TelemetryUploaded = true
	}
	return &res, nil
}

func (c *Client) putTelemetry(ctx context.Context, url string, r io.Reader) error {
	blob, err := io.ReadAll(r)
	if err != nil {
		return fmt.Errorf("reading telemetry: %w", err)
	}
	resp, err := c.do(ctx, func() (*http.Request, error) {
		req, err := http.NewRequest(http.MethodPut, url, bytes.NewReader(blob))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/zstd")
		return req, nil
	})
	if err != nil {
		return err
	}
	if resp.StatusCode/100 != 2 {
		return readAPIError(resp)
	}
	resp.Body.Close()
	return nil
}

// Delete removes a submission using the claim token stored at upload time.
func (c *Client) Delete(ctx context.Context, id string) error {
	u, ok, err := install.Lookup(id)
	if err != nil {
		return err
	}
	// Without a stored claim token, fall back to a signature by this install's key.
	authHeader, pubkey := "Claim "+u.ClaimToken, ""
	if !ok {
		pk, perr := install.PublicKey()
		sig, serr := install.Sign(schema.DeleteMessage(id))
		if perr != nil || serr != nil {
			return fmt.Errorf("no stored claim token for %q and no install key available", id)
		}
		authHeader, pubkey = "Sig "+sig, pk
	}
	base := strings.TrimRight(u.Server, "/")
	if c.Server != "" {
		base = strings.TrimRight(c.Server, "/")
	}
	if base == "" {
		return ErrDisabled
	}
	resp, err := c.do(ctx, func() (*http.Request, error) {
		r, err := http.NewRequest(http.MethodDelete, base+"/v1/submissions/"+id, nil)
		if err != nil {
			return nil, err
		}
		r.Header.Set("Authorization", authHeader)
		if pubkey != "" {
			r.Header.Set(schema.HeaderPubkey, pubkey)
		}
		return r, nil
	})
	if err != nil {
		return fmt.Errorf("deleting: %w", err)
	}
	if resp.StatusCode == http.StatusNotFound {
		// already gone (or never existed): forget the stale token but tell the user.
		resp.Body.Close()
		_ = install.Forget(id)
		return fmt.Errorf("server has no submission %s (already deleted?); local token forgotten", id)
	}
	if resp.StatusCode/100 != 2 {
		return readAPIError(resp)
	}
	resp.Body.Close()
	return install.Forget(id)
}
