package manifest

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// PlaceholderKeyB64 is the all-zero key compiled into development builds. It verifies nothing; release
// builds must override PublicKeyB64 (the release workflow fails if they do not).
const PlaceholderKeyB64 = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="

// PublicKeyB64 is the base64 ed25519 public key the client trusts. It is a PLACEHOLDER (all zero bytes,
// which verifies nothing). Release builds override it:
//
//	go build -ldflags "-X github.com/inferometer/inferometer/client/internal/manifest.PublicKeyB64=<base64>" ./cmd/inferometer
//
// Generate a pair with `go run ./cmd/signmanifest keygen`.
var PublicKeyB64 = PlaceholderKeyB64

// ErrBadSignature is returned when the detached signature does not verify.
var ErrBadSignature = errors.New("manifest signature verification failed")

// ErrInsecureURL is returned for a plain-http manifest URL outside loopback.
var ErrInsecureURL = errors.New("manifest URL must use https (http is allowed only for loopback)")

// ErrReplay is returned when a fetched signed manifest is older than the verified cached one.
var ErrReplay = errors.New("manifest replay rejected")

const maxManifestBytes = 8 << 20

// MaxCachedManifestAge bounds how stale a cached manifest may be before Fetch warns that it is being
// used offline. It is still returned (and re-verified) so an offline client keeps working.
const MaxCachedManifestAge = 7 * 24 * time.Hour

// ManifestExpirySkew tolerates a small clock difference between the signing host and this client when
// checking a signed expiry. It is far shorter than any manifest lifetime, so it cannot keep a genuinely
// stale manifest alive, but a client whose clock is a few minutes fast no longer rejects every fetch.
const ManifestExpirySkew = 5 * time.Minute

// DefaultKey decodes the compiled-in public key, refusing the development placeholder.
func DefaultKey() (ed25519.PublicKey, error) { return ValidatePublicKeyB64(PublicKeyB64) }

// ParsePublicKey decodes a base64 ed25519 public key.
func ParsePublicKey(b64 string) (ed25519.PublicKey, error) {
	raw, err := base64.StdEncoding.DecodeString(strings.TrimSpace(b64))
	if err != nil || len(raw) != ed25519.PublicKeySize {
		return nil, fmt.Errorf("invalid ed25519 public key")
	}
	return ed25519.PublicKey(raw), nil
}

// ValidatePublicKeyB64 decodes b64 and rejects the all-zero placeholder. Release verification uses it to
// prove the binary was built with the production key, not the source-tree default.
func ValidatePublicKeyB64(b64 string) (ed25519.PublicKey, error) {
	key, err := ParsePublicKey(b64)
	if err != nil {
		return nil, err
	}
	if IsPlaceholder(key) {
		return nil, fmt.Errorf("manifest public key is the placeholder (all zero bytes); build with -X .../manifest.PublicKeyB64=<production key>")
	}
	return key, nil
}

// IsPlaceholder reports whether key is the all-zero development placeholder (or empty).
func IsPlaceholder(key ed25519.PublicKey) bool {
	for _, b := range key {
		if b != 0 {
			return false
		}
	}
	return true
}

// Verify checks sig (base64 text or raw 64 bytes) over data and decodes + validates the manifest.
func Verify(data, sig []byte, key ed25519.PublicKey) (*Manifest, error) {
	raw := sig
	if len(sig) != ed25519.SignatureSize {
		d, err := base64.StdEncoding.DecodeString(strings.TrimSpace(string(sig)))
		if err != nil {
			return nil, fmt.Errorf("%w: malformed signature", ErrBadSignature)
		}
		raw = d
	}
	if len(raw) != ed25519.SignatureSize || len(key) != ed25519.PublicKeySize || !ed25519.Verify(key, data, raw) {
		return nil, ErrBadSignature
	}
	var m Manifest
	dec := json.NewDecoder(strings.NewReader(string(data)))
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("decode manifest: %w", err)
	}
	if err := m.Validate(); err != nil {
		return nil, err
	}
	m.SHA256, m.KeyID = hexSHA256(data), KeyID(key)
	return &m, nil
}

func hexSHA256(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

// KeyID is the short fingerprint of a public key: the first 16 hex chars of sha256(key).
func KeyID(key ed25519.PublicKey) string { return hexSHA256(key)[:16] }

// Sign produces a base64 detached signature.
func Sign(data []byte, priv ed25519.PrivateKey) string {
	return base64.StdEncoding.EncodeToString(ed25519.Sign(priv, data))
}

// FetchOptions control Fetch.
type FetchOptions struct {
	Key           ed25519.PublicKey // default: compiled-in key
	CacheDir      string            // default: os.UserCacheDir()/inferometer/manifest
	HTTP          *http.Client
	ClientVersion string // checked against min_client_version when non-empty
	AllowHTTP     bool   // allow plain http for non-loopback (tests/enterprise mirrors); default: https only
	Now           func() time.Time
}

// Fetch loads the manifest from src (http(s) URL or local file; the signature is src+".sig"),
// verifies it and caches the verified bytes. If the network fetch fails, the cached copy (re-verified) is used
// and marked stale when it is older than MaxCachedManifestAge or past its signed expiry. A fetched manifest with
// an older serial/issued_at than the cached one is rejected as a replay.
func Fetch(ctx context.Context, src string, o FetchOptions) (*Manifest, error) {
	key := o.Key
	if key == nil {
		var err error
		if key, err = DefaultKey(); err != nil {
			return nil, err
		}
	}
	cache := o.CacheDir
	if cache == "" {
		if d, err := os.UserCacheDir(); err == nil {
			cache = filepath.Join(d, "inferometer", "manifest")
		}
	}
	now := time.Now
	if o.Now != nil {
		now = o.Now
	}
	cached, cachedErr := loadCached(cache, src, key)
	data, sig, err := load(ctx, src, o.HTTP, o.AllowHTTP)
	if err != nil {
		if cachedErr == nil {
			return serveCached(cached, cache, src, o, now, err)
		}
		return nil, err
	}
	m, err := Verify(data, sig, key)
	if err != nil {
		return nil, err // never fall back to cache on a bad signature: that would mask tampering
	}
	if cachedErr == nil && OlderThan(m, cached) {
		// A bootstrap/manifest-volume reset can serve an older signed document for a while. The cached copy is
		// verified and newer; keep using it rather than failing every run until the next publish. Never do this
		// for a bad signature (handled above) or an expired cache (serveCached would otherwise serve it stale).
		if err := cached.CheckFreshness(now()); err == nil {
			return serveCached(cached, cache, src, o, now, ErrReplay)
		}
		return nil, fmt.Errorf("%w: fetched serial %d is older than cached serial %d", ErrReplay, m.Serial, cached.Serial)
	}
	if err := finish(m, o, now()); err != nil {
		return nil, err
	}
	if cache != "" {
		p := cachePath(cache, src)
		if os.MkdirAll(filepath.Dir(p), 0o755) == nil {
			_ = os.WriteFile(p, data, 0o644)
			_ = os.WriteFile(p+".sig", sig, 0o644)
		}
	}
	return m, nil
}

// serveCached returns a re-verified cached manifest after a fetch failure, bounded by an explicit
// freshness warning instead of being trusted forever and silently.
func serveCached(m *Manifest, cache, src string, o FetchOptions, now func() time.Time, cause error) (*Manifest, error) {
	m.FromCache = true
	age := cachedAge(m, cache, src, now())
	m.CacheAge = age
	if err := m.CheckFreshness(now()); err != nil || age > MaxCachedManifestAge {
		m.Stale = true
	}
	if err := m.CheckClientVersion(o.ClientVersion); err != nil {
		return nil, err
	}
	why := "the network fetch failed"
	if errors.Is(cause, ErrReplay) {
		why = "the served manifest is older than the cache"
	}
	if m.Stale {
		slog.Warn("using a stale cached signed manifest: "+why+" and the cache is old",
			"src", src, "age", age.Round(time.Minute), "stale", true, "err", cause)
	} else {
		slog.Info("using the cached signed manifest: "+why, "src", src, "age", age.Round(time.Minute), "err", cause)
	}
	return m, nil
}

func cachedAge(m *Manifest, cache, src string, now time.Time) time.Duration {
	if issued, err := m.Issued(); err == nil && !issued.IsZero() {
		if d := now.Sub(issued); d > 0 {
			return d
		}
		return 0
	}
	if cache != "" {
		if fi, err := os.Stat(cachePath(cache, src)); err == nil {
			if d := now.Sub(fi.ModTime()); d > 0 {
				return d
			}
		}
	}
	return 0
}

func finish(m *Manifest, o FetchOptions, now time.Time) error {
	if o.ClientVersion != "" {
		if err := m.CheckClientVersion(o.ClientVersion); err != nil {
			return err
		}
	}
	return m.CheckFreshness(now)
}

func cachePath(dir, src string) string {
	r := strings.NewReplacer("/", "_", "\\", "_", ":", "_", "?", "_", "&", "_", "=", "_")
	return filepath.Join(dir, r.Replace(src)+".json")
}

func loadCached(dir, src string, key ed25519.PublicKey) (*Manifest, error) {
	if dir == "" {
		return nil, errors.New("no cache")
	}
	p := cachePath(dir, src)
	d, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	s, err := os.ReadFile(p + ".sig")
	if err != nil {
		return nil, err
	}
	return Verify(d, s, key)
}

func load(ctx context.Context, src string, hc *http.Client, allowHTTP bool) (data, sig []byte, err error) {
	if u, perr := url.Parse(src); perr == nil && (u.Scheme == "http" || u.Scheme == "https") {
		if u.Scheme == "http" && !allowHTTP && !isLoopbackHost(u.Hostname()) {
			return nil, nil, fmt.Errorf("%w: %s", ErrInsecureURL, src)
		}
		if hc == nil {
			hc = &http.Client{Timeout: 30 * time.Second}
		}
		if data, err = httpGet(ctx, hc, src); err != nil {
			return nil, nil, err
		}
		sig, err = httpGet(ctx, hc, src+".sig")
		return data, sig, err
	}
	if data, err = os.ReadFile(src); err != nil {
		return nil, nil, err
	}
	sig, err = os.ReadFile(src + ".sig")
	return data, sig, err
}

// isLoopbackHost reports whether host names this machine (localhost or a loopback IP literal).
func isLoopbackHost(host string) bool {
	if strings.EqualFold(strings.TrimSpace(host), "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func httpGet(ctx context.Context, hc *http.Client, u string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return nil, fmt.Errorf("GET %s: status %d", u, resp.StatusCode)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxManifestBytes+1))
	if err != nil {
		return nil, err
	}
	if len(b) > maxManifestBytes {
		return nil, fmt.Errorf("GET %s: too large", u)
	}
	return b, nil
}
