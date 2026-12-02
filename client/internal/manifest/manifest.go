// Package manifest defines the signed engine manifest (ARCHITECTURE §6, BENCHMARK_SPEC §11):
// a JSON document plus a detached ed25519 signature. The public key is compiled in.
package manifest

import (
	"fmt"
	"strconv"
	"strings"
	"time"
)

// Manifest is the signed document. The signature covers the exact bytes served.
type Manifest struct {
	Version          int       `json:"version"`
	MinClientVersion string    `json:"min_client_version"`
	SuiteVersion     string    `json:"suite_version"`
	Engines          []Engine  `json:"engines"`
	RefPacks         []RefPack `json:"refpacks,omitempty"`

	// Serial is monotonic across published manifests; IssuedAt/ExpiresAt are RFC3339. They are optional
	// for backward compatibility with older signed documents, but when a cached manifest carries a serial
	// an older replacement is rejected as a replay (manifest.Fetch).
	Serial    int64  `json:"serial,omitempty"`
	IssuedAt  string `json:"issued_at,omitempty"`
	ExpiresAt string `json:"expires_at,omitempty"`

	// Set by Verify/Fetch (never part of the signed document): sha256 of the verified bytes and the short
	// fingerprint of the public key that verified them. Used for the run's audit trail.
	SHA256 string `json:"-"`
	KeyID  string `json:"-"`

	// Set by Fetch when a verified copy came from the local cache because the network failed. Stale
	// means it is older than the freshness bound (or past expires_at) and was still served for offline use.
	FromCache bool          `json:"-"`
	CacheAge  time.Duration `json:"-"`
	Stale     bool          `json:"-"`
}

// RefPack points to a reference pack (BENCHMARK_SPEC §7.2); downloads are sha256 pinned.
type RefPack struct {
	ID        string   `json:"id"`
	BaseModel string   `json:"base_model"`
	Aliases   []string `json:"aliases,omitempty"` // extra exact model spellings this pack is valid for
	URL       string   `json:"url"`
	SHA256    string   `json:"sha256"`
	SizeBytes int64    `json:"size_bytes,omitempty"`
}

// Engine is one installable, launchable engine configuration (one backend build).
type Engine struct {
	ID        string   `json:"id"`
	Engine    string   `json:"engine"`
	Backend   string   `json:"backend,omitempty"`
	Platforms []string `json:"platforms,omitempty"` // "linux-amd64", "windows-amd64", "darwin-arm64"; empty = any
	Requires  Requires `json:"requires"`
	Install   Install  `json:"install"`
	// Launch is a command template. Tokens: {bin} (install dir), {exe} (user binary for kind=system),
	// {model}, {port}, {ctx}, {tag}/{version} (the resolved engine release). Quotes group arguments;
	// substitution happens per argument.
	Launch string `json:"launch"`
	// Env is extra environment for the launched process. Values take the same tokens as Launch plus {store}, the engine's
	// private model store directory (<cache>/engines/<engine id>/_store). Used by engines configured by environment, e.g.
	// Ollama's OLLAMA_HOST / OLLAMA_MODELS / OLLAMA_CONTEXT_LENGTH. For docker engines each entry becomes `-e KEY=VALUE`.
	Env map[string]string `json:"env,omitempty"`
	// Setup is an optional step between readiness and benchmarking, for engines that cannot take a model on their command
	// line (Ollama). It decides the served model id the benchmark uses. See SetupOllamaImport.
	Setup   *Setup            `json:"setup,omitempty"`
	Ready   Ready             `json:"ready"`
	Formats []string          `json:"formats"` // gguf | safetensors | exl2 | exl3
	FlagMap map[string]string `json:"flag_map,omitempty"`
	Grid    []Axis            `json:"grid,omitempty"` // --sweep flag grid (llama.cpp family)
}

// Setup kinds. A client that does not know a kind fails that engine (install_failed) instead of rejecting the manifest.
const SetupOllamaImport = "ollama_import" // upload the GGUF as a blob, POST /api/create, serve it under a derived name

// Setup is a post-launch, pre-benchmark step. Only Kind exists today; the shape leaves room for per-kind options.
type Setup struct {
	Kind string `json:"kind"`
}

type Requires struct {
	GPUVendor string `json:"gpu_vendor,omitempty"` // nvidia | amd | intel | apple | "" (any)
	MinDriver string `json:"min_driver,omitempty"`
}

// Install kinds.
const (
	KindGitHubRelease = "github_release"
	KindDocker        = "docker"
	KindPipVenv       = "pip_venv"
	KindSystem        = "system"
)

// Engine version channels (install.channel). "latest" resolves the newest non-prerelease, non-draft
// release of the engine's repository at install time; "pinned" installs the manifest's exact assets.
const (
	ChannelLatest = "latest"
	ChannelPinned = "pinned"
)

type Install struct {
	Kind string `json:"kind"`
	// github_release
	Repo   string  `json:"repo,omitempty"`
	Pin    string  `json:"pin,omitempty"` // release tag / image tag / pip version; names the cache dir
	Assets []Asset `json:"assets,omitempty"`
	// Channel selects how the engine version is chosen (github_release only). Empty means "latest"; an
	// explicit "pinned" keeps the manifest's exact pin/assets. The assets/pin remain the fallback for
	// "latest" when a newer release cannot be resolved or verified.
	Channel string `json:"channel,omitempty"`
	// AssetPattern is the default asset matcher for "latest" (a template with {tag}, {version}, {os},
	// {arch} and * wildcards, an exact name, or a regular expression prefixed with "re:"). Per-asset
	// Pattern overrides it. When empty, the pattern is derived from the pinned asset name by replacing
	// the pin with {tag}.
	AssetPattern string `json:"asset_pattern,omitempty"`
	// BinPath is the sub directory that is {bin}, for archives whose layout must be kept as is (e.g. "build/bin"). Without it
	// every archive is flattened: a single top-level folder (llama.cpp's "llama-b12833/", named after each release) is
	// removed, so the engine always lives directly in the fixed directory <cache>/engines/<engine id>/<tag or pin>/.
	BinPath string `json:"bin_path,omitempty"`
	// docker
	Image       string   `json:"image,omitempty"`
	ImageDigest string   `json:"image_digest,omitempty"` // sha256:... pinned; preferred over tag
	DockerArgs  []string `json:"docker_args,omitempty"`
	ModelMount  string   `json:"model_mount,omitempty"` // container path the model is mounted at (default /models)
	// pip_venv
	Python   string   `json:"python,omitempty"`   // interpreter (default python3)
	Packages []string `json:"packages,omitempty"` // each "name==version"; must be pinned
}

// Asset is one downloadable file pinned by sha256.
type Asset struct {
	Platform string `json:"platform"` // "linux-amd64"; empty = any
	Name     string `json:"name"`
	URL      string `json:"url,omitempty"` // default https://github.com/<repo>/releases/download/<pin>/<name>
	SHA256   string `json:"sha256"`
	// Pattern overrides install.asset_pattern for this asset when channel=latest (templates/regex as
	// described on Install.AssetPattern). It lets one engine map several release assets, e.g. a CUDA
	// build plus its separate cudart runtime archive.
	Pattern string `json:"pattern,omitempty"`
	// Several assets for one platform are all installed into the same directory, in order (e.g. llama.cpp's CUDA build
	// plus its separate cudart runtime archive). Into is an optional sub directory of the install dir to extract into.
	Into string `json:"into,omitempty"`
}

type Ready struct {
	HTTPGet      string `json:"http_get"`
	ExpectStatus int    `json:"expect_status"`
	TimeoutS     int    `json:"timeout_s"`
}

// Axis is one sweep dimension. Values[0] is the baseline; the sweep runs the baseline plus each
// other value one at a time (not the cartesian product).
type Axis struct {
	Name   string      `json:"name"`
	When   string      `json:"when,omitempty"` // "" | "low_vram"
	Values []AxisValue `json:"values"`
}

type AxisValue struct {
	Label string `json:"label"`
	Args  string `json:"args"` // appended to the launch command
}

// Find returns the engine with id.
func (m *Manifest) Find(id string) (*Engine, bool) {
	for i := range m.Engines {
		if m.Engines[i].ID == id {
			return &m.Engines[i], true
		}
	}
	return nil, false
}

// ChannelOrDefault is the engine's version channel. Only github_release entries resolve versions; every
// other install kind is inherently pinned (docker digest, pip version, user binary).
func (e *Engine) ChannelOrDefault() string {
	if e.Install.Kind != KindGitHubRelease {
		return ChannelPinned
	}
	if e.Install.Channel == "" {
		return ChannelLatest
	}
	return e.Install.Channel
}

// Validate checks structural invariants (not signatures).
func (m *Manifest) Validate() error {
	if m.Version < 1 {
		return fmt.Errorf("manifest version %d invalid", m.Version)
	}
	if m.Serial < 0 {
		return fmt.Errorf("manifest serial %d invalid", m.Serial)
	}
	issued, err := m.Issued()
	if err != nil {
		return err
	}
	expires, err := m.Expires()
	if err != nil {
		return err
	}
	if !issued.IsZero() && !expires.IsZero() && !expires.After(issued) {
		return fmt.Errorf("manifest expires_at %s is not after issued_at %s", m.ExpiresAt, m.IssuedAt)
	}
	seen := map[string]bool{}
	for _, e := range m.Engines {
		if e.ID == "" || seen[e.ID] {
			return fmt.Errorf("engine id %q empty or duplicate", e.ID)
		}
		seen[e.ID] = true
		if h := e.Ready.HTTPGet; h != "" && !strings.HasPrefix(h, "/") {
			return fmt.Errorf("engine %s: ready.http_get must be a path such as \"/health\", got %q", e.ID, h)
		}
		switch e.Install.Channel {
		case "", ChannelLatest, ChannelPinned:
		default:
			return fmt.Errorf("engine %s: unknown channel %q (latest|pinned)", e.ID, e.Install.Channel)
		}
		switch e.Install.Kind {
		case KindGitHubRelease:
			if len(e.Install.Assets) == 0 {
				return fmt.Errorf("engine %s: github_release needs assets", e.ID)
			}
			for _, a := range e.Install.Assets {
				if len(a.SHA256) != 64 {
					return fmt.Errorf("engine %s: asset %s lacks a sha256 pin", e.ID, a.Name)
				}
			}
			if e.Install.Pin == "" {
				return fmt.Errorf("engine %s: missing pin", e.ID)
			}
		case KindDocker:
			if e.Install.Image == "" {
				return fmt.Errorf("engine %s: docker needs image", e.ID)
			}
			if e.Install.ImageDigest == "" && e.Install.Pin == "" {
				return fmt.Errorf("engine %s: docker image must be pinned", e.ID)
			}
		case KindPipVenv:
			if len(e.Install.Packages) == 0 {
				return fmt.Errorf("engine %s: pip_venv needs packages", e.ID)
			}
			for _, p := range e.Install.Packages {
				if !strings.Contains(p, "==") {
					return fmt.Errorf("engine %s: package %q is not pinned (name==version)", e.ID, p)
				}
			}
		case KindSystem:
		default:
			return fmt.Errorf("engine %s: unknown install kind %q", e.ID, e.Install.Kind)
		}
		if e.Setup != nil && e.Setup.Kind == "" {
			return fmt.Errorf("engine %s: setup needs a kind", e.ID)
		}
		if e.Launch == "" {
			return fmt.Errorf("engine %s: empty launch template", e.ID)
		}
	}
	return nil
}

// Issued returns the signed issue time, or the zero time when the field is absent.
func (m *Manifest) Issued() (time.Time, error) { return parseManifestTime(m.IssuedAt, "issued_at") }

// Expires returns the signed expiry time, or the zero time when the field is absent.
func (m *Manifest) Expires() (time.Time, error) { return parseManifestTime(m.ExpiresAt, "expires_at") }

func parseManifestTime(s, field string) (time.Time, error) {
	if strings.TrimSpace(s) == "" {
		return time.Time{}, nil
	}
	t, err := time.Parse(time.RFC3339, strings.TrimSpace(s))
	if err != nil {
		return time.Time{}, fmt.Errorf("manifest %s %q is not RFC3339: %w", field, s, err)
	}
	return t, nil
}

// CheckFreshness rejects a manifest whose signed expires_at has passed by more than ManifestExpirySkew.
// The small allowance absorbs clock skew between the signing host and this client. A manifest without an
// expiry (older documents) is accepted; its age is handled by the cache freshness bound in Fetch.
func (m *Manifest) CheckFreshness(now time.Time) error {
	exp, err := m.Expires()
	if err != nil {
		return err
	}
	if !exp.IsZero() && now.After(exp.Add(ManifestExpirySkew)) {
		return fmt.Errorf("manifest expired at %s; refusing to use it", m.ExpiresAt)
	}
	return nil
}

// OlderThan reports whether signed manifest a is older than b: by serial when both carry one, else by
// issued_at when both carry one. It returns false when the documents are not comparable.
func OlderThan(a, b *Manifest) bool {
	if a == nil || b == nil {
		return false
	}
	if b.Serial > 0 {
		return a.Serial < b.Serial
	}
	ai, aerr := a.Issued()
	bi, berr := b.Issued()
	return aerr == nil && berr == nil && !ai.IsZero() && !bi.IsZero() && ai.Before(bi)
}

// CheckClientVersion errors when clientVersion is older than min_client_version.
// "0.0.0-dev" style versions compare on their numeric prefix.
func (m *Manifest) CheckClientVersion(clientVersion string) error {
	if m.MinClientVersion == "" || CompareVersions(clientVersion, m.MinClientVersion) >= 0 {
		return nil
	}
	return fmt.Errorf("manifest requires client >= %s (this is %s); please update inferometer", m.MinClientVersion, clientVersion)
}

// CompareVersions compares dotted numeric versions ("v1.2.3-rc1" -> 1.2.3).
func CompareVersions(a, b string) int {
	pa, pb := parseVer(a), parseVer(b)
	for i := 0; i < 3; i++ {
		if pa[i] != pb[i] {
			if pa[i] < pb[i] {
				return -1
			}
			return 1
		}
	}
	return 0
}

func parseVer(s string) [3]int {
	s = strings.TrimPrefix(strings.TrimSpace(s), "v")
	if i := strings.IndexAny(s, "-+"); i >= 0 {
		s = s[:i]
	}
	var out [3]int
	for i, p := range strings.SplitN(s, ".", 3) {
		out[i], _ = strconv.Atoi(p)
	}
	return out
}
