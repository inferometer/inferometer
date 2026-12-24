// Package orchestrator implements comparative mode's engine handling: install, launch, readiness,
// stop, failure classification and eligibility (BENCHMARK_SPEC §11, ARCHITECTURE §4.2/§6).
package orchestrator

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/schema/redact"
)

// Installed describes an engine ready to launch.
type Installed struct {
	Engine *manifest.Engine
	Dir    string // {bin}: directory holding the engine files (venv bin dir for pip_venv)
	Exe    string // kind=system: user-provided binary
	Image  string // kind=docker: pinned image reference
	// Release records how a github_release engine's version was chosen (nil for other install kinds).
	Release *ReleaseResolution
}

// Installer installs engines into a cache. Zero value is usable.
type Installer struct {
	CacheDir string // default os.UserCacheDir()/inferometer/engines
	HTTP     *http.Client
	// SystemBin maps engine id -> user-provided binary path for kind=system.
	SystemBin map[string]string
	// Exec runs an install-time command (docker pull, python -m venv, pip install). Default: os/exec.
	Exec func(ctx context.Context, name string, args ...string) error
	// Platform overrides runtime.GOOS-runtime.GOARCH (tests).
	Platform string
	// Channel overrides every engine's manifest channel ("latest" or "pinned"). Empty keeps the
	// manifest's per-engine channel.
	Channel string
	// DefaultChannel is used when neither Channel nor the manifest entry names one. Empty keeps the
	// historical pinned behaviour for direct Installer use; `compare` sets "latest".
	DefaultChannel string
	// Ref resolves every github_release engine to this exact tag (implies pinned, verified by the
	// release's checksums). An explicit ref never falls back to the manifest pin: that would silently
	// benchmark a different version than the one asked for.
	Ref string
	// APIBase / DownloadBase / Token override the GitHub endpoints (tests); empty uses github.com
	// and $GITHUB_TOKEN.
	APIBase, DownloadBase, Token string

	resolutions     map[string]*ReleaseResolution
	releaseResolver *ReleaseResolver
}

func (in *Installer) platform() string {
	if in.Platform != "" {
		return in.Platform
	}
	return Platform()
}

// Platform returns "linux-amd64" style id for the running system.
func Platform() string { return runtime.GOOS + "-" + runtime.GOARCH }

func (in *Installer) cacheDir() (string, error) {
	if in.CacheDir != "" {
		return in.CacheDir, nil
	}
	d, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(d, "inferometer", "engines"), nil
}

// StoreDir is the engine's private model store (<cache>/<engine id>/_store, beside the per-pin install dirs). Engines that keep
// their own model library (Ollama's OLLAMA_MODELS) are pointed here so the benchmark never touches the user's own store.
func (in *Installer) StoreDir(e *manifest.Engine) (string, error) {
	cache, err := in.cacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(cache, safeName(e.ID), "_store"), nil
}

func (in *Installer) run(ctx context.Context, name string, args ...string) error {
	if in.Exec != nil {
		return in.Exec(ctx, name, args...)
	}
	out, err := exec.CommandContext(ctx, name, args...).CombinedOutput()
	if err != nil {
		return fmt.Errorf("%s %s: %w: %s", name, strings.Join(args, " "), err, tail(string(out), 500))
	}
	return nil
}

func tail(s string, n int) string {
	if len(s) > n {
		return s[len(s)-n:]
	}
	return s
}

// Install makes the engine available and returns how to launch it.
func (in *Installer) Install(ctx context.Context, e *manifest.Engine) (*Installed, error) {
	switch e.Install.Kind {
	case manifest.KindSystem:
		p := in.SystemBin[e.ID]
		if p == "" {
			return nil, fmt.Errorf("engine %s is user-installed: provide its binary path", e.ID)
		}
		if _, err := os.Stat(p); err != nil {
			return nil, fmt.Errorf("engine %s binary: %w", e.ID, err)
		}
		return &Installed{Engine: e, Exe: p, Dir: filepath.Dir(p)}, nil
	case manifest.KindGitHubRelease:
		return in.installRelease(ctx, e)
	case manifest.KindDocker:
		img := DockerImageRef(e)
		if err := in.run(ctx, "docker", "pull", img); err != nil {
			return nil, err
		}
		return &Installed{Engine: e, Image: img}, nil
	case manifest.KindPipVenv:
		return in.installPip(ctx, e)
	}
	return nil, fmt.Errorf("engine %s: unknown install kind %q", e.ID, e.Install.Kind)
}

// effectiveChannel picks the channel for e: an explicit --engine-release pins, then the installer override,
// then the manifest entry, then the installer default. Direct Installer use defaults to pinned so
// library callers keep the historical behaviour; `compare` sets DefaultChannel=latest.
func (in *Installer) effectiveChannel(e *manifest.Engine) string {
	if e.Install.Kind != manifest.KindGitHubRelease {
		return manifest.ChannelPinned
	}
	if in.Ref != "" {
		return manifest.ChannelPinned
	}
	if in.Channel != "" {
		return in.Channel
	}
	if e.Install.Channel != "" {
		return e.Install.Channel
	}
	if in.DefaultChannel != "" {
		return in.DefaultChannel
	}
	return manifest.ChannelPinned
}

// Resolution returns how engine id's version was chosen (nil if it was not a github_release install).
func (in *Installer) Resolution(id string) *ReleaseResolution {
	return in.resolutions[id]
}

func (in *Installer) recordResolution(id string, r *ReleaseResolution) {
	if r == nil {
		return
	}
	if in.resolutions == nil {
		in.resolutions = map[string]*ReleaseResolution{}
	}
	in.resolutions[id] = r
}

func (in *Installer) resolver() *ReleaseResolver {
	if in.releaseResolver == nil {
		in.releaseResolver = &ReleaseResolver{
			HTTP: in.HTTP, APIBase: in.APIBase, DownloadBase: in.DownloadBase,
			Token: in.Token, Platform: in.platform(),
		}
	}
	return in.releaseResolver
}

func (in *Installer) installRelease(ctx context.Context, e *manifest.Engine) (*Installed, error) {
	channel := in.effectiveChannel(e)
	if channel != manifest.ChannelLatest && channel != manifest.ChannelPinned {
		return nil, fmt.Errorf("engine %s: unknown channel %q", e.ID, channel)
	}

	// Pinned without an explicit ref is exactly the historical path: no API call, the manifest's
	// assets and sha256 pins are authoritative.
	if channel == manifest.ChannelPinned && in.Ref == "" {
		plan := in.pinnedPlan(e, channel)
		if plan == nil {
			return nil, fmt.Errorf("engine %s: no release asset for %s", e.ID, in.platform())
		}
		inst, err := in.installPlan(ctx, e, plan)
		if err != nil {
			in.recordResolution(e.ID, &ReleaseResolution{Channel: channel, Repo: e.Install.Repo,
				Tag: plan.Tag, Version: plan.Version, ChecksumSource: plan.ChecksumSource, Error: err.Error()})
			return nil, err
		}
		in.recordResolution(e.ID, resolutionFromPlan(plan))
		return inst, nil
	}

	// An explicit --engine-release is strict: the user asked for one version, so a resolution or
	// verification failure is an install failure, not a silent fallback to a different release.
	if in.Ref != "" {
		plan, err := in.resolver().Plan(ctx, e, manifest.ChannelPinned, in.Ref)
		if err != nil {
			in.recordResolution(e.ID, &ReleaseResolution{Channel: manifest.ChannelPinned, Ref: in.Ref,
				Repo: e.Install.Repo, Error: err.Error()})
			return nil, err
		}
		inst, err := in.installPlan(ctx, e, plan)
		if err != nil {
			res := resolutionFromPlan(plan)
			res.Error = err.Error()
			in.recordResolution(e.ID, res)
			return nil, err
		}
		in.recordResolution(e.ID, resolutionFromPlan(plan))
		return inst, nil
	}

	// latest: resolve, verify and install the newest stable release. Any failure along the way
	// (API unavailable, renamed asset, missing checksum, bad hash, unexpected redirect) falls back
	// to the manifest's pinned asset and is recorded in the run's detection warnings.
	plan, err := in.resolver().Plan(ctx, e, manifest.ChannelLatest, "")
	if err == nil {
		var inst *Installed
		inst, err = in.installPlan(ctx, e, plan)
		if err == nil {
			in.recordResolution(e.ID, resolutionFromPlan(plan))
			return inst, nil
		}
	}
	// The reason is stored in the run. A network error can name the local DNS server or a proxy.
	reason := redact.String(fmt.Sprintf("latest release for %s could not be used: %v; using pinned %s", e.Install.Repo, err, e.Install.Pin))
	pinned := in.pinnedPlan(e, manifest.ChannelLatest)
	if pinned == nil {
		in.recordResolution(e.ID, &ReleaseResolution{Channel: manifest.ChannelLatest, Repo: e.Install.Repo,
			Error: reason, Fallback: true, FallbackReason: reason})
		return nil, errors.New(reason)
	}
	pinned.ReleaseDate = in.pinnedReleaseDate(ctx, e)
	inst, perr := in.installPlan(ctx, e, pinned)
	res := resolutionFromPlan(pinned)
	res.Channel = manifest.ChannelLatest
	res.Fallback = true
	res.FallbackReason = reason
	if perr != nil {
		res.Error = perr.Error()
		in.recordResolution(e.ID, res)
		return nil, fmt.Errorf("%s; the pinned asset also failed: %w", reason, perr)
	}
	in.recordResolution(e.ID, res)
	return inst, nil
}

// pinnedPlan turns the manifest's exact assets into an install plan.
func (in *Installer) pinnedPlan(e *manifest.Engine, channel string) *ReleasePlan {
	assets := platformAssets(e, in.platform())
	if len(assets) == 0 {
		return nil
	}
	specs := make([]ResolvedAsset, len(assets))
	for i, a := range assets {
		u := a.URL
		if u == "" {
			u = fmt.Sprintf("https://github.com/%s/releases/download/%s/%s", e.Install.Repo, e.Install.Pin, a.Name)
		}
		specs[i] = ResolvedAsset{Name: a.Name, URL: u, SHA256: strings.ToLower(a.SHA256), Into: a.Into}
	}
	return &ReleasePlan{Channel: channel, Repo: e.Install.Repo, Tag: e.Install.Pin,
		Version: normalizeVersion(e.Install.Pin), Assets: specs, ChecksumSource: "manifest-pin"}
}

// pinnedReleaseDate looks up the manifest pin's publication date when the latest channel fell back to
// it, so a fallback run still carries the release month of the version actually installed. It is best
// effort: the same outage that caused the fallback usually leaves the date empty, and that is fine.
func (in *Installer) pinnedReleaseDate(ctx context.Context, e *manifest.Engine) string {
	if e.Install.Repo == "" || e.Install.Pin == "" {
		return ""
	}
	rel, err := in.resolver().tagRelease(ctx, e.Install.Repo, e.Install.Pin)
	if err != nil {
		return ""
	}
	return releaseDateString(rel)
}

func resolutionFromPlan(p *ReleasePlan) *ReleaseResolution {
	return &ReleaseResolution{Channel: p.Channel, Ref: p.Ref, Repo: p.Repo, Tag: p.Tag,
		Version: p.Version, Commit: p.Commit, ReleaseDate: p.ReleaseDate, ChecksumSource: p.ChecksumSource}
}

type fetchSpec struct {
	Name, URL, SHA256, Into string
	Size                    int64
	StrictRedirect          bool
}

func specsOf(assets []ResolvedAsset) []fetchSpec {
	out := make([]fetchSpec, len(assets))
	for i, a := range assets {
		out[i] = fetchSpec{Name: a.Name, URL: a.URL, SHA256: strings.ToLower(a.SHA256), Into: a.Into, Size: a.Size,
			StrictRedirect: a.StrictRedirect}
	}
	return out
}

// installPlan downloads and extracts a plan into <cache>/<engine id>/<tag>/.
func (in *Installer) installPlan(ctx context.Context, e *manifest.Engine, plan *ReleasePlan) (*Installed, error) {
	if len(plan.Assets) == 0 {
		return nil, fmt.Errorf("engine %s: empty release plan", e.ID)
	}
	cache, err := in.cacheDir()
	if err != nil {
		return nil, err
	}
	specs := specsOf(plan.Assets)
	want := fetchKey(specs)
	dir := filepath.Join(cache, safeName(e.ID), safeName(plan.Tag))
	binDir := func() (string, error) {
		if e.Install.BinPath != "" {
			return safeJoin(dir, e.Install.BinPath)
		}
		return singleTopDir(dir), nil // a no-op for flattened installs; still finds installs cached before flattening
	}
	marker := filepath.Join(dir, ".installed-sha256")
	if b, err := os.ReadFile(marker); err == nil && strings.TrimSpace(string(b)) == want {
		bin, err := binDir()
		if err != nil {
			return nil, err
		}
		return &Installed{Engine: e, Dir: bin, Release: resolutionFromPlan(plan)}, nil
	}
	if err := os.MkdirAll(cache, 0o755); err != nil {
		return nil, err
	}
	tmp, err := os.MkdirTemp(cache, ".dl-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmp)
	stage := filepath.Join(tmp, "x")
	if err := os.MkdirAll(stage, 0o755); err != nil {
		return nil, err
	}
	for i, spec := range specs {
		if err := in.fetchAsset(ctx, e, spec, filepath.Join(tmp, fmt.Sprintf("a%d", i)), stage); err != nil {
			return nil, err
		}
	}
	if err := os.WriteFile(filepath.Join(stage, ".installed-sha256"), []byte(want+"\n"), 0o644); err != nil {
		return nil, err
	}
	_ = os.RemoveAll(dir)
	if err := os.MkdirAll(filepath.Dir(dir), 0o755); err != nil {
		return nil, err
	}
	if err := os.Rename(stage, dir); err != nil {
		return nil, err
	}
	bin, err := binDir()
	if err != nil {
		return nil, err
	}
	return &Installed{Engine: e, Dir: bin, Release: resolutionFromPlan(plan)}, nil
}

// fetchKey is the cache marker: the pinned/expected hashes, or sizes when a release only published
// sizes. Pinned installs keep the historical hash-only marker.
func fetchKey(specs []fetchSpec) string {
	parts := make([]string, len(specs))
	for i, s := range specs {
		if s.SHA256 != "" {
			parts[i] = strings.ToLower(s.SHA256)
		} else {
			parts[i] = fmt.Sprintf("size:%d", s.Size)
		}
	}
	return strings.Join(parts, ",")
}

// fetchAsset downloads one asset into work, checks its expected hash/size and extracts it into stage
// (or stage/Into). Unless the manifest sets bin_path, the archive's single top-level folder is
// dropped so every engine has the same fixed layout.
func (in *Installer) fetchAsset(ctx context.Context, e *manifest.Engine, spec fetchSpec, work, stage string) error {
	if err := os.MkdirAll(work, 0o755); err != nil {
		return err
	}
	u := spec.URL
	if u == "" {
		u = fmt.Sprintf("https://github.com/%s/releases/download/%s/%s", e.Install.Repo, e.Install.Pin, spec.Name)
	}
	archive := filepath.Join(work, "asset")
	got, size, err := in.download(ctx, u, archive, spec.StrictRedirect)
	if err != nil {
		return fmt.Errorf("download %s: %w", spec.Name, err)
	}
	if spec.Size > 0 && size != spec.Size {
		return fmt.Errorf("size mismatch for %s: release publishes %d bytes, downloaded %d", spec.Name, spec.Size, size)
	}
	if spec.SHA256 != "" {
		if got != spec.SHA256 {
			return fmt.Errorf("sha256 mismatch for %s: expected %s, downloaded %s", spec.Name, spec.SHA256, got)
		}
	} else if spec.Size <= 0 {
		return fmt.Errorf("refusing to install %s: no checksum or size to verify", spec.Name)
	}
	out := filepath.Join(work, "out")
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	switch n := strings.ToLower(spec.Name); {
	case strings.HasSuffix(n, ".zip"):
		err = ExtractZip(archive, out)
	case strings.HasSuffix(n, ".tar.gz"), strings.HasSuffix(n, ".tgz"):
		err = ExtractTarGz(archive, out)
	case strings.HasSuffix(n, ".tar.zst"):
		err = ExtractTarZst(archive, out)
	default: // a single binary
		var f *os.File
		if f, err = os.Open(archive); err == nil {
			x := &extractor{root: out}
			err = x.writeFile(filepath.Join(out, filepath.Base(spec.Name)), 0o755, f)
			f.Close()
		}
	}
	if err != nil {
		return fmt.Errorf("extract %s: %w", spec.Name, err)
	}
	// fixed layout: without an explicit bin_path, a single top-level folder is flattened away (its name changes per release)
	src := out
	if e.Install.BinPath == "" {
		src = singleTopDir(out)
	}
	dst := stage
	if spec.Into != "" {
		if dst, err = safeJoin(stage, spec.Into); err != nil {
			return err
		}
	}
	if err := os.MkdirAll(dst, 0o755); err != nil {
		return err
	}
	ents, err := os.ReadDir(src)
	if err != nil {
		return err
	}
	for _, de := range ents {
		to := filepath.Join(dst, de.Name())
		if _, err := os.Lstat(to); err == nil {
			if err := os.RemoveAll(to); err != nil {
				return err
			}
		}
		if err := os.Rename(filepath.Join(src, de.Name()), to); err != nil {
			return fmt.Errorf("install %s: %w", spec.Name, err)
		}
	}
	return nil
}

// singleTopDir returns dir's only sub directory when it holds exactly one directory and no other files (besides the install
// marker), e.g. llama.cpp's "llama-b12833/"; otherwise dir.
func singleTopDir(dir string) string {
	ents, err := os.ReadDir(dir)
	if err != nil {
		return dir
	}
	var only string
	for _, de := range ents {
		if de.Name() == ".installed-sha256" {
			continue
		}
		if !de.IsDir() || only != "" {
			return dir
		}
		only = de.Name()
	}
	if only == "" {
		return dir
	}
	return filepath.Join(dir, only)
}

func safeName(s string) string {
	return strings.Map(func(r rune) rune {
		if r == '/' || r == '\\' || r == ':' || r == 0 {
			return '_'
		}
		return r
	}, strings.ReplaceAll(s, "..", "_"))
}

// download streams u to path and returns the lower-case hex sha256 and the number of bytes written.
// With strict, redirects are restricted to GitHub's release hosts; an unexpected redirect fails closed
// instead of installing bytes from another location. Pinned assets keep the historical unrestricted
// redirect behaviour and rely on their manifest sha256.
func (in *Installer) download(ctx context.Context, u, path string, strict bool) (string, int64, error) {
	hc := in.HTTP
	if hc == nil {
		hc = &http.Client{Timeout: 30 * time.Minute}
	}
	if strict {
		hc = safeDownloadClient(hc, u)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return "", 0, err
	}
	resp, err := hc.Do(req)
	if err != nil {
		return "", 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return "", 0, fmt.Errorf("status %d", resp.StatusCode)
	}
	f, err := os.Create(path)
	if err != nil {
		return "", 0, err
	}
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(f, h), resp.Body)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

// DockerImageRef returns the pinned image reference (digest preferred over tag).
func DockerImageRef(e *manifest.Engine) string {
	if e.Install.ImageDigest != "" {
		return e.Install.Image + "@" + e.Install.ImageDigest
	}
	return e.Install.Image + ":" + e.Install.Pin
}

// VenvBinDir is the venv's executable directory for the host OS.
func VenvBinDir(venv string) string {
	if runtime.GOOS == "windows" {
		return filepath.Join(venv, "Scripts")
	}
	return filepath.Join(venv, "bin")
}

// PipInstallCommands returns the commands that create a venv and install the pinned packages.
func PipInstallCommands(e *manifest.Engine, venv string) [][]string {
	py := e.Install.Python
	if py == "" {
		py = "python3"
	}
	vpy := filepath.Join(VenvBinDir(venv), "python")
	if runtime.GOOS == "windows" {
		vpy += ".exe"
	}
	pip := append([]string{vpy, "-m", "pip", "install", "--no-input", "--disable-pip-version-check"}, e.Install.Packages...)
	return [][]string{{py, "-m", "venv", venv}, pip}
}

func (in *Installer) installPip(ctx context.Context, e *manifest.Engine) (*Installed, error) {
	cache, err := in.cacheDir()
	if err != nil {
		return nil, err
	}
	dir := filepath.Join(cache, safeName(e.ID), safeName(e.Install.Pin))
	venv := filepath.Join(dir, "venv")
	marker := filepath.Join(dir, ".installed")
	if _, err := os.Stat(marker); err == nil {
		return &Installed{Engine: e, Dir: VenvBinDir(venv)}, nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	for _, c := range PipInstallCommands(e, venv) {
		if err := in.run(ctx, c[0], c[1:]...); err != nil {
			return nil, err
		}
	}
	if err := os.WriteFile(marker, []byte(strings.Join(e.Install.Packages, "\n")), 0o644); err != nil {
		return nil, err
	}
	return &Installed{Engine: e, Dir: VenvBinDir(venv)}, nil
}
