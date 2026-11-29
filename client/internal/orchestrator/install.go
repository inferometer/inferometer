// Package orchestrator implements comparative mode's engine handling: install, launch, readiness,
// stop, failure classification and eligibility (BENCHMARK_SPEC §11, ARCHITECTURE §4.2/§6).
package orchestrator

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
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
)

// Installed describes an engine ready to launch.
type Installed struct {
	Engine *manifest.Engine
	Dir    string // {bin}: directory holding the engine files (venv bin dir for pip_venv)
	Exe    string // kind=system: user-provided binary
	Image  string // kind=docker: pinned image reference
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

func (in *Installer) installRelease(ctx context.Context, e *manifest.Engine) (*Installed, error) {
	// every asset pinned to this platform is installed (in order); an asset without platform is only the fallback
	plat := in.platform()
	var assets []*manifest.Asset
	for i := range e.Install.Assets {
		if a := &e.Install.Assets[i]; a.Platform == plat {
			assets = append(assets, a)
		}
	}
	if len(assets) == 0 {
		for i := range e.Install.Assets {
			if a := &e.Install.Assets[i]; a.Platform == "" {
				assets = append(assets, a)
				break
			}
		}
	}
	if len(assets) == 0 {
		return nil, fmt.Errorf("engine %s: no release asset for %s", e.ID, plat)
	}
	cache, err := in.cacheDir()
	if err != nil {
		return nil, err
	}
	wants := make([]string, len(assets))
	for i, a := range assets {
		wants[i] = strings.ToLower(a.SHA256)
	}
	want := strings.Join(wants, ",")
	dir := filepath.Join(cache, safeName(e.ID), safeName(e.Install.Pin))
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
		return &Installed{Engine: e, Dir: bin}, nil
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
	for i, asset := range assets {
		if err := in.fetchAsset(ctx, e, asset, wants[i], filepath.Join(tmp, fmt.Sprintf("a%d", i)), stage); err != nil {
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
	return &Installed{Engine: e, Dir: bin}, nil
}

// fetchAsset downloads one asset into work, checks its sha256 pin and extracts it into stage (or stage/Into). Unless the
// manifest sets bin_path, the archive's single top-level folder is dropped so every engine has the same fixed layout.
func (in *Installer) fetchAsset(ctx context.Context, e *manifest.Engine, asset *manifest.Asset, want, work, stage string) error {
	if err := os.MkdirAll(work, 0o755); err != nil {
		return err
	}
	u := asset.URL
	if u == "" {
		u = fmt.Sprintf("https://github.com/%s/releases/download/%s/%s", e.Install.Repo, e.Install.Pin, asset.Name)
	}
	archive := filepath.Join(work, "asset")
	got, err := in.download(ctx, u, archive)
	if err != nil {
		return fmt.Errorf("download %s: %w", asset.Name, err)
	}
	if got != want {
		return fmt.Errorf("sha256 mismatch for %s: manifest pins %s, downloaded %s", asset.Name, want, got)
	}
	out := filepath.Join(work, "out")
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	switch n := strings.ToLower(asset.Name); {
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
			err = x.writeFile(filepath.Join(out, filepath.Base(asset.Name)), 0o755, f)
			f.Close()
		}
	}
	if err != nil {
		return fmt.Errorf("extract %s: %w", asset.Name, err)
	}
	// fixed layout: without an explicit bin_path, a single top-level folder is flattened away (its name changes per release)
	src := out
	if e.Install.BinPath == "" {
		src = singleTopDir(out)
	}
	dst := stage
	if asset.Into != "" {
		if dst, err = safeJoin(stage, asset.Into); err != nil {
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
			return fmt.Errorf("install %s: %w", asset.Name, err)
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

// download streams u to path and returns the lower-case hex sha256.
func (in *Installer) download(ctx context.Context, u, path string) (string, error) {
	hc := in.HTTP
	if hc == nil {
		hc = &http.Client{Timeout: 30 * time.Minute}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return "", err
	}
	resp, err := hc.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return "", fmt.Errorf("status %d", resp.StatusCode)
	}
	f, err := os.Create(path)
	if err != nil {
		return "", err
	}
	h := sha256.New()
	_, err = io.Copy(io.MultiWriter(f, h), resp.Body)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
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
