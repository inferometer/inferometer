package refpack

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
	"regexp"
	"runtime"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/orchestrator"
)

// UVAsset is one pinned uv download (a tar.gz / zip from github.com/astral-sh/uv releases).
type UVAsset struct {
	Platform string `json:"platform"` // linux-amd64, darwin-arm64, windows-amd64 ...
	URL      string `json:"url"`
	SHA256   string `json:"sha256"`
	Archive  string `json:"archive"` // "tar.gz" | "zip"
}

// UVSpec pins the uv release. Every DefaultUV asset carries the digest published in the uv release's own
// `.sha256` file; EnsureUV refuses an unpinned download. Update the digests together with Version.
type UVSpec struct {
	Version string    `json:"version"`
	Assets  []UVAsset `json:"assets"`
}

// DefaultUV is the built-in pin set (uv 0.5.11 release checksums).
var DefaultUV = UVSpec{Version: "0.5.11", Assets: []UVAsset{
	{Platform: "linux-amd64", Archive: "tar.gz", SHA256: "14411de26cdea5f5139fafaf2b675b1c633e744dd49c6d6a9fc8817ec065158b", URL: "https://github.com/astral-sh/uv/releases/download/0.5.11/uv-x86_64-unknown-linux-gnu.tar.gz"},
	{Platform: "linux-arm64", Archive: "tar.gz", SHA256: "055c329c38a93c01d378349d51cb4d521d1998c8a79355ddc00f863ce451942f", URL: "https://github.com/astral-sh/uv/releases/download/0.5.11/uv-aarch64-unknown-linux-gnu.tar.gz"},
	{Platform: "darwin-arm64", Archive: "tar.gz", SHA256: "695f3640d5b1a4e28de7e36e3a2e14072852dcc6c70bf9e4deec6ada00d516b4", URL: "https://github.com/astral-sh/uv/releases/download/0.5.11/uv-aarch64-apple-darwin.tar.gz"},
	{Platform: "darwin-amd64", Archive: "tar.gz", SHA256: "7e23d1d892c23f9e74245c4fd3d3e246438ce9b34460f85eee61f784de137b0b", URL: "https://github.com/astral-sh/uv/releases/download/0.5.11/uv-x86_64-apple-darwin.tar.gz"},
	{Platform: "windows-amd64", Archive: "zip", SHA256: "3e8203e6434b45427f20824419f8d8d53f970a76d94ccdcad07f8498fa01a9d0", URL: "https://github.com/astral-sh/uv/releases/download/0.5.11/uv-x86_64-pc-windows-msvc.zip"},
}}

// EnsureUV returns the path of a verified uv binary in cacheDir, downloading it when needed.
// overrideSHA, when set, replaces the pinned digest of the platform asset.
func EnsureUV(ctx context.Context, spec UVSpec, cacheDir, platform, overrideSHA string, hc *http.Client) (string, error) {
	if platform == "" {
		platform = orchestrator.Platform()
	}
	var a *UVAsset
	for i := range spec.Assets {
		if spec.Assets[i].Platform == platform {
			a = &spec.Assets[i]
		}
	}
	if a == nil {
		return "", fmt.Errorf("no pinned uv build for %s", platform)
	}
	want := strings.ToLower(a.SHA256)
	if overrideSHA != "" {
		want = strings.ToLower(overrideSHA)
	}
	if want == "" {
		return "", fmt.Errorf("uv %s for %s has no pinned sha256 in this build; pass --uv-sha256 <digest from the release checksums> or --uv-bin /path/to/uv", spec.Version, platform)
	}
	dir := filepath.Join(cacheDir, "uv", spec.Version+"-"+platform)
	exe := filepath.Join(dir, "uv")
	if strings.HasPrefix(platform, "windows") {
		exe += ".exe"
	}
	if b, err := os.ReadFile(filepath.Join(dir, ".sha256")); err == nil && strings.TrimSpace(string(b)) == want {
		if _, err := os.Stat(exe); err == nil {
			return exe, nil
		}
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	if hc == nil {
		hc = &http.Client{Timeout: 10 * time.Minute}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.URL, nil)
	if err != nil {
		return "", err
	}
	resp, err := hc.Do(req)
	if err != nil {
		return "", fmt.Errorf("download uv: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return "", fmt.Errorf("download uv: HTTP %d", resp.StatusCode)
	}
	arch := filepath.Join(dir, "download")
	f, err := os.Create(arch)
	if err != nil {
		return "", err
	}
	h := sha256.New()
	_, err = io.Copy(io.MultiWriter(f, h), io.LimitReader(resp.Body, 200<<20))
	f.Close()
	if err != nil {
		return "", err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != want {
		os.Remove(arch)
		return "", fmt.Errorf("uv sha256 mismatch: pinned %s, downloaded %s", want, got)
	}
	stage := filepath.Join(dir, "x")
	_ = os.RemoveAll(stage)
	if a.Archive == "zip" {
		err = orchestrator.ExtractZip(arch, stage)
	} else {
		err = orchestrator.ExtractTarGz(arch, stage)
	}
	if err != nil {
		return "", fmt.Errorf("extract uv: %w", err)
	}
	found := ""
	_ = filepath.Walk(stage, func(p string, fi os.FileInfo, err error) error {
		if err == nil && !fi.IsDir() && (fi.Name() == "uv" || fi.Name() == "uv.exe") {
			found = p
		}
		return nil
	})
	if found == "" {
		return "", errors.New("uv binary not found in archive")
	}
	if err := os.Rename(found, exe); err != nil {
		return "", err
	}
	_ = os.Chmod(exe, 0o755)
	_ = os.RemoveAll(stage)
	_ = os.Remove(arch)
	return exe, os.WriteFile(filepath.Join(dir, ".sha256"), []byte(want+"\n"), 0o644)
}

// PinnedDeps are the Python packages the base-pack builder runs with (exact versions: builds must be
// reproducible, FORMAT.md "Generation").
var PinnedDeps = []string{"torch==2.5.1", "transformers==4.46.3", "accelerate==1.1.1", "numpy==1.26.4", "zstandard==0.23.0", "huggingface_hub==0.26.5"}

// TorchCPUIndex is added as an extra index so the CPU torch wheel is used on the CPU path.
const TorchCPUIndex = "https://download.pytorch.org/whl/cpu"

// BaseBuild describes one `python -m refpacks build` invocation.
type BaseBuild struct {
	UV         string
	Source     string // refpacks package: local directory or wheel URL (configurable)
	Model      string // local HF directory (repo ids are resolved to a snapshot dir first)
	Revision   string
	Slug       string
	Out        string
	Device     string // cpu | cuda
	Dtype      string // float32 | bfloat16
	Threads    int
	OffloadDir string
	NoChat     bool     // skip the optional chat-template reference pass
	Deps       []string // default PinnedDeps
}

func (b BaseBuild) withArgs() []string {
	deps := b.Deps
	if deps == nil {
		deps = PinnedDeps
	}
	// A local checkout is installed editable: uv otherwise caches the wheel by name+version and silently
	// keeps running an older build after the source changes (observed with a patched offload budget).
	req := "--with"
	if fi, err := os.Stat(b.Source); err == nil && fi.IsDir() {
		req = "--with-editable"
	}
	a := []string{"run", "--no-project", req, b.Source}
	for _, d := range deps {
		a = append(a, "--with", d)
	}
	if b.Device != "cuda" {
		a = append(a, "--extra-index-url", TorchCPUIndex)
	}
	return a
}

// Command returns the uv argv (including argv[0]) that builds a base pack.
func (b BaseBuild) Command() []string {
	a := append([]string{b.UV}, b.withArgs()...)
	a = append(a, "python", "-m", "refpacks", "build", "--model", b.Model, "--slug", b.Slug, "--out", b.Out,
		"--device", b.Device, "--dtype", b.Dtype, "--threads", fmt.Sprint(b.Threads))
	if b.Revision != "" {
		a = append(a, "--revision", b.Revision)
	}
	if b.OffloadDir != "" {
		a = append(a, "--offload-dir", b.OffloadDir)
	}
	if b.NoChat {
		a = append(a, "--no-chat")
	}
	return a
}

// SnapshotCommand returns the uv argv that downloads a HF repo snapshot and prints its directory.
func (b BaseBuild) SnapshotCommand(repo string) []string {
	a := append([]string{b.UV}, b.withArgs()...)
	code := "import sys\nfrom huggingface_hub import snapshot_download\nprint(snapshot_download(sys.argv[1], revision=(sys.argv[2] or None), allow_patterns=['*.safetensors','*.json','*.txt','*.model','*.tiktoken']))"
	return append(a, "python", "-c", code, repo, b.Revision)
}

// Run executes argv, streaming output to w; returns the captured stdout tail when capture is true.
func Run(ctx context.Context, argv []string, w io.Writer, capture bool) (string, error) {
	cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
	var out strings.Builder
	if capture {
		cmd.Stdout = &out
	} else {
		cmd.Stdout = w
	}
	cmd.Stderr = w
	err := cmd.Run()
	return strings.TrimSpace(out.String()), err
}

var hex40 = regexp.MustCompile(`(?:^|[/\\])snapshots[/\\]([0-9a-f]{40})(?:[/\\]|$)`)

// RevisionFromPath extracts the commit sha from a HF cache snapshot path.
func RevisionFromPath(p string) string {
	if m := hex40.FindStringSubmatch(p); m != nil {
		return m[1]
	}
	return ""
}

// DefaultSource finds the local refpacks package:
//   - $INFEROMETER_REFPACKS_SRC;
//   - <binary dir>/refpacks or <binary dir>/../refpacks (the repo's bin/ layout), also following a
//     symlinked executable;
//   - the source tree of a `go run` / `go install` build, from the compiled-in source path;
//   - a repository checkout in the current directory, but only when it actually looks like one (a
//     go.work or .git next to refpacks/pyproject.toml), so a refpack build cannot run an arbitrary
//     ./refpacks found by cd.
func DefaultSource() string {
	if s := os.Getenv("INFEROMETER_REFPACKS_SRC"); s != "" {
		return s
	}
	if exe, err := os.Executable(); err == nil {
		paths := []string{exe}
		if resolved, err := filepath.EvalSymlinks(exe); err == nil && resolved != exe {
			paths = append(paths, resolved)
		}
		for _, p := range paths {
			dir := filepath.Dir(p)
			for _, c := range []string{filepath.Join(dir, "refpacks"), filepath.Join(dir, "..", "refpacks")} {
				if d := refpacksDir(c); d != "" {
					return d
				}
			}
		}
	}
	// A `go run` binary lives in a temporary build directory; runtime.Caller points at the package source on
	// this machine. A -trimpath build returns a module-relative path: never resolve that against the current
	// directory, or any ./refpacks would be selected and executed.
	if _, file, _, ok := runtime.Caller(0); ok {
		if d := sourceFromCaller(file); d != "" {
			return d
		}
	}
	if wd, err := os.Getwd(); err == nil {
		if isRepoCheckout(wd) {
			if d := refpacksDir(filepath.Join(wd, "refpacks")); d != "" {
				return d
			}
		}
	}
	return ""
}

// refpacksDir returns the absolute path of a refpacks package directory, or "".
func refpacksDir(dir string) string {
	if fi, err := os.Stat(filepath.Join(dir, "pyproject.toml")); err != nil || fi.IsDir() {
		return ""
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return ""
	}
	return abs
}

// sourceFromCaller resolves the refpacks package from a runtime.Caller file name. Only an absolute source
// path is trustworthy: -trimpath builds return a module-relative path, which must never be resolved against
// the current working directory.
func sourceFromCaller(file string) string {
	if !filepath.IsAbs(file) {
		return ""
	}
	root := findUp(filepath.Dir(file), func(dir string) bool { return refpacksDir(filepath.Join(dir, "refpacks")) != "" })
	if root == "" {
		return ""
	}
	return refpacksDir(filepath.Join(root, "refpacks"))
}

// findUp walks from start towards the filesystem root and returns the first directory matching ok. It stops at
// the first repository root, so a source-tree lookup cannot climb past the checkout into a user's $HOME and
// pick up an unrelated ./refpacks.
func findUp(start string, ok func(string) bool) string {
	for d := start; ; {
		if ok(d) {
			return d
		}
		if isRepoCheckout(d) {
			return ""
		}
		parent := filepath.Dir(d)
		if parent == d {
			return ""
		}
		d = parent
	}
}

// isRepoCheckout reports whether dir is the repository root (rather than any directory that happens to
// contain a refpacks folder).
func isRepoCheckout(dir string) bool {
	for _, marker := range []string{"go.work", ".git"} {
		if _, err := os.Stat(filepath.Join(dir, marker)); err == nil {
			return true
		}
	}
	return false
}
