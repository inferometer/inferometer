package orchestrator

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/manifest"
)

func fixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "github", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

type releaseServerOpts struct {
	releases       []byte
	releasesStatus int
	tagRelease     []byte
	ref            []byte
	checksums      []byte
	assets         map[string][]byte // base name -> body
	redirects      map[string]string // base name -> Location
}

// newReleaseServer serves the recorded GitHub API fixtures and release assets. It never touches the
// network, and counts requests to the "latest releases" endpoint so cache behaviour is observable.
func newReleaseServer(t *testing.T, o releaseServerOpts) (*httptest.Server, *int) {
	t.Helper()
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := r.URL.Path
		switch {
		case p == "/repos/acme/fake/releases":
			hits++
			if o.releasesStatus != 0 {
				http.Error(w, "api down", o.releasesStatus)
				return
			}
			w.Write(o.releases)
		case strings.HasPrefix(p, "/repos/acme/fake/releases/tags/"):
			if o.tagRelease == nil {
				http.NotFound(w, r)
				return
			}
			w.Write(o.tagRelease)
		case strings.HasPrefix(p, "/repos/acme/fake/git/ref/tags/"):
			if o.ref == nil {
				http.NotFound(w, r)
				return
			}
			w.Write(o.ref)
		case strings.HasPrefix(p, "/acme/fake/releases/download/"):
			name := p[strings.LastIndex(p, "/")+1:]
			if loc, ok := o.redirects[name]; ok {
				http.Redirect(w, r, loc, http.StatusFound)
				return
			}
			if b, ok := o.assets[name]; ok {
				w.Write(b)
				return
			}
			http.NotFound(w, r)
		case strings.HasPrefix(p, "/pinned/"):
			name := p[strings.LastIndex(p, "/")+1:]
			if b, ok := o.assets[name]; ok {
				w.Write(b)
				return
			}
			http.NotFound(w, r)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, &hits
}

func fakeEngine(srvURL string) *manifest.Engine {
	return &manifest.Engine{
		ID: "fake", Engine: "fake",
		Install: manifest.Install{
			Kind: manifest.KindGitHubRelease, Repo: "acme/fake", Pin: "b1", Channel: manifest.ChannelLatest,
			Assets: []manifest.Asset{{
				Platform: "linux-amd64", Name: "fake-b1-linux-amd64.zip",
				URL: srvURL + "/pinned/fake-b1-linux-amd64.zip", SHA256: fileSHAFor("fake-b1-linux-amd64.zip"),
			}},
		},
		Launch: "{bin}/server",
	}
}

// fileSHAFor is fileSHA without a *testing.T, for table construction.
func fileSHAFor(name string) string {
	b, err := os.ReadFile(filepath.Join("testdata", "github", name))
	if err != nil {
		panic(err)
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func newTestResolver(srv *httptest.Server) *ReleaseResolver {
	return &ReleaseResolver{HTTP: srv.Client(), APIBase: srv.URL, DownloadBase: srv.URL, Platform: "linux-amd64"}
}

func TestLatestReleaseSelection(t *testing.T) {
	srv, hits := newReleaseServer(t, releaseServerOpts{releases: fixture(t, "releases.json")})
	r := newTestResolver(srv)
	rel, err := r.latestRelease(context.Background(), "acme/fake")
	if err != nil {
		t.Fatal(err)
	}
	if rel.TagName != "b2" {
		t.Fatalf("selected %q, want b2 (newest non-draft, non-prerelease)", rel.TagName)
	}
	if _, err := r.latestRelease(context.Background(), "acme/fake"); err != nil {
		t.Fatal(err)
	}
	if *hits != 1 {
		t.Fatalf("latest resolution was not cached: %d API calls", *hits)
	}
}

func TestMatchAssetPattern(t *testing.T) {
	cases := []struct {
		name, pattern, tag, version, osName, arch, asset string
		want                                             bool
	}{
		{"tag template", "fake-{tag}-{os}-{arch}.zip", "b2", "b2", "linux", "amd64", "fake-b2-linux-amd64.zip", true},
		{"version template", "llamafile-{version}", "v0.10.6", "0.10.6", "linux", "amd64", "llamafile-0.10.6", true},
		{"glob cuda version", "llama-{tag}-bin-ubuntu-cuda-*-x64.tar.gz", "b2", "b2", "linux", "amd64", "llama-b2-bin-ubuntu-cuda-13.0-x64.tar.gz", true},
		{"exact", "ollama-linux-amd64.tar.zst", "v1", "1", "linux", "amd64", "ollama-linux-amd64.tar.zst", true},
		{"regex", `re:^fake-b2-.*\.zip$`, "b2", "b2", "linux", "amd64", "fake-b2-linux-amd64.zip", true},
		{"regex no match", `re:^fake-b1-.*\.zip$`, "b2", "b2", "linux", "amd64", "fake-b2-linux-amd64.zip", false},
		{"wrong os", "fake-{tag}-{os}-{arch}.zip", "b2", "b2", "windows", "amd64", "fake-b2-linux-amd64.zip", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := matchAsset(c.pattern, c.tag, c.version, c.osName, c.arch, c.asset)
			if err != nil {
				t.Fatal(err)
			}
			if got != c.want {
				t.Fatalf("matchAsset(%q, %q) = %v, want %v", c.pattern, c.asset, got, c.want)
			}
		})
	}
}

func TestPlanPatternsAndChecksums(t *testing.T) {
	srv, _ := newReleaseServer(t, releaseServerOpts{
		releases: fixture(t, "releases.json"), checksums: fixture(t, "checksums.txt"),
		ref: fixture(t, "ref_b2.json"),
		assets: map[string][]byte{
			"fake-b2-linux-amd64.zip":        fixture(t, "fake-b2-linux-amd64.zip"),
			"cudart-fake-b2-linux-amd64.zip": fixture(t, "cudart-fake-b2-linux-amd64.zip"),
			"checksums.txt":                  fixture(t, "checksums.txt"),
		},
	})
	e := fakeEngine(srv.URL)
	e.Install.Assets = []manifest.Asset{
		{Platform: "linux-amd64", Name: "fake-b1-linux-amd64.zip", Pattern: "fake-{tag}-{os}-{arch}.zip"},
		{Platform: "linux-amd64", Name: "cudart-fake-b1-linux-amd64.zip", Pattern: "cudart-fake-{tag}-{os}-{arch}.zip"},
	}
	plan, err := newTestResolver(srv).Plan(context.Background(), e, manifest.ChannelLatest, "")
	if err != nil {
		t.Fatal(err)
	}
	if plan.Tag != "b2" || plan.Version != "b2" || plan.Commit != strings.Repeat("a", 40) {
		t.Fatalf("plan = %+v", plan)
	}
	if plan.ReleaseDate != "2026-02-02" {
		t.Fatalf("release date = %q, want the release's published_at date", plan.ReleaseDate)
	}
	if len(plan.Assets) != 2 {
		t.Fatalf("assets = %+v", plan.Assets)
	}
	if plan.Assets[0].Name != "fake-b2-linux-amd64.zip" || plan.Assets[1].Name != "cudart-fake-b2-linux-amd64.zip" {
		t.Fatalf("assets = %+v", plan.Assets)
	}
	if plan.Assets[0].SHA256 != fileSHAFor("fake-b2-linux-amd64.zip") || plan.Assets[1].SHA256 != fileSHAFor("cudart-fake-b2-linux-amd64.zip") {
		t.Fatalf("checksums = %+v", plan.Assets)
	}
	if plan.ChecksumSource != "release-checksums" {
		t.Fatalf("checksum source = %q", plan.ChecksumSource)
	}
	if !strings.HasPrefix(plan.Assets[0].URL, srv.URL+"/acme/fake/releases/download/b2/") {
		t.Fatalf("asset URL = %q", plan.Assets[0].URL)
	}
}

func TestInstallLatestFallbacks(t *testing.T) {
	goodChecksums := fixture(t, "checksums.txt")
	wrongChecksums := bytes.Replace(goodChecksums, []byte("6d26fc55b9cfe339315da68a8c658ed1b3db528b5c6eda33ff569d7efa966c5d"), []byte(strings.Repeat("0", 64)), 1)

	withRenamedAsset := func() []byte {
		var rels []ghRelease
		if err := json.Unmarshal(fixture(t, "releases.json"), &rels); err != nil {
			t.Fatal(err)
		}
		for i := range rels {
			if rels[i].TagName == "b2" {
				rels[i].Assets[0].Name = "fake-b2-new-packaging.zip"
			}
		}
		b, _ := json.Marshal(rels)
		return b
	}
	withWrongSize := func() []byte {
		var rels []ghRelease
		if err := json.Unmarshal(fixture(t, "releases.json"), &rels); err != nil {
			t.Fatal(err)
		}
		for i := range rels {
			if rels[i].TagName == "b2" {
				rels[i].Assets[0].Size = 999
			}
		}
		b, _ := json.Marshal(rels)
		return b
	}

	cases := []struct {
		name         string
		opts         releaseServerOpts
		wantFallback bool
		wantTag      string
		wantDate     string
		wantReason   string
	}{
		{
			name: "latest verified",
			opts: releaseServerOpts{releases: fixture(t, "releases.json"), checksums: goodChecksums,
				ref: fixture(t, "ref_b2.json"),
				assets: map[string][]byte{"fake-b2-linux-amd64.zip": fixture(t, "fake-b2-linux-amd64.zip"),
					"checksums.txt": goodChecksums, "fake-b1-linux-amd64.zip": fixture(t, "fake-b1-linux-amd64.zip")}},
			wantTag: "b2", wantDate: "2026-02-02",
		},
		{
			name: "missing asset",
			opts: releaseServerOpts{releases: withRenamedAsset(), checksums: goodChecksums,
				tagRelease: fixture(t, "release_b1.json"),
				assets:     map[string][]byte{"fake-b1-linux-amd64.zip": fixture(t, "fake-b1-linux-amd64.zip")}},
			wantFallback: true, wantTag: "b1", wantDate: "2026-01-01", wantReason: "no release asset matches",
		},
		{
			name: "api unavailable",
			opts: releaseServerOpts{releasesStatus: http.StatusInternalServerError,
				tagRelease: fixture(t, "release_b1.json"),
				assets:     map[string][]byte{"fake-b1-linux-amd64.zip": fixture(t, "fake-b1-linux-amd64.zip")}},
			wantFallback: true, wantTag: "b1", wantDate: "2026-01-01", wantReason: "status 500",
		},
		{
			name: "checksum mismatch",
			opts: releaseServerOpts{releases: fixture(t, "releases.json"), checksums: wrongChecksums,
				tagRelease: fixture(t, "release_b1.json"),
				assets: map[string][]byte{"fake-b2-linux-amd64.zip": fixture(t, "fake-b2-linux-amd64.zip"),
					"checksums.txt": wrongChecksums, "fake-b1-linux-amd64.zip": fixture(t, "fake-b1-linux-amd64.zip")}},
			wantFallback: true, wantTag: "b1", wantDate: "2026-01-01", wantReason: "sha256 mismatch",
		},
		{
			name: "size mismatch",
			opts: releaseServerOpts{releases: withWrongSize(), checksums: goodChecksums,
				tagRelease: fixture(t, "release_b1.json"),
				assets: map[string][]byte{"fake-b2-linux-amd64.zip": fixture(t, "fake-b2-linux-amd64.zip"),
					"checksums.txt": goodChecksums, "fake-b1-linux-amd64.zip": fixture(t, "fake-b1-linux-amd64.zip")}},
			wantFallback: true, wantTag: "b1", wantDate: "2026-01-01", wantReason: "size mismatch",
		},
		{
			name: "unexpected redirect",
			opts: releaseServerOpts{releases: fixture(t, "releases.json"), checksums: goodChecksums,
				tagRelease: fixture(t, "release_b1.json"),
				redirects:  map[string]string{"fake-b2-linux-amd64.zip": "http://evil.example/fake.zip"},
				assets:     map[string][]byte{"fake-b1-linux-amd64.zip": fixture(t, "fake-b1-linux-amd64.zip")}},
			wantFallback: true, wantTag: "b1", wantDate: "2026-01-01", wantReason: "unexpected redirect",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			srv, _ := newReleaseServer(t, c.opts)
			in := &Installer{CacheDir: t.TempDir(), Platform: "linux-amd64", HTTP: srv.Client(),
				APIBase: srv.URL, DownloadBase: srv.URL, DefaultChannel: manifest.ChannelLatest}
			inst, err := in.Install(context.Background(), fakeEngine(srv.URL))
			if err != nil {
				t.Fatalf("install: %v", err)
			}
			res := in.Resolution("fake")
			if res == nil {
				t.Fatal("no resolution recorded")
			}
			if res.Fallback != c.wantFallback {
				t.Fatalf("fallback = %v, want %v (%s)", res.Fallback, c.wantFallback, res.FallbackReason)
			}
			if res.Tag != c.wantTag || inst.Release.Tag != c.wantTag {
				t.Fatalf("tag = %q / %q, want %q", res.Tag, inst.Release.Tag, c.wantTag)
			}
			if res.ReleaseDate != c.wantDate {
				t.Fatalf("release date = %q, want %q", res.ReleaseDate, c.wantDate)
			}
			if c.wantReason != "" && !strings.Contains(res.FallbackReason, c.wantReason) {
				t.Fatalf("fallback reason = %q, want %q", res.FallbackReason, c.wantReason)
			}
			if !strings.Contains(inst.Dir, filepath.Join("fake", c.wantTag)) {
				t.Fatalf("installed dir = %q, want tag %q", inst.Dir, c.wantTag)
			}
			if c.wantFallback && res.Channel != manifest.ChannelLatest {
				t.Fatalf("fallback channel = %q, want latest", res.Channel)
			}
		})
	}
}

func TestInstallerCachesReleaseResolutionPerRun(t *testing.T) {
	srv, hits := newReleaseServer(t, releaseServerOpts{
		releases: fixture(t, "releases.json"), checksums: fixture(t, "checksums.txt"),
		ref: fixture(t, "ref_b2.json"),
		assets: map[string][]byte{"fake-b2-linux-amd64.zip": fixture(t, "fake-b2-linux-amd64.zip"),
			"checksums.txt": fixture(t, "checksums.txt"), "fake-b1-linux-amd64.zip": fixture(t, "fake-b1-linux-amd64.zip")},
	})
	in := &Installer{CacheDir: t.TempDir(), Platform: "linux-amd64", HTTP: srv.Client(),
		APIBase: srv.URL, DownloadBase: srv.URL, DefaultChannel: manifest.ChannelLatest}
	e1 := fakeEngine(srv.URL)
	e2 := fakeEngine(srv.URL)
	e2.ID = "fake2"
	for _, e := range []*manifest.Engine{e1, e2} {
		if _, err := in.Install(context.Background(), e); err != nil {
			t.Fatal(err)
		}
	}
	if *hits != 1 {
		t.Fatalf("release resolution was not shared across engines: %d API calls", *hits)
	}
}

func TestPinnedChannelUnchanged(t *testing.T) {
	srv, hits := newReleaseServer(t, releaseServerOpts{
		assets: map[string][]byte{"fake-b1-linux-amd64.zip": fixture(t, "fake-b1-linux-amd64.zip")},
	})
	in := &Installer{CacheDir: t.TempDir(), Platform: "linux-amd64", HTTP: srv.Client(),
		APIBase: srv.URL, DownloadBase: srv.URL, Channel: manifest.ChannelPinned, DefaultChannel: manifest.ChannelLatest}
	e := fakeEngine(srv.URL) // manifest says latest; the explicit pinned override must win
	inst, err := in.Install(context.Background(), e)
	if err != nil {
		t.Fatal(err)
	}
	if *hits != 0 {
		t.Fatalf("pinned install hit the releases API %d times", *hits)
	}
	res := in.Resolution("fake")
	if res == nil || res.Channel != manifest.ChannelPinned || res.Fallback || res.Tag != "b1" {
		t.Fatalf("resolution = %+v", res)
	}
	if res.ReleaseDate != "" {
		t.Fatalf("a pure pinned install has no resolved release date, got %q", res.ReleaseDate)
	}
	if res.ChecksumSource != "manifest-pin" {
		t.Fatalf("checksum source = %q", res.ChecksumSource)
	}
	if !strings.Contains(inst.Dir, filepath.Join("fake", "b1")) {
		t.Fatalf("dir = %q", inst.Dir)
	}
}

func TestEngineRefResolvesExactTag(t *testing.T) {
	srv, hits := newReleaseServer(t, releaseServerOpts{
		tagRelease: fixture(t, "release_b2.json"), checksums: fixture(t, "checksums.txt"),
		ref: fixture(t, "ref_b2.json"),
		assets: map[string][]byte{"fake-b2-linux-amd64.zip": fixture(t, "fake-b2-linux-amd64.zip"),
			"checksums.txt": fixture(t, "checksums.txt")},
	})
	in := &Installer{CacheDir: t.TempDir(), Platform: "linux-amd64", HTTP: srv.Client(),
		APIBase: srv.URL, DownloadBase: srv.URL, Ref: "b2", DefaultChannel: manifest.ChannelLatest}
	inst, err := in.Install(context.Background(), fakeEngine(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	res := in.Resolution("fake")
	if res == nil || res.Ref != "b2" || res.Tag != "b2" || res.Fallback {
		t.Fatalf("resolution = %+v", res)
	}
	if res.ReleaseDate != "2026-02-02" {
		t.Fatalf("release date = %q, want 2026-02-02", res.ReleaseDate)
	}
	if *hits != 0 {
		t.Fatalf("engine-ref should use the tag endpoint, not the latest list (%d calls)", *hits)
	}
	if !strings.Contains(inst.Dir, filepath.Join("fake", "b2")) {
		t.Fatalf("dir = %q", inst.Dir)
	}
}

func TestEngineRefFailureDoesNotFallBack(t *testing.T) {
	srv, _ := newReleaseServer(t, releaseServerOpts{
		assets: map[string][]byte{"fake-b1-linux-amd64.zip": fixture(t, "fake-b1-linux-amd64.zip")},
	})
	in := &Installer{CacheDir: t.TempDir(), Platform: "linux-amd64", HTTP: srv.Client(),
		APIBase: srv.URL, DownloadBase: srv.URL, Ref: "missing", DefaultChannel: manifest.ChannelLatest}
	if _, err := in.Install(context.Background(), fakeEngine(srv.URL)); err == nil {
		t.Fatal("an explicit ref that cannot be resolved must fail, not fall back")
	}
	res := in.Resolution("fake")
	if res == nil || res.Fallback || !strings.Contains(res.Error, "404") {
		t.Fatalf("resolution = %+v", res)
	}
}

func TestAssetPatternAmbiguousFailsClosed(t *testing.T) {
	rel := &ghRelease{TagName: "b2", Assets: []ghAsset{{Name: "fake-b2-a.zip"}, {Name: "fake-b2-b.zip"}}}
	if _, err := matchReleaseAsset(rel, "fake-{tag}-*.zip", "b2", "b2", "linux", "amd64"); err == nil {
		t.Fatal("ambiguous pattern accepted")
	}
}

func TestApplyReleaseVersion(t *testing.T) {
	// The run-document wiring lives in cmd/inferometer; this package only exposes the resolution type.
	// Keep the type's version-override rule explicit here so it cannot regress silently.
	if (&ReleaseResolution{Channel: manifest.ChannelPinned}).OverridesVersion() {
		t.Fatal("a pure pinned install must not override the engine's probed version")
	}
	if !(&ReleaseResolution{Channel: manifest.ChannelLatest}).OverridesVersion() {
		t.Fatal("latest must record the resolved version")
	}
	if !(&ReleaseResolution{Channel: manifest.ChannelPinned, Ref: "b2"}).OverridesVersion() {
		t.Fatal("an explicit ref must record the resolved version")
	}
	if !(&ReleaseResolution{Channel: manifest.ChannelLatest, Fallback: true}).OverridesVersion() {
		t.Fatal("a fallback must record the version actually installed")
	}
}

func ExampleReleaseResolver() {
	fmt.Println("engine channel latest resolves a GitHub release at install time")
	// Output: engine channel latest resolves a GitHub release at install time
}

// GitHub's rate-limit body names the caller's public IP address. It must not reach the recorded reason.
func TestFallbackReasonNeverContainsTheResponseBody(t *testing.T) {
	for _, c := range []struct {
		status    int
		remaining string
		want      string
	}{
		{http.StatusForbidden, "0", "github rate limited (403)"},
		{http.StatusTooManyRequests, "", "github rate limited (429)"},
		{http.StatusForbidden, "", "github returned status 403"},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if c.remaining != "" {
				w.Header().Set("X-RateLimit-Remaining", c.remaining)
			}
			w.WriteHeader(c.status)
			fmt.Fprint(w, `{"message":"API rate limit exceeded for 203.0.113.7. (But here's the good news"}`)
		}))
		in := &Installer{CacheDir: t.TempDir(), Platform: "linux-amd64", HTTP: srv.Client(), APIBase: srv.URL, DownloadBase: srv.URL, DefaultChannel: manifest.ChannelLatest}
		_, _ = in.Install(context.Background(), fakeEngine(srv.URL))
		srv.Close()
		res := in.Resolution("fake")
		if res == nil {
			t.Fatal("no resolution recorded")
		}
		for _, s := range []string{res.FallbackReason, res.Error} {
			if strings.Contains(s, "203.0.113") || strings.Contains(s, "good news") {
				t.Errorf("status %d: the response body was recorded: %q", c.status, s)
			}
		}
		if !strings.Contains(res.FallbackReason, c.want) {
			t.Errorf("status %d: reason %q lacks %q", c.status, res.FallbackReason, c.want)
		}
	}
}
