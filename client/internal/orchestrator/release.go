package orchestrator

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/manifest"
)

// ReleaseResolver resolves an engine release through the GitHub releases API and turns it into a
// verified install plan. It is deliberately separate from the signed manifest: the manifest defines
// install kind, asset naming and launch flags; the channel decides which release is installed.
type ReleaseResolver struct {
	HTTP         *http.Client
	APIBase      string // default https://api.github.com
	DownloadBase string // default https://github.com
	Token        string // default $GITHUB_TOKEN
	Platform     string // default runtime.GOOS-runtime.GOARCH

	latest    map[string]*ghRelease
	tags      map[string]*ghRelease
	checksums map[string]map[string]string
	commits   map[string]string
}

// ReleasePlan is a resolved, verified install plan.
type ReleasePlan struct {
	Channel        string
	Ref            string // explicit --engine-release, if any
	Repo           string
	Tag            string
	Version        string // tag without a leading "v"
	Commit         string // release tag commit when the API could resolve it
	ReleaseDate    string // release publication date (RFC3339 date, YYYY-MM-DD); empty when unknown
	Assets         []ResolvedAsset
	ChecksumSource string // release-checksums | api-digest | api-size
}

// ResolvedAsset is one release asset selected by the manifest's pattern.
type ResolvedAsset struct {
	Name   string
	URL    string
	SHA256 string // empty when only the API size was available
	Size   int64
	Into   string
	// StrictRedirect restricts redirects to GitHub's release hosts. It is on for latest/ref assets
	// (whose expected hash comes from the same release) and off for manifest-pinned assets, which
	// keep their historical download behaviour and are protected by their sha256 pin.
	StrictRedirect bool
}

// ReleaseResolution is what the installer records for the run document: which channel was used,
// which release was resolved, and whether it had to fall back to the manifest pin.
type ReleaseResolution struct {
	Channel        string `json:"channel"`
	Ref            string `json:"ref,omitempty"`
	Repo           string `json:"repo,omitempty"`
	Tag            string `json:"tag,omitempty"`
	Version        string `json:"version,omitempty"`
	Commit         string `json:"commit,omitempty"`
	ReleaseDate    string `json:"release_date,omitempty"`
	ChecksumSource string `json:"checksum_source,omitempty"`
	Fallback       bool   `json:"fallback,omitempty"`
	FallbackReason string `json:"fallback_reason,omitempty"`
	Error          string `json:"error,omitempty"`
}

// OverridesVersion reports whether the resolved release should replace engine.version in the run.
// A pure pinned install keeps today's behaviour (the engine's own probe reports its version).
func (r *ReleaseResolution) OverridesVersion() bool {
	return r != nil && (r.Channel == manifest.ChannelLatest || r.Ref != "" || r.Fallback)
}

type ghRelease struct {
	TagName         string    `json:"tag_name"`
	TargetCommitish string    `json:"target_commitish"`
	Draft           bool      `json:"draft"`
	Prerelease      bool      `json:"prerelease"`
	CreatedAt       time.Time `json:"created_at"`
	PublishedAt     time.Time `json:"published_at"`
	Assets          []ghAsset `json:"assets"`
}

type ghAsset struct {
	Name               string `json:"name"`
	Size               int64  `json:"size"`
	BrowserDownloadURL string `json:"browser_download_url"`
	Digest             string `json:"digest"`
}

type ghRef struct {
	Object struct {
		SHA  string `json:"sha"`
		Type string `json:"type"`
	} `json:"object"`
}

type ghTag struct {
	Object struct {
		SHA  string `json:"sha"`
		Type string `json:"type"`
	} `json:"object"`
}

func (r *ReleaseResolver) apiBase() string {
	if r.APIBase != "" {
		return strings.TrimRight(r.APIBase, "/")
	}
	return "https://api.github.com"
}

func (r *ReleaseResolver) downloadBase() string {
	if r.DownloadBase != "" {
		return strings.TrimRight(r.DownloadBase, "/")
	}
	return "https://github.com"
}

func (r *ReleaseResolver) token() string {
	if r.Token != "" {
		return r.Token
	}
	return strings.TrimSpace(os.Getenv("GITHUB_TOKEN"))
}

func (r *ReleaseResolver) platform() string {
	if r.Platform != "" {
		return r.Platform
	}
	return Platform()
}

func (r *ReleaseResolver) osArch() (string, string) {
	os, arch, ok := strings.Cut(r.platform(), "-")
	if !ok {
		return runtime.GOOS, runtime.GOARCH
	}
	return os, arch
}

func (r *ReleaseResolver) client() *http.Client {
	if r.HTTP != nil {
		return r.HTTP
	}
	return &http.Client{Timeout: 60 * time.Second}
}

func (r *ReleaseResolver) downloadClient() *http.Client {
	return safeDownloadClient(r.client(), r.downloadBase())
}

// safeDownloadClient follows only redirects to hosts a GitHub release download is expected to use:
// the download base itself (github.com), its API host, and GitHub's object storage. Anything else
// fails closed instead of installing bytes from an unexpected location.
func safeDownloadClient(base *http.Client, downloadBase string) *http.Client {
	c := *base
	allowed := map[string]bool{
		"github.com":                            true,
		"api.github.com":                        true,
		"objects.githubusercontent.com":         true,
		"release-assets.githubusercontent.com":  true,
		"github-releases.githubusercontent.com": true,
		"codeload.github.com":                   true,
	}
	if u, err := url.Parse(downloadBase); err == nil && u.Hostname() != "" {
		allowed[u.Hostname()] = true
	}
	c.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) >= 10 {
			return errors.New("too many redirects")
		}
		h := req.URL.Hostname()
		if !allowed[h] {
			return fmt.Errorf("unexpected redirect to %s", req.URL.Host)
		}
		if req.URL.Scheme != "https" && !(req.URL.Scheme == "http" && isLoopbackHost(h)) {
			return fmt.Errorf("unexpected redirect scheme %q", req.URL.Scheme)
		}
		return nil
	}
	return &c
}

func isLoopbackHost(h string) bool {
	return h == "localhost" || h == "127.0.0.1" || h == "::1" || strings.HasPrefix(h, "127.")
}

func (r *ReleaseResolver) apiGet(ctx context.Context, p string, v any) error {
	u := r.apiBase() + p
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("X-GitHub-Api-Version", "2022-11-28")
	req.Header.Set("User-Agent", "inferometer")
	if t := r.token(); t != "" {
		req.Header.Set("Authorization", "Bearer "+t)
	}
	resp, err := r.client().Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s: %s", u, githubStatus(resp))
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("GET %s: %w", u, err)
	}
	return nil
}

// githubStatus describes a failed API response with fixed text. The response body must never be used: GitHub's
// rate-limit message contains the caller's public IP address, and this error is stored in the run.
func githubStatus(resp *http.Response) string {
	if resp.StatusCode == http.StatusTooManyRequests ||
		resp.StatusCode == http.StatusForbidden && (resp.Header.Get("X-RateLimit-Remaining") == "0" || resp.Header.Get("Retry-After") != "") {
		return fmt.Sprintf("github rate limited (%d)", resp.StatusCode)
	}
	return fmt.Sprintf("github returned status %d", resp.StatusCode)
}

// latestRelease returns the newest non-prerelease, non-draft release. Results are cached per repo
// so one compare session resolves each engine repository once.
func (r *ReleaseResolver) latestRelease(ctx context.Context, repo string) (*ghRelease, error) {
	if r.latest == nil {
		r.latest = map[string]*ghRelease{}
	}
	if rel, ok := r.latest[repo]; ok {
		return rel, nil
	}
	var list []ghRelease
	if err := r.apiGet(ctx, "/repos/"+repo+"/releases?per_page=100", &list); err != nil {
		return nil, err
	}
	var best *ghRelease
	for i := range list {
		rel := &list[i]
		if rel.Draft || rel.Prerelease {
			continue
		}
		if best == nil || releaseTime(rel).After(releaseTime(best)) {
			best = rel
		}
	}
	if best == nil {
		return nil, fmt.Errorf("%s has no non-prerelease, non-draft release", repo)
	}
	r.latest[repo] = best
	return best, nil
}

// tagRelease returns one explicit release (--engine-release). A prerelease is allowed because the user
// asked for it by name; a draft is not, because its assets are not downloadable.
func (r *ReleaseResolver) tagRelease(ctx context.Context, repo, tag string) (*ghRelease, error) {
	if tag == "" {
		return nil, errors.New("empty engine ref")
	}
	if r.tags == nil {
		r.tags = map[string]*ghRelease{}
	}
	key := repo + "@" + tag
	if rel, ok := r.tags[key]; ok {
		return rel, nil
	}
	var rel ghRelease
	if err := r.apiGet(ctx, "/repos/"+repo+"/releases/tags/"+url.PathEscape(tag), &rel); err != nil {
		return nil, err
	}
	if rel.Draft {
		return nil, fmt.Errorf("%s release %s is a draft", repo, tag)
	}
	r.tags[key] = &rel
	return &rel, nil
}

func releaseTime(r *ghRelease) time.Time {
	if !r.PublishedAt.IsZero() {
		return r.PublishedAt
	}
	return r.CreatedAt
}

// releaseDateString is a release's publication date as an RFC3339 date (YYYY-MM-DD). GitHub's
// published_at is preferred; a release that only has created_at falls back to that. Empty when the
// release carries no timestamp.
func releaseDateString(r *ghRelease) string {
	if r == nil {
		return ""
	}
	t := releaseTime(r)
	if t.IsZero() {
		return ""
	}
	return t.UTC().Format("2006-01-02")
}

func normalizeVersion(tag string) string {
	if len(tag) > 1 && (tag[0] == 'v' || tag[0] == 'V') && tag[1] >= '0' && tag[1] <= '9' {
		return tag[1:]
	}
	return tag
}

// Plan resolves a release and selects the assets matching the manifest's platform and patterns.
func (r *ReleaseResolver) Plan(ctx context.Context, e *manifest.Engine, channel, ref string) (*ReleasePlan, error) {
	repo := e.Install.Repo
	if repo == "" {
		return nil, fmt.Errorf("engine %s: github_release needs a repo", e.ID)
	}
	var rel *ghRelease
	var err error
	switch {
	case ref != "":
		rel, err = r.tagRelease(ctx, repo, ref)
	case channel == manifest.ChannelLatest:
		rel, err = r.latestRelease(ctx, repo)
	default:
		return nil, fmt.Errorf("engine %s: channel %q has no resolvable release", e.ID, channel)
	}
	if err != nil {
		return nil, err
	}
	assets := platformAssets(e, r.platform())
	if len(assets) == 0 {
		return nil, fmt.Errorf("engine %s: no manifest asset for %s", e.ID, r.platform())
	}
	version := normalizeVersion(rel.TagName)
	checksums := r.checksumMap(ctx, repo, rel)
	osName, arch := r.osArch()
	var specs []ResolvedAsset
	sources := map[string]bool{}
	for _, a := range assets {
		pattern := assetPattern(e, a)
		ra, err := matchReleaseAsset(rel, pattern, rel.TagName, version, osName, arch)
		if err != nil {
			return nil, fmt.Errorf("engine %s: asset %s: %w", e.ID, a.Name, err)
		}
		sha := checksums[ra.Name]
		src := ""
		switch {
		case sha != "":
			src = "release-checksums"
		default:
			if d := digestSHA(ra.Digest); d != "" {
				sha, src = d, "api-digest"
			} else if ra.Size > 0 {
				src = "api-size"
			} else {
				return nil, fmt.Errorf("engine %s: asset %s has no published checksum, digest or size", e.ID, ra.Name)
			}
		}
		sources[src] = true
		specs = append(specs, ResolvedAsset{
			Name: ra.Name, URL: r.assetURL(repo, rel.TagName, ra.Name), SHA256: sha, Size: ra.Size, Into: a.Into,
			StrictRedirect: true,
		})
	}
	return &ReleasePlan{
		Channel: channel, Ref: ref, Repo: repo, Tag: rel.TagName, Version: version,
		Commit: r.commit(ctx, repo, rel), ReleaseDate: releaseDateString(rel), Assets: specs, ChecksumSource: joinSet(sources),
	}, nil
}

func (r *ReleaseResolver) assetURL(repo, tag, name string) string {
	return r.downloadBase() + "/" + repo + "/releases/download/" + url.PathEscape(tag) + "/" + url.PathEscape(name)
}

func joinSet(m map[string]bool) string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return strings.Join(out, ",")
}

func digestSHA(d string) string {
	d = strings.ToLower(strings.TrimSpace(d))
	d = strings.TrimPrefix(d, "sha256:")
	if len(d) != 64 || !isHex(d) {
		return ""
	}
	return d
}

func isHex(s string) bool {
	for _, c := range s {
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

// checksumMap downloads the release's published checksum files (when present) and indexes them by
// asset name. A checksum file is preferred over the API's per-asset digest, as it is the project's
// own statement about the bytes it published.
func (r *ReleaseResolver) checksumMap(ctx context.Context, repo string, rel *ghRelease) map[string]string {
	if r.checksums == nil {
		r.checksums = map[string]map[string]string{}
	}
	key := repo + "@" + rel.TagName
	if m, ok := r.checksums[key]; ok {
		return m
	}
	out := map[string]string{}
	for _, a := range rel.Assets {
		if !isChecksumAsset(a.Name) {
			continue
		}
		b, err := r.fetchSmall(ctx, r.assetURL(repo, rel.TagName, a.Name))
		if err != nil {
			continue
		}
		parseChecksums(b, out)
		// A per-asset file (foo.zip.sha256) often contains only the hash, with no filename.
		for _, target := range rel.Assets {
			if a.Name == target.Name+".sha256" || a.Name == target.Name+".sha256sum" || a.Name == target.Name+".sha256.txt" {
				if h := firstHash(b); h != "" {
					out[target.Name] = h
				}
			}
		}
	}
	r.checksums[key] = out
	return out
}

func (r *ReleaseResolver) fetchSmall(ctx context.Context, u string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := r.downloadClient().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GET %s: status %d", u, resp.StatusCode)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return nil, err
	}
	if len(b) >= 1<<20 {
		return nil, fmt.Errorf("GET %s: checksum file too large", u)
	}
	return b, nil
}

func isChecksumAsset(name string) bool {
	n := strings.ToLower(name)
	base := path.Base(n)
	switch base {
	case "checksums", "checksums.txt", "checksums.sha256", "checksums.sha256sum",
		"sha256sums", "sha256sums.txt", "sha256sum.txt", "sha256.txt", "hashes.txt", "hashes.sha256":
		return true
	}
	return strings.HasSuffix(n, ".sha256") || strings.HasSuffix(n, ".sha256sum") ||
		strings.HasSuffix(n, ".sha256sums") || strings.HasSuffix(n, ".checksums")
}

func parseChecksums(b []byte, out map[string]string) {
	for _, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		h := strings.ToLower(fields[0])
		if len(h) != 64 || !isHex(h) {
			continue
		}
		name := fields[len(fields)-1]
		name = strings.TrimPrefix(name, "*")
		name = strings.TrimPrefix(name, "./")
		out[path.Base(name)] = h
	}
}

func firstHash(b []byte) string {
	for _, f := range strings.Fields(string(b)) {
		f = strings.ToLower(f)
		if len(f) == 64 && isHex(f) {
			return f
		}
	}
	return ""
}

// commit resolves the commit a release tag points at. It is best effort: a missing API scope or an
// unreachable endpoint leaves it empty and never fails the install.
func (r *ReleaseResolver) commit(ctx context.Context, repo string, rel *ghRelease) string {
	if r.commits == nil {
		r.commits = map[string]string{}
	}
	key := repo + "@" + rel.TagName
	if c, ok := r.commits[key]; ok {
		return c
	}
	c := ""
	if isHex40(rel.TargetCommitish) {
		c = rel.TargetCommitish
	} else {
		var ref ghRef
		if err := r.apiGet(ctx, "/repos/"+repo+"/git/ref/tags/"+url.PathEscape(rel.TagName), &ref); err == nil {
			switch ref.Object.Type {
			case "commit":
				c = ref.Object.SHA
			case "tag":
				var tagObj ghTag
				if err := r.apiGet(ctx, "/repos/"+repo+"/git/tags/"+ref.Object.SHA, &tagObj); err == nil {
					c = tagObj.Object.SHA
				}
			}
		}
	}
	r.commits[key] = c
	return c
}

func isHex40(s string) bool {
	return len(s) == 40 && isHex(strings.ToLower(s))
}

// platformAssets returns the manifest assets for platform, falling back to a single platform-less
// asset (the same rule the pinned installer has always used).
func platformAssets(e *manifest.Engine, platform string) []manifest.Asset {
	var out []manifest.Asset
	for _, a := range e.Install.Assets {
		if a.Platform == platform {
			out = append(out, a)
		}
	}
	if len(out) == 0 {
		for _, a := range e.Install.Assets {
			if a.Platform == "" {
				return []manifest.Asset{a}
			}
		}
	}
	return out
}

// assetPattern returns the pattern used to find asset a in a newer release. Per-asset patterns win;
// otherwise the engine-level default; otherwise the pinned asset name with the pin replaced by {tag}.
func assetPattern(e *manifest.Engine, a manifest.Asset) string {
	if a.Pattern != "" {
		return a.Pattern
	}
	if e.Install.AssetPattern != "" {
		return e.Install.AssetPattern
	}
	if pin := e.Install.Pin; pin != "" && strings.Contains(a.Name, pin) {
		return strings.ReplaceAll(a.Name, pin, "{tag}")
	}
	return a.Name
}

// matchReleaseAsset selects exactly one release asset for pattern. A pattern is a template with
// {tag}, {version}, {os}, {arch} and * wildcards; an exact name; or a regular expression prefixed
// with "re:". Ambiguous matches fail closed so an unexpected asset is never installed silently.
func matchReleaseAsset(rel *ghRelease, pattern, tag, version, osName, arch string) (*ghAsset, error) {
	var matches []*ghAsset
	for i := range rel.Assets {
		ok, err := matchAsset(pattern, tag, version, osName, arch, rel.Assets[i].Name)
		if err != nil {
			return nil, err
		}
		if ok {
			matches = append(matches, &rel.Assets[i])
		}
	}
	if len(matches) == 0 {
		return nil, fmt.Errorf("no release asset matches %q", pattern)
	}
	if len(matches) > 1 {
		return nil, fmt.Errorf("%d release assets match %q (%s)", len(matches), pattern, assetNames(matches))
	}
	return matches[0], nil
}

func assetNames(as []*ghAsset) string {
	names := make([]string, len(as))
	for i, a := range as {
		names[i] = a.Name
	}
	sort.Strings(names)
	return strings.Join(names, ", ")
}

// matchAsset matches one asset name. Templates expand {tag}/{version}/{os}/{arch} and treat * as a
// wildcard; "re:" patterns are regular expressions (anchored to the whole name).
func matchAsset(pattern, tag, version, osName, arch, name string) (bool, error) {
	if strings.HasPrefix(pattern, "re:") {
		expr := strings.TrimPrefix(pattern, "re:")
		re, err := regexp.Compile("^(?:" + expr + ")$")
		if err != nil {
			return false, fmt.Errorf("invalid asset regex %q: %w", pattern, err)
		}
		return re.MatchString(name), nil
	}
	pat := strings.NewReplacer(
		"{tag}", tag,
		"{version}", version,
		"{os}", osName,
		"{arch}", arch,
		"{platform}", osName+"-"+arch,
	).Replace(pattern)
	var b strings.Builder
	b.WriteString("^")
	parts := strings.Split(pat, "*")
	for i, p := range parts {
		if i > 0 {
			b.WriteString(".*")
		}
		b.WriteString(regexp.QuoteMeta(p))
	}
	b.WriteString("$")
	re, err := regexp.Compile(b.String())
	if err != nil {
		return false, fmt.Errorf("invalid asset pattern %q: %w", pattern, err)
	}
	return re.MatchString(name), nil
}
