package redact

import (
	"net/netip"
	"net/url"
	"regexp"
	"strings"
)

var (
	urlRe   = regexp.MustCompile(`^://[^\s"'<>|,;{}\x60]*`) // after the scheme
	driveRe = regexp.MustCompile(`^[A-Za-z]:[\\/]`)
	uncRe   = regexp.MustCompile(`^\\\\+[^\\/\s"']+[\\/]+[^\\/\s"']`)
	unixRe  = regexp.MustCompile(`^/[^\s/"'<>|,;:()\[\]{}]+/+[^\s/"'<>|,;:]`)
	tildeRe = regexp.MustCompile(`^~[A-Za-z0-9._-]*[\\/]`)
	soloRe  = regexp.MustCompile(`^/root(?:/|$|[\s"':,;])`)
	// HTTP routes are not file paths.
	routeRe    = regexp.MustCompile(`^/(?:v\d+|api|health|metrics|props|slots)(?:/|$|[\s"':,;?])`)
	verbRe     = regexp.MustCompile(`\b(?:GET|POST|PUT|DELETE|HEAD|PATCH)\s+$`)
	homeOnlyRe = regexp.MustCompile(`(?i)^(?:~[^/]*|(?:/var|/mnt/[a-z]|/[a-z]|[a-z]:|//[^/]+/[^/]+)?/(?:home|users)(?:/[^/]+)?|/root|//[^/]+(?:/[^/]+)?|[a-z]:)$`)
	// Any remaining home directory segment, for example inside a longer word or a relative path.
	homeSegRe = regexp.MustCompile(`((?:^|[^A-Za-z0-9])(?:home|Users|users)[\\/]+)([^\\/\s"'<>|,;:]+)([\\/]|$|[\s"'<>|,;:])`)
	hashRe    = regexp.MustCompile(`^[0-9a-f]{40}$`)
	hubRe     = regexp.MustCompile(`/models--([^/]+?)--([^/]+)/`)
	// A path through a repository folder of the Hugging Face cache.
	cacheRepoRe = regexp.MustCompile(`[^\s"'=,]*models--[^\s"'=,]+`)
	extRe       = regexp.MustCompile(`\.[A-Za-z0-9]{1,11}$`)
	commandRe   = regexp.MustCompile(`\s(?:--?[A-Za-z]|/|~/|[A-Za-z]:[\\/])`)
)

// redactPaths reduces every absolute path to its base name. whole says the string is a single value, so a path
// at its start runs to its end even when it contains spaces.
func redactPaths(s string, whole bool) string {
	if !strings.ContainsAny(s, `/\`) {
		return s
	}
	if whole && !strings.ContainsAny(s, "\r\n") {
		t := s
		if len(t) > 7 && strings.EqualFold(t[:7], "file://") {
			t = filePath(t)
		}
		if (strings.HasPrefix(t, "/") && !routeRe.MatchString(t) || driveRe.MatchString(t) || uncRe.MatchString(t) || tildeRe.MatchString(t)) && !commandRe.MatchString(t) {
			return baseName(t)
		}
	}
	var b strings.Builder
	copied, word := 0, 0 // word: end of the possible URL scheme around i, found once per word
	for i := 0; i < len(s); {
		if i > 0 && isAlnum(s[i-1]) { // a path or URL starts at a word boundary
			i++
			continue
		}
		if isLetter(s[i]) {
			if i >= word {
				word = schemeEnd(s, i)
			}
			if u := urlRe.FindString(s[word:]); u != "" {
				u = s[i:word] + u
				u = strings.TrimRight(u, ".:)")
				if !strings.Contains(u, "[") {
					u = strings.TrimRight(u, "]")
				}
				b.WriteString(s[copied:i])
				b.WriteString(redactURL(u))
				i += len(u)
				copied = i
				continue
			}
		}
		end := pathEnd(s, i)
		if end <= i {
			i++
			continue
		}
		b.WriteString(s[copied:i])
		b.WriteString(baseName(s[i:end]))
		i, copied = end, end
	}
	b.WriteString(s[copied:])
	return homeSegRe.ReplaceAllString(b.String(), "${1}"+Marker+"${3}")
}

// schemeEnd is the end of the letters, digits, "+", "." and "-" that start at i.
func schemeEnd(s string, i int) int {
	for i < len(s) && (isAlnum(s[i]) || s[i] == '+' || s[i] == '.' || s[i] == '-') {
		i++
	}
	return i
}

// routeEnd is the end of the word at i, which may hold more than a path.
func routeEnd(s string, i int) int {
	if n := strings.IndexAny(s[i:], " \t\r\n\"'<>|,;:"); n >= 0 {
		return i + n
	}
	return len(s)
}

// pathEnd returns the end of the absolute path starting at s[i], or i when none starts there.
func pathEnd(s string, i int) int {
	t := s[i:]
	windows := false
	switch {
	case t[0] == '/':
		if i > 0 && strings.IndexByte("./\\~}>)]*%", s[i-1]) >= 0 {
			return i // relative path, template, closing tag or the middle of something
		}
		if soloRe.MatchString(t) && !unixRe.MatchString(t) {
			return i + len("/root")
		}
		// A single component ("/health", "/s") is its own base name.
		if !unixRe.MatchString(t) {
			return i
		}
		if routeRe.MatchString(t) || verbRe.MatchString(s[max(0, i-8):i]) && !homeSegRe.MatchString(s[i:routeEnd(s, i)]) {
			return i
		}
	case t[0] == '~':
		if !tildeRe.MatchString(t) {
			return i
		}
		windows = strings.HasPrefix(t, `~\`)
	case t[0] == '\\':
		if i > 0 && s[i-1] == '\\' || !uncRe.MatchString(t) {
			return i
		}
		windows = true
	case isLetter(t[0]) && driveRe.MatchString(t):
		windows = true
	default:
		return i
	}
	// Quoted: up to the closing quote, unless the quotes hold a whole command line.
	if i > 0 && strings.IndexByte("\"'`", s[i-1]) >= 0 {
		if j := strings.IndexByte(t, s[i-1]); j > 0 && !strings.ContainsAny(t[:j], "\r\n") && !commandRe.MatchString(t[:j]) {
			return i + j
		}
	}
	end := wordEnd(s, i, windows)
	// An unquoted path with spaces. A Windows directory name has no extension; on Unix only a cut inside the
	// user name would leak something.
	for n := 0; n < 4 && end < len(s) && s[end] == ' '; n++ {
		p := s[i:end]
		if windows && extRe.MatchString(p) || !windows && !homeOnlyRe.MatchString(p) {
			break
		}
		k := end + 1
		if k >= len(s) || !isAlnum(s[k]) || driveRe.MatchString(s[k:]) || isLetter(s[k]) && urlRe.MatchString(s[schemeEnd(s, k):]) {
			break
		}
		// Look over at most three words for the one that continues the path.
		next := -1
		for w, j := 0, k; w < 3 && j < len(s) && (isAlnum(s[j]) || s[j] == '('); w++ {
			e := wordEnd(s, j, windows)
			if sep := strings.IndexAny(s[j:e], pathSep(windows)); sep > 0 {
				next = e
				break
			}
			if e >= len(s) || s[e] != ' ' {
				break
			}
			j = e + 1
		}
		if next < 0 {
			break
		}
		end = next
	}
	return end
}

func pathSep(windows bool) string {
	if windows {
		return `\`
	}
	return "/"
}

// wordEnd is the end of an unquoted path that starts or continues at i.
func wordEnd(s string, i int, windows bool) int {
	j := i
	if driveRe.MatchString(s[i:]) {
		j = i + 2
	}
	for j < len(s) {
		c := s[j]
		if !windows && c == '\\' && j+1 < len(s) && s[j+1] == ' ' { // shell-escaped space
			j += 2
			continue
		}
		if c <= ' ' || strings.IndexByte("\"'`<>|,;:)]}", c) >= 0 {
			break
		}
		j++
	}
	for j > i+1 && s[j-1] == '.' {
		j--
	}
	return j
}

// baseName returns the last component. A home directory itself is a user name and is removed whole; a Hugging
// Face cache snapshot is named by its repository, not by its commit hash.
func baseName(p string) string {
	norm := strings.ReplaceAll(p, `\ `, " ")
	norm = strings.ReplaceAll(norm, `\`, "/")
	unc := strings.HasPrefix(norm, "//")
	for strings.Contains(norm, "//") {
		norm = strings.ReplaceAll(norm, "//", "/")
	}
	if unc {
		norm = "/" + norm
	}
	norm = strings.TrimRight(norm, "/")
	if norm == "" || homeOnlyRe.MatchString(norm) {
		return Marker
	}
	base := norm[strings.LastIndexByte(norm, '/')+1:]
	if hashRe.MatchString(base) {
		if m := hubRe.FindStringSubmatch(norm); m != nil {
			return m[1] + "/" + m[2]
		}
	}
	if base == "." || base == ".." || base == "~" {
		return "<path>"
	}
	return base
}

// hideCacheRepo reduces a path matched by cacheRepoRe to the file it names, and to nothing when it names the repository.
func hideCacheRepo(p string) string {
	p = strings.TrimRight(p, `/\`)
	base := p[strings.LastIndexAny(p, `/\`)+1:]
	if hashRe.MatchString(base) || strings.HasPrefix(base, "models--") || base == "snapshots" {
		return Marker
	}
	return base
}

// filePath returns the path of a file:// URL ("file:///C:/x" gives "C:/x").
func filePath(u string) string {
	p := u[len("file://"):]
	if q, err := url.PathUnescape(p); err == nil {
		p = q
	}
	if len(p) > 1 && p[0] == '/' && driveRe.MatchString(p[1:]) {
		return p[1:]
	}
	if !strings.HasPrefix(p, "/") && !driveRe.MatchString(p) {
		return "//" + p // file://server/share
	}
	return p
}

// redactURL removes credentials and private hosts from a URL. Public URLs and loopback endpoints are kept.
func redactURL(u string) string {
	i := strings.Index(u, "://")
	if i < 0 {
		return u
	}
	if strings.EqualFold(u[:i], "file") {
		return baseName(filePath(u))
	}
	scheme, rest := u[:i+3], u[i+3:]
	auth, tail := rest, ""
	if j := strings.IndexAny(rest, "/?#"); j >= 0 {
		auth, tail = rest[:j], rest[j:]
	}
	user := ""
	if j := strings.LastIndexByte(auth, '@'); j >= 0 {
		user, auth = Marker+"@", auth[j+1:]
	}
	host, port := auth, ""
	if j := strings.LastIndexByte(auth, ':'); j >= 0 && !strings.HasSuffix(auth, "]") {
		host, port = auth[:j], auth[j:]
	}
	if privateHost(host) {
		host = Marker
	}
	return scheme + user + host + port + tail
}

func privateHost(h string) bool {
	h = strings.ToLower(strings.TrimSuffix(h, "."))
	if h == "" || h == "localhost" {
		return false
	}
	if a, err := netip.ParseAddr(strings.Trim(h, "[]")); err == nil {
		return !harmlessIP(a)
	}
	return !strings.Contains(h, ".") || domainRe.MatchString(h)
}
