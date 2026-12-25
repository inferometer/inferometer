// Package redact removes private data from text and from whole run documents. It is the only implementation:
// the client scrubs with it before an upload, and the server uses it again before storing and before serving.
//
// Text rules (String): secrets, absolute paths (reduced to the base name), login and host names, and IP
// addresses. Loopback addresses and 0.0.0.0 / :: are kept because they identify nobody. All rules are
// idempotent: redacting a redacted text changes nothing.
//
// Document rules (document.go) walk every string of a document. A field that is not listed there gets the full
// text rules, so a new schema field is redacted by default.
package redact

import (
	"net/netip"
	"net/url"
	"regexp"
	"strings"
)

// Marker replaces every removed value.
const Marker = "<redacted>"

// Options lists the exact values the caller knows to be private. The zero value applies the pattern rules only,
// which is all a server can do.
type Options struct {
	Hostname string   // machine hostname
	Username string   // login name
	HomeDir  string   // the user's home directory
	Endpoint string   // engine endpoint URL; loopback endpoints are kept
	Secrets  []string // API keys etc.; removed verbatim everywhere, also from model output
	// HideCacheRepos removes repository names that appear only as a folder of the local Hugging Face cache
	// (".../models--org--name/snapshots/<hash>"). Such a name may be that of a private repository.
	HideCacheRepos bool
}

// String removes private data from free text using the pattern rules only.
func String(s string) string { return Options{}.compile().text(s, full) }

// String removes private data from free text using the pattern rules and the known values.
func (o Options) String(s string) string { return o.compile().text(s, full) }

// Identity redacts a single model name or source reference, for example a stored model_raw value. A name that
// is a path becomes its base name; names that look like a login or host name are kept.
func Identity(s string) string { return Options{}.compile().text(s, identity) }

// Excerpt redacts an engine log and returns at most max characters from its end. Engine errors are usually at
// the end of the tail, so that is the useful part.
func Excerpt(s string, max int) string {
	return truncate(Options{}.compile().field(s, classLog), max, true)
}

// Clip redacts s and returns at most max characters from its start.
func Clip(s string, max int) string { return truncate(String(s), max, false) }

func truncate(s string, max int, tail bool) string {
	if max <= 0 || s == "" {
		return ""
	}
	r := []rune(s)
	if len(r) <= max {
		return s
	}
	if tail {
		return "…" + string(r[len(r)-max:])
	}
	return string(r[:max]) + "…"
}

// rules selects which text rules apply.
type rules uint8

const (
	rSecrets rules = 1 << iota // keys, tokens, credentials
	rPaths                     // absolute paths and home directories
	rIPs                       // every non-loopback IP address
	rNames                     // login/host names: known values and user@host, host=, user= patterns
	rWhole                     // the string is one value: a path in it runs to its end, spaces included

	full = rSecrets | rPaths | rIPs | rNames
	// fact is for catalog facts and versions: "6.18.33.2" is a kernel version there, not an address, and a
	// host called "bazzite" must not erase the OS name. Private-range addresses are still removed.
	fact = rSecrets | rPaths
	// identity is for model names and source references, which may equal a login name.
	identity = rSecrets | rPaths | rIPs | rWhole
)

type compiled struct {
	scanned  int              // bytes of the document seen so far, see maxScan
	exact    []string         // removed verbatim everywhere
	endpoint []string         // URL, host:port and host of a non-loopback engine; removed outside model output
	home     []string         // spellings of the home directory
	names    []*regexp.Regexp // host and login name, whole words
	hostOut  *regexp.Regexp   // host name, only when distinctive enough to be removed from model output
	hideRepo bool             // see Options.HideCacheRepos
}

// genericNames are account and host names that identify nobody. Removing them as whole words damages text
// ("square root" in every container run).
var genericNames = map[string]bool{
	"root": true, "admin": true, "administrator": true, "user": true, "users": true, "guest": true, "ubuntu": true,
	"debian": true, "linux": true, "docker": true, "runner": true, "nobody": true, "vscode": true, "app": true,
	"home": true, "local": true, "default": true, "localhost": true, "server": true, "host": true, "test": true,
}

func (o Options) compile() *compiled {
	c := &compiled{hideRepo: o.HideCacheRepos}
	for _, s := range o.Secrets {
		if s = strings.TrimSpace(s); len(s) >= 4 {
			c.exact = append(c.exact, s)
		}
	}
	c.endpoint = endpointSpellings(o.Endpoint)
	if h := strings.TrimRight(strings.TrimSpace(o.HomeDir), `/\`); identifyingHome(h) {
		c.home = append(c.home, h)
		if strings.Contains(h, `\`) {
			c.home = append(c.home, strings.ReplaceAll(h, `\`, `\\`), strings.ReplaceAll(h, `\`, "/"))
		}
	}
	for i, s := range []string{o.Hostname, o.Username} {
		s = strings.TrimSpace(s)
		if len(s) < 2 || genericNames[strings.ToLower(s)] {
			continue
		}
		re := regexp.MustCompile(`(?i)(^|[^A-Za-z0-9])` + regexp.QuoteMeta(s) + `($|[^A-Za-z0-9])`)
		c.names = append(c.names, re)
		if i == 0 && len(s) >= 6 && strings.ContainsAny(s, "0123456789-.") {
			c.hostOut = re
		}
	}
	return c
}

// endpointSpellings lists the ways an engine endpoint appears in error text, longest first.
func endpointSpellings(e string) []string {
	e = strings.TrimRight(strings.TrimSpace(e), "/")
	if e == "" {
		return nil
	}
	if !strings.Contains(e, "://") {
		e = "http://" + e
	}
	u, err := url.Parse(e)
	if err != nil || len(u.Hostname()) < 3 {
		return nil
	}
	if a, err := netip.ParseAddr(u.Hostname()); strings.EqualFold(u.Hostname(), "localhost") || err == nil && harmlessIP(a) {
		return nil
	}
	return []string{e, u.Host, u.Hostname()}
}

// identifyingHome reports whether h is a home directory that names a person ("/root" and "/" do not).
func identifyingHome(h string) bool {
	return len(h) > 3 && h != "/root" && strings.ContainsAny(h[1:], `/\`)
}

// output cleans model output. The server regrades these texts, so pattern rules must not touch them: only the
// caller's exact secrets, home directory and distinctive host name are replaced.
func (c *compiled) output(s string) string {
	for _, x := range c.exact {
		s = strings.ReplaceAll(s, x, Marker)
	}
	for _, h := range c.home {
		s = strings.ReplaceAll(s, h, "~")
	}
	if c.hostOut != nil {
		s = replaceWord(c.hostOut, s)
	}
	return s
}

func (c *compiled) text(s string, r rules) string {
	if s == "" {
		return ""
	}
	for _, x := range c.exact {
		s = strings.ReplaceAll(s, x, Marker)
	}
	for _, e := range c.endpoint {
		s = strings.ReplaceAll(s, e, Marker)
	}
	if c.hideRepo && strings.Contains(s, "models--") {
		s = cacheRepoRe.ReplaceAllStringFunc(s, hideCacheRepo)
	}
	if r&rSecrets != 0 {
		s = redactSecrets(s)
	}
	if r&rPaths != 0 {
		// "~" first, so that a home directory with a space in it is recognised as one path.
		for _, h := range c.home {
			s = strings.ReplaceAll(s, h, "~")
		}
		s = redactPaths(s, r&rWhole != 0)
	}
	s = redactIPs(s, r&rIPs != 0)
	if r&rNames != 0 {
		s = redactNames(s)
		for _, re := range c.names {
			s = replaceWord(re, s)
		}
	}
	return s
}

// replaceWord replaces group 0 minus the two delimiter groups. It repeats because neighbouring matches share a
// delimiter.
func replaceWord(re *regexp.Regexp, s string) string {
	for i := 0; i < 2; i++ {
		s = re.ReplaceAllString(s, "${1}"+Marker+"${2}")
	}
	return s
}

// ---------- names ----------

var (
	emailRe = regexp.MustCompile(`\b[A-Za-z0-9][A-Za-z0-9._%+\-]*@[A-Za-z][A-Za-z0-9.\-]*\b`)
	// Depth and version labels: pp512@d4096, engine@v1.2, pack@latest, image@sha256:…
	notEmailRe = regexp.MustCompile(`@(?:[dv]\d[\w.\-]*|sha\d+|latest|main|master|pinned)$`)
	// Private DNS suffixes and tunnels that lead to a private machine.
	domainRe = regexp.MustCompile(`(?i)\b[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?\.(?:local|lan|internal|home|corp|localdomain|ts\.net|ngrok\.io|ngrok\.app|ngrok-free\.app|trycloudflare\.com)\b`)
	// host=name, machine: name, user=name. The value may be quoted.
	nameKVRe = regexp.MustCompile(`(?i)\b(host(?:_?name)?|machine(?:_?name)?|computer(?:_?name)?|node(?:_?name)|user(?:_?name)?|login|owner|logname)("?\s*[=:]\s*["']?)([A-Za-z0-9][A-Za-z0-9._-]*)`)
	// --host mybox, --addr mybox:8080, --rpc gpu1:50052,gpu2:50052.
	hostFlagRe = regexp.MustCompile(`(?i)(^|[\s"'\[,])(--?(?:[a-z0-9]+[-_])*(?:host(?:s|name)?|addr(?:ess)?|bind|listen|rpc(?:[-_]?servers?)?|peers?|username|hordeworkername)(?:\s*=\s*|"?\s*,\s*"?|\s+)["']?)((?:` + Marker + `|[A-Za-z0-9])[A-Za-z0-9._,:<>-]*)`)
	hostItemRe = regexp.MustCompile(`^(?:` + Marker + `|[A-Za-z0-9][A-Za-z0-9._-]*)(?::\d+)?$`)
	// bob@10.0.0.4, after the address is gone.
	userAtRe  = regexp.MustCompile(`\b[A-Za-z0-9][A-Za-z0-9._%+\-]*@` + Marker)
	winHostRe = regexp.MustCompile(`\b(?:DESKTOP|LAPTOP|WIN)-[A-Z0-9]{5,}(?:\\+[A-Za-z0-9_.$-]+)?`)
	awsHostRe = regexp.MustCompile(`\bip-\d{1,3}-\d{1,3}-\d{1,3}-\d{1,3}\b`)
	numberRe  = regexp.MustCompile(`^\d+$`)
)

func redactNames(s string) string {
	s = emailRe.ReplaceAllStringFunc(s, func(m string) string {
		if notEmailRe.MatchString(m) {
			return m
		}
		return Marker
	})
	s = winHostRe.ReplaceAllString(s, Marker)
	s = awsHostRe.ReplaceAllString(s, Marker)
	s = replaceValue(nameKVRe, 3, s, keepHost)
	s = userAtRe.ReplaceAllString(s, Marker)
	s = editValue(hostFlagRe, 3, s, hostList)
	return domainRe.ReplaceAllString(s, Marker)
}

// hostList removes the host names from "host", "host:port" or a comma-separated list of those. A part that has another
// shape ends the list.
func hostList(v string) string {
	parts := strings.Split(v, ",")
	for i, p := range parts {
		if i > 0 && !hostItemRe.MatchString(p) {
			break
		}
		host, port, found := strings.Cut(p, ":")
		if host == "" || host == Marker || keepHost(host) {
			continue
		}
		if parts[i] = Marker; found {
			parts[i] += ":" + port
		}
	}
	return strings.Join(parts, ",")
}

// keepHost reports values that name no private machine or person.
func keepHost(v string) bool {
	v = strings.ToLower(v)
	if a, err := netip.ParseAddr(v); err == nil {
		return harmlessIP(a)
	}
	switch v {
	case "localhost", "none", "null", "true", "false", "unknown", "x86_64", "amd64", "arm64", "aarch64":
		return true
	}
	return numberRe.MatchString(v)
}

// replaceValue replaces submatch group g of every match unless keep accepts it.
func replaceValue(re *regexp.Regexp, g int, s string, keep func(string) bool) string {
	return editValue(re, g, s, func(v string) string {
		if keep(v) {
			return v
		}
		return Marker
	})
}

// editValue passes submatch group g of every match through f.
func editValue(re *regexp.Regexp, g int, s string, f func(string) string) string {
	var b strings.Builder
	last := 0
	for _, m := range re.FindAllStringSubmatchIndex(s, -1) {
		v := s[m[2*g]:m[2*g+1]]
		out := f(v)
		if out == v {
			continue
		}
		b.WriteString(s[last:m[2*g]])
		b.WriteString(out)
		last = m[2*g+1]
	}
	if last == 0 {
		return s
	}
	b.WriteString(s[last:])
	return b.String()
}

// ---------- IP addresses ----------

var (
	ip4Re = regexp.MustCompile(`\d{1,3}(?:\.\d{1,3}){3}`)
	ip6Re = regexp.MustCompile(`\[?[0-9A-Fa-f]{0,4}:[0-9A-Fa-f:]*:[0-9A-Fa-f:]*(?:%[A-Za-z0-9]+)?`)
	macRe = regexp.MustCompile(`\b[0-9A-Fa-f]{2}(?:[:-][0-9A-Fa-f]{2}){5}\b`)
	// A word before a dotted number that says it is a version.
	versionWordRe = regexp.MustCompile(`(?i)(?:\bv|version|release|build|driver|kernel|cuda|rocm|vulkan|adrenalin)["':=\s(]*$`)
	cgnat         = netip.MustParsePrefix("100.64.0.0/10")
	thisNetwork   = netip.MustParsePrefix("0.0.0.0/8")
	homeNet       = netip.MustParsePrefix("192.168.0.0/16")
)

func harmlessIP(a netip.Addr) bool {
	a = a.Unmap()
	return a.IsLoopback() || a.IsUnspecified() || a.Is4() && thisNetwork.Contains(a)
}

// redactIPs replaces addresses. With all=false only ranges that are never version numbers in practice
// (192.168/16 and the carrier/Tailscale range 100.64/10) are removed.
func redactIPs(s string, all bool) string {
	s = replaceMatches(ip4Re, s, func(start, end int) string {
		m := s[start:end]
		a, err := netip.ParseAddr(m)
		if err != nil || harmlessIP(a) {
			return m
		}
		var prev, next, next2 byte
		if start > 0 {
			prev = s[start-1]
		}
		if end < len(s) {
			next = s[end]
		}
		if end+1 < len(s) {
			next2 = s[end+1]
		}
		if isDigit(prev) || isDigit(next) || prev == '.' && start > 1 && isDigit(s[start-2]) || next == '.' && isDigit(next2) {
			return m // part of a longer dotted number
		}
		if homeNet.Contains(a) || cgnat.Contains(a) {
			return Marker
		}
		if !all {
			return m
		}
		if next == ':' && isDigit(next2) { // a port follows: an address whatever surrounds it
			return Marker
		}
		// Version numbers: v1.2.3.4, tool-1.2.3.4.tar.gz, 6.18.33.2-microsoft, "driver 1.2.3.4", /1.2.3.4/.
		if isLetter(prev) || prev == '-' || prev == '_' || prev == '/' && next == '/' || (next == '-' || next == '+' || next == '_') && isAlnum(next2) {
			return m
		}
		if versionWordRe.MatchString(s[max(0, start-24):start]) {
			return m
		}
		return Marker
	})
	if !all {
		return s
	}
	s = macRe.ReplaceAllString(s, Marker)
	return replaceMatches(ip6Re, s, func(start, end int) string {
		m := s[start:end]
		if start > 0 && (isAlnum(s[start-1]) || s[start-1] == '.') || end < len(s) && isAlnum(s[end]) {
			return m
		}
		open := strings.HasPrefix(m, "[")
		body := strings.TrimPrefix(m, "[")
		tail := ""
		a, err := netip.ParseAddr(body)
		if err != nil && strings.HasSuffix(body, ":") { // "fe80::1: refused"
			body, tail = body[:len(body)-1], ":"
			a, err = netip.ParseAddr(body)
		}
		if err != nil || harmlessIP(a) {
			return m
		}
		// "a::b" is C++ far more often than an address.
		if !open && strings.Count(body, ":") < 3 && !(a.IsPrivate() || a.IsLinkLocalUnicast() || strings.HasPrefix(body, "2")) {
			return m
		}
		if open {
			return "[" + Marker + tail
		}
		return Marker + tail
	})
}

func replaceMatches(re *regexp.Regexp, s string, f func(start, end int) string) string {
	idx := re.FindAllStringIndex(s, -1)
	if idx == nil {
		return s
	}
	var b strings.Builder
	last := 0
	for _, m := range idx {
		b.WriteString(s[last:m[0]])
		b.WriteString(f(m[0], m[1]))
		last = m[1]
	}
	b.WriteString(s[last:])
	return b.String()
}

func isDigit(c byte) bool  { return c >= '0' && c <= '9' }
func isLetter(c byte) bool { return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' }
func isAlnum(c byte) bool  { return isDigit(c) || isLetter(c) }
