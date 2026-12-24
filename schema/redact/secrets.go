package redact

import (
	"regexp"
	"strings"
)

var (
	// Common credential formats. The first group is kept.
	tokenRe = regexp.MustCompile(`(\b|_)(?:` + strings.Join([]string{
		`sk-[A-Za-z0-9_-]{6,}`,          // OpenAI, Anthropic and most local servers
		`hf_[A-Za-z0-9]{16,}`,           // Hugging Face
		`gh[pousr]_[A-Za-z0-9]{16,}`,    // GitHub
		`github_pat_[A-Za-z0-9_]{16,}`,  // GitHub fine-grained
		`glpat-[A-Za-z0-9_-]{16,}`,      // GitLab
		`xox[abeprs]-[A-Za-z0-9-]{10,}`, // Slack
		`(?:AKIA|ASIA)[0-9A-Z]{16}`,     // AWS
		`AIza[0-9A-Za-z_-]{30,}`,        // Google
		`(?:nvapi|tskey|rpa|gsk|r8|npm|pypi|dop_v1)[-_][A-Za-z0-9_-]{16,}`,
		`eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*`, // JWT
	}, "|") + `)`)
	pemRe    = regexp.MustCompile(`(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)`)
	bearerRe = regexp.MustCompile(`(?i)\b(bearer\s+)([A-Za-z0-9._~+/=-]{6,})`)
	// Authorization: [scheme] value
	authRe = regexp.MustCompile(`(?i)\b((?:proxy-)?authorization["']?\s*[=:]\s*["']?(?:(?:basic|bearer|token|digest)\s+)?)([^\s"',;]+)`)
	// NAME=value, "name": "value", name: value. The name is checked by secretName.
	kvRe   = regexp.MustCompile(`([A-Za-z_][A-Za-z0-9_.-]*)(\\?["']?\s*[=:]\s*)(\\?"[^"\n]*"|'[^'\n]*'|[^\s"',;&]+)`)
	flagRe = regexp.MustCompile(`--?[A-Za-z][A-Za-z0-9_.-]*`)
	// A second key after "--api-key KEY1" (vLLM accepts a list).
	extraKeyRe = regexp.MustCompile(`^\s+([A-Za-z0-9][A-Za-z0-9_-]{7,})(?:\s|$)`)
	camelRe    = regexp.MustCompile(`([a-z0-9])([A-Z])`)
	placeRe    = regexp.MustCompile(`^(?:\{[^}]*\}|\$\{?\w+\}?|%\w+%)$`)
)

// tokenQualifiers precede "token" in names of ordinary LLM settings (eos_token, max-token).
var tokenQualifiers = map[string]bool{
	"eos": true, "bos": true, "pad": true, "unk": true, "sep": true, "cls": true, "mask": true, "stop": true, "eot": true, "eom": true,
	"special": true, "per": true, "next": true, "last": true, "first": true, "image": true, "audio": true, "video": true, "num": true,
	"max": true, "min": true, "control": true, "think": true, "prefix": true, "suffix": true, "middle": true, "unexpected": true,
	"invalid": true, "unknown": true, "each": true, "a": true, "the": true, "draft": true, "start": true, "end": true, "by": true,
}

// secretName reports whether a flag, variable or JSON key holds a credential.
func secretName(name string) bool {
	name = strings.TrimLeft(name, "-_.")
	if name == "hft" || name == "hfp" { // llama.cpp short form of --hf-token
		return true
	}
	words := strings.FieldsFunc(strings.ToLower(camelRe.ReplaceAllString(name, "${1}_${2}")), func(r rune) bool { return r == '-' || r == '_' || r == '.' })
	if len(words) == 0 {
		return false
	}
	last, prev := words[len(words)-1], ""
	if len(words) > 1 {
		prev = words[len(words)-2]
	}
	switch last {
	case "apikey", "apikeys", "apitoken", "authtoken", "accesstoken", "password", "passwd", "passphrase", "pwd", "secret", "secrets",
		"credential", "credentials", "signature", "cookie":
		return true
	case "key", "keys":
		switch prev {
		case "api", "access", "secret", "private", "auth", "admin", "master", "license", "encryption", "account", "signing":
			return true
		}
	case "token":
		return !tokenQualifiers[prev]
	case "auth":
		return prev != ""
	}
	return false
}

// openValue reports values of a credential field that reveal nothing.
func openValue(v string) bool {
	switch strings.ToLower(strings.Trim(v, `\"'`)) {
	case "", "true", "false", "none", "null", "nil", "on", "off", "yes", "no", "0", "1", "empty", "set", "unset", "enabled", "disabled",
		"required", "missing", "invalid", strings.ToLower(Marker):
		return true
	}
	return placeRe.MatchString(v)
}

func redactSecrets(s string) string {
	s = pemRe.ReplaceAllString(s, Marker)
	s = replaceValue(authRe, 2, s, openValue)
	s = replaceValue(bearerRe, 2, s, openValue)
	s = redactFlags(s)
	s = redactKV(s)
	return tokenRe.ReplaceAllString(s, "${1}"+Marker)
}

// redactKV handles name=value and name: value. Matches may nest ("args: api_key=x"), so after a harmless name
// the scan continues inside its value.
func redactKV(s string) string {
	var b strings.Builder
	pos, copied := 0, 0
	for pos < len(s) {
		m := kvRe.FindStringSubmatchIndex(s[pos:])
		if m == nil {
			break
		}
		name, val := s[pos+m[2]:pos+m[3]], s[pos+m[6]:pos+m[7]]
		if !secretName(name) || openValue(val) {
			pos += m[5]
			continue
		}
		b.WriteString(s[copied : pos+m[6]])
		b.WriteString(quotedMarker(val))
		pos += m[7]
		copied = pos
	}
	b.WriteString(s[copied:])
	return b.String()
}

// quotedMarker keeps the quotes of the replaced value.
func quotedMarker(val string) string {
	esc := ""
	if strings.HasPrefix(val, `\`) {
		esc, val = `\`, val[1:]
	}
	if len(val) >= 2 && (val[0] == '"' || val[0] == '\'') && val[len(val)-1] == val[0] {
		return esc + val[:1] + Marker + esc + val[:1]
	}
	return esc + Marker
}

// redactFlags handles "--api-key VALUE", "-hft VALUE" and `"--api-key", "VALUE"`. The "=" and ":" forms are left
// to redactKV.
func redactFlags(s string) string {
	var b strings.Builder
	pos, copied := 0, 0
	for {
		m := flagRe.FindStringIndex(s[pos:])
		if m == nil {
			break
		}
		start, end := pos+m[0], pos+m[1]
		pos = end
		if start > 0 && isAlnum(s[start-1]) || !secretName(s[start:end]) {
			continue
		}
		i := end
		for i < len(s) && strings.IndexByte(" \t\r\n\"',", s[i]) >= 0 {
			i++
		}
		if i == end || i >= len(s) {
			continue
		}
		var j int
		if q := s[i-1]; (q == '"' || q == '\'') && strings.IndexByte(s[i:], q) >= 0 {
			j = i + strings.IndexByte(s[i:], q)
		} else {
			j = i
			for j < len(s) && strings.IndexByte(" \t\r\n\"'", s[j]) < 0 {
				j++
			}
		}
		v := s[i:j]
		if v == "" || openValue(v) || flagRe.MatchString(v) && v[0] == '-' {
			continue
		}
		b.WriteString(s[copied:i])
		b.WriteString(Marker)
		pos, copied = j, j
		for strings.Contains(s[start:end], "key") {
			x := extraKeyRe.FindStringSubmatchIndex(s[pos:])
			if x == nil {
				break
			}
			b.WriteString(s[copied : pos+x[2]])
			b.WriteString(Marker)
			pos += x[3]
			copied = pos
		}
	}
	b.WriteString(s[copied:])
	return b.String()
}
