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
	kvRe        = regexp.MustCompile(`([A-Za-z_][A-Za-z0-9_.-]*)\\?["']?\s*[=:]\s*`)
	valueRe     = regexp.MustCompile(`^(?:\\?"[^"\n]*"|'[^'\n]*'|[^\s"',;&]+)`)
	flagRe      = regexp.MustCompile(`--?[A-Za-z][A-Za-z0-9_.-]*`)
	flagStartRe = regexp.MustCompile(`^--?[A-Za-z]`)
	// A second key after "--api-key KEY1" (vLLM accepts a list).
	extraKeyRe = regexp.MustCompile(`^\s+([A-Za-z0-9][A-Za-z0-9_-]{7,})(?:\s|$)`)
	portRe     = regexp.MustCompile(`^[0-9.:,/-]+$`)
	// ?name=value and &name=value in a URL.
	paramRe = regexp.MustCompile(`([?&]([A-Za-z0-9_.%-]+)=)([^&\s"'<>#;]+)`)
	// "password hunter2": without a separator only a value with a digit counts, because "password required" is ordinary text.
	spokenRe = regexp.MustCompile(`(?i)\b(?:password|passwd|passphrase)[ \t]+([^\s"',;:=<>]*[0-9][^\s"',;:=<>]*)`)
	camelRe  = regexp.MustCompile(`([a-z0-9])([A-Z])`)
	placeRe  = regexp.MustCompile(`^(?:\{[^{}]{0,64}\}|\$\{?\w+\}?|%\w+%)$`)
)

// tokenQualifiers precede "token" in names of ordinary LLM settings (eos_token, max-token).
var tokenQualifiers = map[string]bool{
	"eos": true, "bos": true, "pad": true, "unk": true, "sep": true, "cls": true, "mask": true, "stop": true, "eot": true, "eom": true,
	"special": true, "per": true, "next": true, "last": true, "first": true, "image": true, "audio": true, "video": true, "num": true,
	"max": true, "min": true, "control": true, "think": true, "prefix": true, "suffix": true, "middle": true, "unexpected": true,
	"invalid": true, "unknown": true, "each": true, "a": true, "the": true, "draft": true, "start": true, "end": true, "by": true,
}

// secretEndings end a word that names a credential, also without a separator: KoboldCpp has --adminpassword and --hordekey.
var secretEndings = []string{"password", "passwords", "passwd", "passphrase", "pwd", "secret", "secrets", "credential", "credentials",
	"signature", "cookie", "cookies", "apikey", "apikeys", "apitoken", "authtoken", "accesstoken"}

// plainKeys are words before (or glued to) "key" in names that hold no credential.
var plainKeys = map[string]bool{
	"cache": true, "sort": true, "primary": true, "foreign": true, "public": true, "group": true, "partition": true, "index": true,
	"lookup": true, "num": true, "n": true, "max": true, "min": true, "kv": true, "hot": true, "mon": true, "tur": true, "don": true,
	"override": true, "routing": true, "shard": true, "metadata": true, "tensor": true, "query": true, "attention": true,
}

// words splits a flag, variable or JSON key into lower-case words.
func words(name string) []string {
	return strings.FieldsFunc(strings.ToLower(camelRe.ReplaceAllString(name, "${1}_${2}")), func(r rune) bool { return r == '-' || r == '_' || r == '.' })
}

// secretName reports whether a variable or JSON key, or a word in free text, holds a credential.
func secretName(name string) bool { return secretWord(name, false) }

// secretFlag is secretName for a command-line flag, a stored setting or a URL parameter. Those are names chosen for one
// value, so short words such as "key", "pass" and "sig" count too; in free text they are ordinary words.
func secretFlag(name string) bool { return secretWord(name, true) }

func secretWord(name string, flag bool) bool {
	name = strings.TrimLeft(name, "-_.")
	if name == "hft" || name == "hfp" { // llama.cpp short form of --hf-token
		return true
	}
	w := words(name)
	if len(w) == 0 {
		return false
	}
	last, prev := w[len(w)-1], ""
	if len(w) > 1 {
		prev = w[len(w)-2]
	}
	for _, e := range secretEndings {
		if strings.HasSuffix(last, e) {
			return true
		}
	}
	switch last {
	case "key", "keys":
		switch prev {
		case "api", "access", "secret", "private", "auth", "admin", "master", "license", "encryption", "account", "signing", "horde":
			return true
		}
		return flag && !plainKeys[prev]
	case "token":
		return !tokenQualifiers[prev]
	case "auth":
		return flag || prev != ""
	case "pass", "bearer", "sig", "jwt", "hordeconfig":
		return flag
	}
	if g, ok := strings.CutSuffix(last, "token"); ok { // ngroktoken, but maxtoken is a setting
		return !tokenQualifiers[g] && g != "de" && g != "sub" && g != "multi" && g != "k"
	}
	if g, ok := strings.CutSuffix(last, "key"); ok && flag { // hordekey, but not hotkey
		return !plainKeys[g]
	}
	return false
}

// promptName reports a flag or setting that holds text the user wrote for the model.
func promptName(name string) bool {
	switch name {
	case "-p", "-sys", "--sys":
		return true
	}
	w := words(name)
	if len(w) == 0 || w[len(w)-1] != "prompt" {
		return false
	}
	if len(w) == 1 {
		return true
	}
	switch prev := w[len(w)-2]; prev {
	case "display", "verbose", "echo", "cache", "no", "max", "min", "num", "per", "n": // switches and counts
		return false
	}
	return true
}

// openPrompt reports values of a prompt flag that are no text: a count (llama-bench -p 512), a port mapping
// (docker -p 8080:80) or a switch.
func openPrompt(v string) bool { return openValue(v) || portRe.MatchString(v) }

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
	s = redactParams(s)
	s = redactFlags(s)
	s = redactKV(s)
	s = replaceValue(spokenRe, 1, s, func(v string) bool { return len(v) < 6 })
	return tokenRe.ReplaceAllString(s, "${1}"+Marker)
}

// redactParams handles the parameters of a URL.
func redactParams(s string) string {
	if !strings.ContainsAny(s, "?&") {
		return s
	}
	return paramRe.ReplaceAllStringFunc(s, func(m string) string {
		eq := strings.IndexByte(m, '=')
		if !secretFlag(m[1:eq]) || openValue(m[eq+1:]) {
			return m
		}
		return m[:eq+1] + Marker
	})
}

// redactKV handles name=value and name: value. Matches may nest ("args: api_key=x"), so after a harmless name
// the scan continues inside its value.
func redactKV(s string) string {
	var b strings.Builder
	copied := 0
	// The value is read only after a secret name, so a long text of harmless names is read once.
	for _, m := range kvRe.FindAllStringSubmatchIndex(s, -1) {
		if m[0] < copied {
			continue
		}
		flag := m[0] > 0 && s[m[0]-1] == '-' // --key=value
		name := s[m[2]:m[3]]
		prompt := flag && promptName(dashed(s, m[0])+name)
		if !prompt && !secretWord(name, flag) {
			continue
		}
		val := valueRe.FindString(s[m[1]:])
		if val == "" || openValue(val) || prompt && openPrompt(val) {
			continue
		}
		if prompt && val[0] != '"' && val[0] != '\'' && val[0] != '\\' {
			val = s[m[1]:proseEnd(s, m[1]+len(val))]
		}
		b.WriteString(s[copied:m[1]])
		b.WriteString(quotedMarker(val))
		copied = m[1] + len(val)
	}
	b.WriteString(s[copied:])
	return b.String()
}

// dashed returns the one or two dashes before position i.
func dashed(s string, i int) string {
	if i > 1 && s[i-2] == '-' {
		return "--"
	}
	return "-"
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
// to redactKV. The value of a prompt flag goes the same way.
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
		name := s[start:end]
		prompt := promptName(name)
		if start > 0 && isAlnum(s[start-1]) || !prompt && !secretFlag(name) {
			continue
		}
		i := end
		for i < len(s) && strings.IndexByte(" \t\r\n\"',", s[i]) >= 0 {
			i++
		}
		if i == end || i >= len(s) || flagStartRe.MatchString(s[i:]) {
			continue
		}
		var j int
		if k := closingQuote(s, i); k >= 0 {
			j = k
		} else {
			j = i
			for j < len(s) && strings.IndexByte(" \t\r\n\"'", s[j]) < 0 {
				j++
			}
		}
		v := s[i:j]
		if v == "" || openValue(v) || prompt && openPrompt(v) {
			continue
		}
		config := strings.HasSuffix(strings.ToLower(name), "hordeconfig") // model, sizes, key and worker name
		if (config || prompt && strings.HasPrefix(name, "--")) && s[i-1] != '"' && s[i-1] != '\'' {
			j = proseEnd(s, j) // the quotes around a long text are often lost
		}
		b.WriteString(s[copied:i])
		b.WriteString(Marker)
		pos, copied = j, j
		list := strings.Contains(name, "key")
		for list {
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

// closingQuote returns the end of the quoted value that starts at i, or -1 when it is not quoted. An escaped quote inside
// the value does not end it.
func closingQuote(s string, i int) int {
	q := s[i-1]
	if q != '"' && q != '\'' {
		return -1
	}
	first := strings.IndexByte(s[i:], q)
	if first < 0 {
		return -1
	}
	for j := i + first; ; {
		if s[j-1] != '\\' || i > 1 && s[i-2] == '\\' {
			return j
		}
		k := strings.IndexByte(s[j+1:], q)
		if k < 0 {
			return i + first
		}
		j += 1 + k
	}
}

// proseEnd is the end of an unquoted text of several words that goes on at i: the next flag, quote or line end. An
// apostrophe inside a word is part of the text.
func proseEnd(s string, i int) int {
	word := func() {
		for i < len(s) && (strings.IndexByte(" \t\r\n\"'", s[i]) < 0 || s[i] == '\'' && i+1 < len(s) && isLetter(s[i+1])) {
			i++
		}
	}
	word()
	for i < len(s) {
		k := i
		for k < len(s) && (s[k] == ' ' || s[k] == '\t') {
			k++
		}
		if k == i || k >= len(s) || strings.IndexByte("-\r\n\"'", s[k]) >= 0 {
			return i
		}
		i = k
		word()
	}
	return i
}
