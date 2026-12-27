// Package maker finds out who made a quantized model file, from what the file or the engine says about it. It never looks at folder names:
// those are the owner's own.
package maker

import (
	"net/url"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

const maxLen = 64

// Clean returns a name as it can be recorded, "" when it is empty or no name: a path, an address, a login.
func Clean(s string) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > maxLen || strings.ContainsAny(s, `/\@:~`) || strings.ContainsFunc(s, func(r rune) bool { return !unicode.IsPrint(r) }) {
		return ""
	}
	return s
}

// Typed returns a name that the user typed as it can be recorded: any words, in one line, at most 64 characters.
func Typed(s string) string {
	s = strings.Map(func(r rune) rune {
		if r == utf8.RuneError || unicode.IsControl(r) {
			return ' '
		}
		return r
	}, s)
	r := []rune(strings.Join(strings.Fields(s), " "))
	return strings.TrimSpace(string(r[:min(len(r), maxLen)]))
}

// FromGGUF reads general.quantized_by. When general.repo_url is a Hugging Face account of the same name, the account's spelling is used
// ("ISTA DASLab" is ISTA-DASLab), so that the name equals the one in a repo id. The address alone is not used: it may name the original model.
func FromGGUF(kv map[string]any) string {
	by, _ := kv["general.quantized_by"].(string)
	if by = Clean(by); by == "" {
		return ""
	}
	link, _ := kv["general.repo_url"].(string)
	if u, err := url.Parse(link); err == nil && hubHost[strings.ToLower(u.Host)] {
		if org, _, _ := strings.Cut(strings.Trim(u.Path, "/"), "/"); plain(org) == plain(by) && Clean(org) != "" {
			return org
		}
	}
	return by
}

var hubHost = map[string]bool{"huggingface.co": true, "www.huggingface.co": true, "hf.co": true}

// plain keeps the letters and digits of a name.
func plain(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return unicode.ToLower(r)
		}
		return -1
	}, s)
}

var (
	repoRE   = regexp.MustCompile(`^([A-Za-z0-9][\w.-]*)/[A-Za-z0-9][\w.-]*$`)
	hubTagRE = regexp.MustCompile(`^(?:hf\.co|huggingface\.co)/([A-Za-z0-9][\w.-]*)/[A-Za-z0-9][\w.-]*(?::[\w.-]+)?$`)
)

// folders are first parts of an "org/name" that are most likely a relative path the engine was started with.
var folders = map[string]bool{"model": true, "models": true, "weights": true, "checkpoint": true, "checkpoints": true, "ckpt": true, "ckpts": true,
	"gguf": true, "ggufs": true, "quant": true, "quants": true, "llm": true, "llms": true, "local": true, "home": true, "mnt": true, "data": true, "tmp": true,
	"root": true, "users": true, "workspace": true, "app": true, "hf": true, "huggingface": true, "hub": true, "cache": true, "download": true, "downloads": true,
	"output": true, "outputs": true, "lmstudio": true, "ollama": true}

// FromRepo returns the account of a Hugging Face repo id that an engine reports, "" when it looks like a file or a folder.
func FromRepo(repo string) string {
	m := repoRE.FindStringSubmatch(repo)
	if m == nil || strings.HasSuffix(strings.ToLower(repo), ".gguf") {
		return ""
	}
	return Publisher(m[1])
}

// FromTag returns the account in a model tag of the form hf.co/org/name:quant (Ollama).
func FromTag(tag string) string {
	if m := hubTagRE.FindStringSubmatch(tag); m != nil {
		return Publisher(m[1])
	}
	return ""
}

// IsLogin reports whether a name is the login name or the home folder of the person who runs the client. A file or an engine may carry it, but it
// is not theirs to publish.
func IsLogin(name string, own ...string) bool {
	for _, s := range own {
		if plain(s) != "" && plain(s) == plain(name) {
			return true
		}
	}
	return false
}

// Publisher cleans the account name an engine reports.
func Publisher(s string) string {
	if folders[strings.ToLower(strings.TrimSpace(s))] {
		return ""
	}
	return Clean(s)
}
