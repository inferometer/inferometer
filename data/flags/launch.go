package flags

import (
	"regexp"
	"strconv"
	"strings"

	"github.com/inferometer/inferometer/data"
)

// Markers stand in for a value that is not published.
const (
	MarkerFile    = "file"    // a file or folder
	MarkerHidden  = "hidden"  // free text that could say anything about the machine
	MarkerUnknown = "unknown" // the command is a template and the value was not recorded
)

// Setting is one launch setting. Flag, Value and State are safe to publish; Raw is not.
type Setting struct {
	Key   string // canonical key of the engine manifest; for a flag the manifest does not know, the flag without dashes
	Flag  string // the engine's own spelling, as typed, or the environment variable's name
	Value string // the value as typed, a marker, or "" for a bare switch
	State string // the value in one form for every spelling: "on"/"off" for switches, plain numbers
	Raw   string // exact value for telling two launches apart; it can hold paths, so it must never leave the server
}

// Launch is a parsed launch command.
type Launch struct {
	Settings []Setting
	Backend  string // backend named by the command itself (koboldcpp --usevulkan), "" when it names none
	// Exact is false when part of the command was not understood: a stray word, an unknown environment variable or an
	// unfilled {template} value. Such a launch can be shown, but it must not be compared setting by setting.
	Exact bool
}

var (
	flagNameRE    = regexp.MustCompile(`^(--?)?[A-Za-z][A-Za-z0-9_-]{0,47}$`)
	numberRE      = regexp.MustCompile(`^-?\d{1,9}(\.\d{1,6})?$`)
	placeholderRE = regexp.MustCompile(`^\{[a-z_]+\}$`)
	fileRE        = regexp.MustCompile(`[/~]|\\[A-Za-z0-9]|\.[A-Za-z][A-Za-z0-9]{1,11}$`)
	// typeRE is a numbered option word: a data type (q8, bf16, float16, e4m3), a device (CUDA0, ROCm1).
	typeRE      = regexp.MustCompile(`^((b?f|fp|b?float|u?int|i?q|turbo)\d{1,2}|e\dm\d|(cuda|rocm|hip|vulkan|sycl|metal|gpu)\d{1,2})$`)
	digitsRE    = regexp.MustCompile(`^\d{1,9}k?$`)
	kiloRE      = regexp.MustCompile(`^(\d{1,6})[kK]$`) // "32k" tokens
	dottedRE    = regexp.MustCompile(`\d+\.\d+\.\d+`)   // addresses
	wordSplitRE = regexp.MustCompile(`[^A-Za-z0-9]+`)
	modelWordRE = regexp.MustCompile(`(?i)\.(gguf|strata|basalt|safetensors)$`)
)

// privateWords mark a flag or variable that is about access, addresses, people or logs. None of them is an
// inference setting.
var privateWords = map[string]bool{"host": true, "hostname": true, "port": true, "addr": true, "address": true, "bind": true,
	"origin": true, "origins": true, "url": true, "endpoint": true, "uds": true, "ssl": true, "cert": true, "certfile": true,
	"keyfile": true, "key": true, "keys": true, "token": true, "password": true, "passwd": true, "secret": true, "auth": true,
	"api": true, "user": true, "username": true, "login": true, "email": true, "log": true, "logs": true}

func isPrivate(s string) bool {
	for _, w := range wordSplitRE.Split(strings.ToLower(s), -1) {
		if privateWords[w] {
			return true
		}
	}
	return false
}

// ParseLaunch lists the inference settings of a launch command. It drops what does not affect inference (names.Skip,
// names.IgnoreFlags, the engine's ignore list, addresses, secrets, logs) and publishes a value only when it is a
// number, a switch, or built from the option words in names.PublicWords. Everything else becomes a marker.
func ParseLaunch(cmdline string, spec EngineFlagSpec, names data.Settings) Launch {
	l := Launch{Exact: true}
	words := make(map[string]bool, len(names.PublicWords))
	for _, w := range names.PublicWords {
		words[w] = true
	}
	ignore := make(map[string]bool, len(names.IgnoreFlags))
	for _, f := range names.IgnoreFlags {
		ignore[f] = true
	}
	at := map[string]int{}
	add := func(s Setting) {
		i, dup := at[s.Key]
		switch {
		case !dup:
			at[s.Key] = len(l.Settings)
			l.Settings = append(l.Settings, s)
		case spec.Repeatable[s.Key]:
			o := &l.Settings[i]
			o.Raw += "\n" + s.Raw
			if o.Value == MarkerHidden || s.Value == MarkerHidden || len(o.Value)+len(s.Value) > 80 {
				o.Value = MarkerHidden
			} else {
				o.Value += "," + s.Value
			}
			o.State = o.Value
		default: // the last one wins, as in every engine's parser
			l.Settings[i] = s
		}
	}
	model := false
	spec.walk(cmdline, true, func(a arg) {
		key, typ := a.key, spec.ValueTypes[a.key]
		switch a.kind {
		case argIgnored:
			return
		case argEnv:
			if !keepEnv(a.flag) || isPrivate(a.flag) {
				l.Exact = l.Exact && isPrivate(a.flag)
				return
			}
			key = "env:" + a.flag
		case argUnknown:
			key = strings.TrimLeft(a.flag, "-")
			if ignore[key] || isPrivate(key) {
				return
			}
		case argOff:
			a.val, a.hasVal, typ = "", false, "off"
		}
		if key == "backend" {
			l.Backend = strings.ToLower(a.val)
			if !words[l.Backend] {
				l.Backend = ""
			}
			return
		}
		if names.ByKey[key].Skip {
			return
		}
		if !flagNameRE.MatchString(a.flag) {
			l.Exact = false
			return
		}
		s := Setting{Key: key, Flag: a.flag}
		s.Value, s.State, s.Raw = values(typ, a.val, a.hasVal, words)
		if a.kind == argFixed {
			s.Value = "" // the flag itself takes no value
		}
		if s.Value == MarkerUnknown {
			l.Exact = false
		}
		add(s)
	}, func(tok string, afterFlag bool) {
		switch {
		case spec.PositionalModel && !model:
			model = true
		case afterFlag && !modelWordRE.MatchString(tok):
			l.Exact = false
		}
	})
	return l
}

// values returns the publishable value, its uniform state and the exact value.
func values(typ, v string, hasVal bool, words map[string]bool) (value, state, raw string) {
	if typ == "off" {
		return "", "off", "off"
	}
	if !hasVal {
		return "", "on", "on"
	}
	if placeholderRE.MatchString(v) {
		return MarkerUnknown, MarkerUnknown, v
	}
	if numberRE.MatchString(v) && typ != "bool" {
		f, _ := strconv.ParseFloat(v, 64)
		n := strconv.FormatFloat(f, 'f', -1, 64)
		return v, n, n
	}
	if m := kiloRE.FindStringSubmatch(v); m != nil && typ == "int" {
		n, _ := strconv.Atoi(m[1])
		s := strconv.Itoa(n * 1024)
		return v, s, s
	}
	if b, ok := parseBool(v); ok && typ == "bool" {
		s := map[bool]string{true: "on", false: "off"}[b]
		return v, s, s
	}
	if isBoolWord(v) || strings.EqualFold(v, "none") {
		s := strings.ToLower(v)
		return v, s, s
	}
	pub := MarkerHidden
	switch {
	case typ == "path" || fileRE.MatchString(v):
		pub, v = MarkerFile, basename(v)
	case publicValue(v, words):
		pub = v
	}
	return pub, pub, v
}

// publicValue reports whether v is made only of numbers, data types, device names and known option words, such as
// "q8_0", "70,30", "ROCm0" or "exps=CPU". A list of words, not a pattern: a pattern would also let a name through.
func publicValue(v string, words map[string]bool) bool {
	if len(v) > 60 || dottedRE.MatchString(v) {
		return false
	}
	for _, w := range wordSplitRE.Split(strings.ToLower(v), -1) {
		if w != "" && !words[w] && !digitsRE.MatchString(w) && !typeRE.MatchString(w) {
			return false
		}
	}
	return true
}
