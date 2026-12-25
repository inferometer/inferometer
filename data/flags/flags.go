// Package flags normalizes an engine launch command line into canonical config keys
// using the flag_map of data/engines/<engine>.yaml (docs/BENCHMARK_SPEC.md §2.4).
//
// Privacy: model paths are reduced to their basename (key "model_file"); secrets (api keys,
// tokens, passwords), hosts and ports are never recorded; only an allow-list of environment
// variables is kept.
//
// Two readers share one tokenizer and walk. Normalize fills engine.flags in a run. ParseLaunch (launch.go) lists the
// settings of a stored command for the public launch list.
package flags

import (
	"cmp"
	"fmt"
	"maps"
	"path"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/inferometer/inferometer/data"
)

// EngineFlagSpec is the flag-normalization view of an engine manifest.
type EngineFlagSpec struct {
	ID              string
	Binaries        map[string]bool // launcher words skipped as positionals (lowercase, no extension)
	PositionalModel bool
	FlagMap         map[string]string
	Negations       map[string]string
	Fixed           map[string]string // flag -> "key=value"
	ValueTypes      map[string]string // canonical key -> bool|int|float|string|path
	Repeatable      map[string]bool
	Ignore          map[string]bool
	EnvMap          map[string]string
	Implies         map[string]string
	Drafting        data.DraftingRule
}

// SpecFromEngine builds a spec from a catalog engine manifest.
func SpecFromEngine(e *data.Engine) EngineFlagSpec {
	s := EngineFlagSpec{
		ID: e.ID, PositionalModel: e.PositionalModel,
		FlagMap: e.FlagMap, Negations: e.Negations, Fixed: e.Fixed, ValueTypes: e.ValueTypes,
		EnvMap: e.EnvMap, Implies: e.Implies, Drafting: e.Drafting,
		Binaries: map[string]bool{}, Repeatable: map[string]bool{}, Ignore: map[string]bool{},
	}
	for _, b := range e.Binaries {
		s.Binaries[binName(b)] = true
	}
	for _, k := range e.Repeatable {
		s.Repeatable[k] = true
	}
	for _, k := range e.Ignore {
		s.Ignore[k] = true
	}
	return s
}

// SpecFor loads the embedded catalog and returns the spec for an engine id.
func SpecFor(engineID string) (EngineFlagSpec, error) {
	c, err := data.Load()
	if err != nil {
		return EngineFlagSpec{}, fmt.Errorf("load catalog: %w", err)
	}
	e, ok := c.Engine(engineID)
	if !ok {
		return EngineFlagSpec{}, fmt.Errorf("unknown engine %q", engineID)
	}
	return SpecFromEngine(e), nil
}

var (
	envRE       = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*=`)
	numRE       = regexp.MustCompile(`^-\d+(\.\d+)?$`)
	pythonRE    = regexp.MustCompile(`^python[0-9.]*$`)
	secretRE    = regexp.MustCompile(`(?i)(key|token|password|passwd|secret|auth|cert)`)
	continueRE  = regexp.MustCompile("[\\\\^`]\r?\n")
	hostRE      = regexp.MustCompile(`(?i)(host|port|addr|origins|path|dir|home)`)
	envKeepPref = []string{"CUDA_", "HIP_", "ROCR_", "HSA_", "GGML_", "LLAMA_", "OLLAMA_", "VLLM_", "SGLANG_", "GPU_", "NCCL_", "MLX_", "TORCH_", "OMP_", "KMP_"}
)

func binName(s string) string {
	s = strings.ToLower(basename(s))
	for _, ext := range []string{".exe", ".py", ".sh", ".cmd", ".bat"} {
		s = strings.TrimSuffix(s, ext)
	}
	return s
}

func basename(p string) string {
	p = strings.TrimRight(p, "/\\")
	if i := strings.LastIndexAny(p, "/\\"); i >= 0 {
		p = p[i+1:]
	}
	return p
}

// Tokenize splits a command line shell-style: whitespace separated, single and double quotes,
// backslash escapes before whitespace/quotes/backslash outside quotes, line continuations.
// Backslashes elsewhere are literal so Windows paths survive.
func Tokenize(s string) []string {
	s = continueRE.ReplaceAllString(s, " ")
	var toks []string
	var cur strings.Builder
	in := false
	rs := []rune(s)
	for i := 0; i < len(rs); i++ {
		r := rs[i]
		switch {
		case r == '\'':
			in = true
			for i++; i < len(rs) && rs[i] != '\''; i++ {
				cur.WriteRune(rs[i])
			}
		case r == '"':
			in = true
			for i++; i < len(rs) && rs[i] != '"'; i++ {
				if rs[i] == '\\' && i+1 < len(rs) && (rs[i+1] == '"' || rs[i+1] == '\\' && i+2 < len(rs) && rs[i+2] == '"') {
					i++
				}
				cur.WriteRune(rs[i])
			}
		case r == '\\' && i+1 < len(rs) && (rs[i+1] == ' ' || rs[i+1] == '"' || rs[i+1] == '\'' || rs[i+1] == '\\'):
			in = true
			i++
			cur.WriteRune(rs[i])
		case r == ' ' || r == '\t' || r == '\n' || r == '\r':
			if in {
				toks = append(toks, cur.String())
				cur.Reset()
				in = false
			}
		default:
			in = true
			cur.WriteRune(r)
		}
	}
	if in {
		toks = append(toks, cur.String())
	}
	return toks
}

func looksLikeFlag(t string) bool {
	return len(t) > 1 && t[0] == '-' && !numRE.MatchString(t)
}

func parseBool(s string) (bool, bool) {
	switch strings.ToLower(s) {
	case "1", "true", "on", "yes", "enabled", "enable":
		return true, true
	case "0", "false", "off", "no", "disabled", "disable":
		return false, true
	}
	return false, false
}

func isBoolWord(s string) bool {
	_, ok := parseBool(s)
	return ok || strings.EqualFold(s, "auto")
}

// convert types a raw value according to a spec type; values that do not parse stay strings.
func convert(typ, v string) any {
	switch typ {
	case "bool":
		if b, ok := parseBool(v); ok {
			return b
		}
		return strings.ToLower(v) // e.g. "auto"
	case "int":
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	case "float":
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			return f
		}
	case "path":
		return basename(v)
	}
	return v
}

func infer(v string) any {
	if n, err := strconv.Atoi(v); err == nil {
		return n
	}
	if b, ok := parseBool(v); ok && (v == "true" || v == "false") {
		return b
	}
	return v
}

type state struct {
	spec  EngineFlagSpec
	flags map[string]any
	extra map[string]any
}

func (st *state) set(key string, val any) {
	if st.spec.Repeatable[key] {
		l, _ := st.flags[key].([]string)
		st.flags[key] = append(l, fmt.Sprint(val))
		return
	}
	st.flags[key] = val
	if key == "kv_cache_type" { // ollama: one setting for both K and V
		st.flags["kv_cache_type_k"], st.flags["kv_cache_type_v"] = val, val
	}
}

// env keeps an environment variable that is not in the spec when its name is on the allow-list.
func (st *state) env(name, val string) {
	if keepEnv(name) {
		st.extra["env:"+name] = val
	}
}

func keepEnv(name string) bool {
	for _, p := range envKeepPref {
		if strings.HasPrefix(name, p) && !secretRE.MatchString(name) && !hostRE.MatchString(name) {
			return true
		}
	}
	return false
}

// argKind says how the spec classified one flag or environment assignment.
type argKind uint8

const (
	argUnknown argKind = iota // not in the spec
	argMapped                 // flag_map or env_map: key is the canonical key
	argOff                    // negation: sets key to false
	argFixed                  // fixed: sets key to val, takes no value
	argIgnored                // ignore list
	argEnv                    // environment variable that is not in env_map
)

// arg is one flag of a command line with its value.
type arg struct {
	kind   argKind
	flag   string // as typed, or the environment variable's name
	key    string // canonical key, "" when unknown
	val    string
	hasVal bool
}

// dockerSwitches are the options of docker run that take no value.
var dockerSwitches = map[string]bool{"--rm": true, "--init": true, "-d": true, "--detach": true, "-i": true, "--interactive": true,
	"-t": true, "--tty": true, "-it": true, "-ti": true, "--privileged": true, "--read-only": true, "--no-healthcheck": true}

// walk splits a command line into its flags. arg gets every flag and environment assignment in order; positional gets
// each other word that is not a wrapper, launcher or interpreter, and whether a flag came before it. With mapFirst a
// flag that is both mapped and ignored is mapped.
func (spec EngineFlagSpec) walk(cmdline string, mapFirst bool, emit func(arg), positional func(tok string, afterFlag bool)) {
	env := func(tok string) {
		name, val, _ := strings.Cut(tok, "=")
		if key, ok := spec.EnvMap[name]; ok {
			emit(arg{kind: argMapped, flag: name, key: key, val: val, hasVal: true})
			return
		}
		emit(arg{kind: argEnv, flag: name, val: val, hasVal: true})
	}
	toks := Tokenize(cmdline)
	i := 0
	// leading wrappers and VAR=value assignments
	for ; i < len(toks); i++ {
		t := toks[i]
		if envRE.MatchString(t) {
			env(t)
		} else if t != "env" && t != "sudo" && t != "exec" {
			break
		}
	}
	// docker run [options] image: the options belong to docker, not to the engine
	if i+1 < len(toks) && (binName(toks[i]) == "docker" || binName(toks[i]) == "podman") && toks[i+1] == "run" {
		for i += 2; i < len(toks) && looksLikeFlag(toks[i]); i++ {
			name, val, hasVal := strings.Cut(toks[i], "=")
			if !hasVal && !dockerSwitches[name] && i+1 < len(toks) {
				i++
				val = toks[i]
			}
			if (name == "-e" || name == "--env") && envRE.MatchString(val) {
				env(val)
			}
		}
		i++ // the image
	}
	dashdash, seenFlag := false, false
	for ; i < len(toks); i++ {
		t := toks[i]
		if !dashdash && t == "--" {
			dashdash = true
			continue
		}
		if dashdash || !looksLikeFlag(t) {
			if envRE.MatchString(t) && !strings.ContainsAny(t, "/\\") && !dashdash {
				env(t) // env assignment after "env" or between wrappers
				continue
			}
			if pythonRE.MatchString(binName(t)) {
				if i+1 < len(toks) && toks[i+1] == "-m" {
					i += 2
				}
				continue
			}
			if !spec.Binaries[binName(t)] {
				positional(t, seenFlag)
			}
			continue
		}
		seenFlag = true
		a := arg{flag: t}
		if strings.HasPrefix(t, "--") {
			a.flag, a.val, a.hasVal = strings.Cut(t, "=")
		}
		// next takes the following token as the value.
		next := func(always bool) {
			if !a.hasVal && i+1 < len(toks) && (always || !looksLikeFlag(toks[i+1])) {
				i++
				a.val, a.hasVal = toks[i], true
			}
		}
		mapped := spec.FlagMap[a.flag] != ""
		switch {
		case spec.Ignore[a.flag] && !(mapFirst && mapped):
			a.kind = argIgnored
			next(false)
		case spec.Negations[a.flag] != "":
			a.kind, a.key = argOff, spec.Negations[a.flag]
		case spec.Fixed[a.flag] != "":
			a.kind = argFixed
			a.key, a.val, _ = strings.Cut(spec.Fixed[a.flag], "=")
			a.hasVal = true
		case mapped:
			a.kind, a.key = argMapped, spec.FlagMap[a.flag]
			switch spec.ValueTypes[a.key] {
			case "bool":
				if i+1 < len(toks) && isBoolWord(toks[i+1]) {
					next(false)
				}
			case "int", "float":
				next(false) // the number can be optional (rustingstrata --mtp [N]); "-1" is not a flag
			default:
				next(true)
			}
		default:
			next(false)
		}
		emit(a)
	}
}

// RawArg is one word or flag of a launch command with its value exactly as typed.
type RawArg struct {
	Key   string // canonical key of the engine manifest, "" when the flag is unknown or the word is positional
	Flag  string // as typed, "" for a positional word
	Value string
}

// RawArgs lists the values of a launch command unshortened, so that the client can find the model files the command
// names. The values hold paths and secrets: use them on the user's own machine only and never record them.
func RawArgs(cmdline string, spec EngineFlagSpec) []RawArg {
	var out []RawArg
	spec.walk(cmdline, true, func(a arg) {
		if a.hasVal && a.kind != argEnv && a.kind != argFixed {
			out = append(out, RawArg{Key: a.key, Flag: a.flag, Value: a.val})
		}
	}, func(tok string, _ bool) {
		out = append(out, RawArg{Value: tok})
	})
	return out
}

// Normalize turns a launch command line into canonical flags plus unknown (extra) flags.
// Unrecognized valued flags go to extra under their name without leading dashes.
func Normalize(cmdline string, spec EngineFlagSpec) (flags map[string]any, extra map[string]any) {
	st := &state{spec: spec, flags: map[string]any{}, extra: map[string]any{}}
	var model string
	spec.walk(cmdline, false, func(a arg) {
		typ := spec.ValueTypes[a.key]
		switch a.kind {
		case argEnv:
			st.env(a.flag, a.val)
		case argOff:
			st.set(a.key, false)
		case argFixed:
			st.set(a.key, convert(typ, a.val))
		case argMapped:
			switch {
			case a.hasVal:
				st.set(a.key, convert(typ, a.val))
			case typ == "bool" || typ == "int" || typ == "float":
				st.set(a.key, true)
			}
		case argUnknown:
			bare := strings.TrimLeft(a.flag, "-")
			switch {
			case secretRE.MatchString(bare):
			case a.hasVal:
				st.extra[bare] = infer(a.val)
			default:
				st.extra[bare] = true
			}
		}
	}, func(tok string, _ bool) {
		if spec.PositionalModel && model == "" {
			model = basename(tok)
		}
	})
	if model != "" {
		if _, ok := st.flags["model_file"]; !ok {
			st.flags["model_file"] = model
		}
	}
	for from, to := range spec.Implies {
		if v, ok := st.flags[from]; ok && !isOff(v) && !isAuto(v) && st.flags[to] != false {
			st.flags[to] = true
		}
	}
	// keep path-typed values basename-only even if they arrived through env
	if v, ok := st.flags["model_file"].(string); ok {
		st.flags["model_file"] = path.Base(strings.ReplaceAll(v, "\\", "/"))
	}
	return st.flags, st.extra
}

// isOff reports a value that turns a setting off: false, 0 or less, "none", "off", "disabled".
func isOff(v any) bool {
	switch x := v.(type) {
	case bool:
		return !x
	case int:
		return x <= 0
	case int64:
		return x <= 0
	case float64:
		return x <= 0
	case string:
		return x == "" || x == "0" || slices.Contains([]string{"none", "off", "disabled", "false"}, strings.ToLower(x))
	}
	return v == nil
}

// isAuto reports a value that leaves the choice to the engine.
func isAuto(v any) bool {
	s, _ := v.(string)
	return strings.EqualFold(s, "auto") || strings.EqualFold(s, "default")
}

// Drafting returns what a launch command says about speculative decoding on this engine, and which setting says so.
// The engine file decides which of its settings turn drafting on (implies) and what happens without any (drafting).
// known is false when the command leaves it open.
func Drafting(cmdline string, spec EngineFlagSpec) (on, known bool, why string) {
	if strings.TrimSpace(cmdline) == "" {
		return false, false, ""
	}
	f, extra := Normalize(cmdline, spec)
	on, known, why = DraftingSettings(f, extra, spec)
	if on || !known {
		return on, known, why
	}
	for _, t := range Tokenize(cmdline) {
		name, _, _ := strings.Cut(t, "=")
		if slices.Contains(spec.Drafting.HiddenBy, name) {
			return false, false, name
		}
	}
	return on, known, why
}

// DraftingSettings is Drafting for settings that are already normalized (engine.flags and engine.flags_extra of a run).
// Settings that were unknown when the run was made are read again with today's engine file.
func DraftingSettings(f, extra map[string]any, spec EngineFlagSpec) (on, known bool, why string) {
	all := map[string]any{}
	for k, v := range extra {
		if key := cmp.Or(spec.FlagMap["--"+k], spec.FlagMap["-"+k]); key != "" {
			all[key] = v
		}
	}
	for k, v := range f {
		all[k] = v
	}
	for _, from := range slices.Sorted(maps.Keys(spec.Implies)) {
		v, ok := all[from]
		if spec.Implies[from] == "spec_decoding" && ok && !isOff(v) && !isAuto(v) && all["spec_decoding"] != false {
			return true, true, from
		}
	}
	if all["spec_decoding"] == true {
		return true, true, "spec_decoding"
	}
	for _, set := range spec.Drafting.OffWhen {
		if len(set) > 0 && !slices.ContainsFunc(set, func(k string) bool { v, ok := all[k]; return !ok || !isOff(v) }) {
			return false, true, strings.Join(set, ", ")
		}
	}
	return false, spec.Drafting.Default == "off", ""
}
