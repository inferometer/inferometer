// Package flags normalizes an engine launch command line into canonical config keys
// using the flag_map of data/engines/<engine>.yaml (docs/BENCHMARK_SPEC.md §2.4).
//
// Privacy: model paths are reduced to their basename (key "model_file"); secrets (api keys,
// tokens, passwords), hosts and ports are never recorded; only an allow-list of environment
// variables is kept.
package flags

import (
	"fmt"
	"path"
	"regexp"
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
}

// SpecFromEngine builds a spec from a catalog engine manifest.
func SpecFromEngine(e *data.Engine) EngineFlagSpec {
	s := EngineFlagSpec{
		ID: e.ID, PositionalModel: e.PositionalModel,
		FlagMap: e.FlagMap, Negations: e.Negations, Fixed: e.Fixed, ValueTypes: e.ValueTypes,
		EnvMap: e.EnvMap, Implies: e.Implies,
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

func (st *state) env(tok string) {
	name, val, _ := strings.Cut(tok, "=")
	if key, ok := st.spec.EnvMap[name]; ok {
		st.set(key, convert(st.spec.ValueTypes[key], val))
		return
	}
	for _, p := range envKeepPref {
		if strings.HasPrefix(name, p) && !secretRE.MatchString(name) && !hostRE.MatchString(name) {
			st.extra["env:"+name] = val
			return
		}
	}
}

// Normalize turns a launch command line into canonical flags plus unknown (extra) flags.
// Unrecognized valued flags go to extra under their name without leading dashes.
func Normalize(cmdline string, spec EngineFlagSpec) (flags map[string]any, extra map[string]any) {
	st := &state{spec: spec, flags: map[string]any{}, extra: map[string]any{}}
	toks := Tokenize(cmdline)
	i := 0
	// leading wrappers and VAR=value assignments
	for ; i < len(toks); i++ {
		t := toks[i]
		switch {
		case envRE.MatchString(t):
			st.env(t)
		case t == "env" || t == "sudo" || t == "exec":
		default:
			goto body
		}
	}
body:
	var model string
	dashdash := false
	for ; i < len(toks); i++ {
		t := toks[i]
		if !dashdash && t == "--" {
			dashdash = true
			continue
		}
		if dashdash || !looksLikeFlag(t) {
			if envRE.MatchString(t) && !strings.ContainsAny(t, "/\\") && !dashdash {
				st.env(t) // env assignment after "env" or between wrappers
				continue
			}
			if pythonRE.MatchString(binName(t)) {
				if i+1 < len(toks) && toks[i+1] == "-m" {
					i += 2
				}
				continue
			}
			if spec.Binaries[binName(t)] {
				continue
			}
			if spec.PositionalModel && model == "" {
				model = basename(t)
			}
			continue
		}
		name, val, hasVal := t, "", false
		if strings.HasPrefix(t, "--") {
			if k, v, ok := strings.Cut(t, "="); ok {
				name, val, hasVal = k, v, true
			}
		}
		// peek returns the next token as a value candidate.
		next := func(always bool) (string, bool) {
			if i+1 < len(toks) && (always || !looksLikeFlag(toks[i+1])) {
				i++
				return toks[i], true
			}
			return "", false
		}
		switch {
		case spec.Ignore[name]:
			if !hasVal {
				next(false)
			}
		case spec.Negations[name] != "":
			st.set(spec.Negations[name], false)
		case spec.Fixed[name] != "":
			k, v, _ := strings.Cut(spec.Fixed[name], "=")
			st.set(k, convert(spec.ValueTypes[k], v))
		case spec.FlagMap[name] != "":
			key := spec.FlagMap[name]
			typ := spec.ValueTypes[key]
			if typ == "bool" {
				switch {
				case hasVal:
					st.set(key, convert(typ, val))
				case i+1 < len(toks) && isBoolWord(toks[i+1]):
					i++
					st.set(key, convert(typ, toks[i]))
				default:
					st.set(key, true)
				}
				break
			}
			if !hasVal {
				v, ok := next(true)
				if !ok {
					break
				}
				val = v
			}
			st.set(key, convert(typ, val))
		default:
			bare := strings.TrimLeft(name, "-")
			if secretRE.MatchString(bare) {
				if !hasVal {
					next(false)
				}
				break
			}
			if !hasVal {
				if v, ok := next(false); ok {
					val, hasVal = v, true
				}
			}
			if hasVal {
				st.extra[bare] = infer(val)
			} else {
				st.extra[bare] = true
			}
		}
	}
	if model != "" {
		if _, ok := st.flags["model_file"]; !ok {
			st.flags["model_file"] = model
		}
	}
	for from, to := range spec.Implies {
		if v, ok := st.flags[from]; ok && v != false {
			st.flags[to] = true
		}
	}
	// keep path-typed values basename-only even if they arrived through env
	if v, ok := st.flags["model_file"].(string); ok {
		st.flags["model_file"] = path.Base(strings.ReplaceAll(v, "\\", "/"))
	}
	return st.flags, st.extra
}
