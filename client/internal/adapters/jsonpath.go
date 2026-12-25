package adapters

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"sync"

	"github.com/inferometer/inferometer/data"
)

// Simple JSON-path used by engine profiles: dot-separated keys, with optional [n] or [*] after a key
// ("engine.version", "data[0].id", "data[*].id"). The empty path is the document root.

type pathTok struct {
	key  string
	idx  int // -1: none
	star bool
}

func parsePath(p string) []pathTok {
	if p == "" {
		return nil
	}
	var out []pathTok
	for _, seg := range strings.Split(p, ".") {
		key := seg
		var rest string
		if i := strings.IndexByte(seg, '['); i >= 0 {
			key, rest = seg[:i], seg[i:]
		}
		if key != "" {
			out = append(out, pathTok{key: key, idx: -1})
		}
		for rest != "" {
			j := strings.IndexByte(rest, ']')
			if !strings.HasPrefix(rest, "[") || j < 0 {
				break
			}
			in := rest[1:j]
			rest = rest[j+1:]
			if in == "*" {
				out = append(out, pathTok{idx: -1, star: true})
			} else if n, err := strconv.Atoi(in); err == nil {
				out = append(out, pathTok{idx: n})
			}
		}
	}
	return out
}

// evalPath returns every value the path resolves to (several with [*]); nil values are dropped.
func evalPath(root any, p string) []any {
	return evalTokens(root, parsePath(p))
}

func evalTokens(root any, toks []pathTok) []any {
	cur := []any{root}
	for _, t := range toks {
		var next []any
		for _, v := range cur {
			switch {
			case t.key != "":
				if m, ok := v.(map[string]any); ok {
					if x, ok := m[t.key]; ok {
						next = append(next, x)
					}
				}
			case t.star:
				if a, ok := v.([]any); ok {
					next = append(next, a...)
				}
			default:
				if a, ok := v.([]any); ok && t.idx >= 0 && t.idx < len(a) {
					next = append(next, a[t.idx])
				}
			}
		}
		cur = next
	}
	out := cur[:0:0]
	for _, v := range cur {
		if v != nil {
			out = append(out, v)
		}
	}
	return out
}

var reCache sync.Map

func compileRe(expr string) *regexp.Regexp {
	if r, ok := reCache.Load(expr); ok {
		return r.(*regexp.Regexp)
	}
	r, err := regexp.Compile(expr)
	if err != nil {
		r = regexp.MustCompile(`$^`) // validated by data.Validate; never matches
	}
	reCache.Store(expr, r)
	return r
}

func nonEmpty(v any) bool {
	switch x := v.(type) {
	case string:
		return x != ""
	case map[string]any:
		return len(x) > 0
	case []any:
		return len(x) > 0
	case float64:
		return x != 0
	case bool:
		return x
	}
	return v != nil
}

func toFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case string:
		f, err := strconv.ParseFloat(x, 64)
		return f, err == nil
	}
	return 0, false
}

// condHolds reports whether all operators of c hold on root.
func condHolds(root any, c data.APICond) bool {
	vals := evalPath(root, c.Path)
	if c.Exists != nil && (len(vals) > 0) != *c.Exists {
		return false
	}
	if c.Equals == "" && c.Regex == "" && c.Gt == nil && !c.NonEmpty {
		return c.Exists != nil || len(vals) > 0
	}
	for _, v := range vals {
		ok := true
		if c.Equals != "" && !strings.EqualFold(fmt.Sprint(v), c.Equals) {
			ok = false
		}
		if ok && c.Regex != "" {
			s, isStr := v.(string)
			ok = isStr && compileRe(c.Regex).MatchString(s)
		}
		if ok && c.Gt != nil {
			f, isNum := toFloat(v)
			ok = isNum && f > *c.Gt
		}
		if ok && c.NonEmpty {
			ok = nonEmpty(v)
		}
		if ok {
			return true
		}
	}
	return false
}

func condsHold(root any, cs []data.APICond) bool {
	for _, c := range cs {
		if !condHolds(root, c) {
			return false
		}
	}
	return true
}

// extractValue evaluates one probe candidate. found=false means "try the next candidate".
// lookPath returns the first value at a path, also when it is null; ok is false when the path does not exist.
func lookPath(root any, p string) (any, bool) {
	toks := parsePath(p)
	if len(toks) == 0 {
		return root, true
	}
	if last := toks[len(toks)-1]; last.key != "" {
		for _, parent := range evalTokens(root, toks[:len(toks)-1]) {
			if m, ok := parent.(map[string]any); ok {
				if v, ok := m[last.key]; ok {
					return v, true
				}
			}
		}
		return nil, false
	}
	vals := evalPath(root, p)
	if len(vals) == 0 {
		return nil, false
	}
	return vals[0], true
}

func extractValue(srcs map[string]any, e data.APIExtract) (any, bool) {
	var v any
	if e.From == "" {
		if e.Value == "" {
			return nil, false
		}
		return e.Value, true
	}
	root, ok := srcs[e.From]
	if !ok {
		return nil, false
	}
	vals := evalPath(root, e.Path)
	if len(vals) == 0 {
		return nil, false
	}
	v = vals[0]
	if e.Gt != nil {
		f, ok := toFloat(v)
		return ok && f > *e.Gt, ok
	}
	switch x := v.(type) {
	case float64:
		if e.Min != nil {
			return max(x, float64(*e.Min)), true
		}
		return x, x != 0
	case string:
		return stringOps(x, e)
	}
	return v, true
}

func stringOps(s string, e data.APIExtract) (any, bool) {
	s = strings.TrimSpace(s)
	if e.StripPrefix != "" {
		s = strings.TrimPrefix(s, e.StripPrefix)
	}
	if e.Regex != "" {
		m := compileRe(e.Regex).FindStringSubmatch(s)
		if m == nil || e.Group >= len(m) {
			return nil, false
		}
		s = m[e.Group]
	}
	if len(e.Map) > 0 {
		hit := false
		for _, m := range e.Map {
			if compileRe(m.Match).MatchString(s) {
				s, hit = m.Value, true
				break
			}
		}
		if !hit {
			return nil, false
		}
	}
	if e.Basename && s != "" {
		s = baseName(s)
	}
	return s, s != ""
}

// allStrings collects every string a candidate resolves to (for list fields such as served_ids).
func allStrings(srcs map[string]any, e data.APIExtract) []string {
	if e.From == "" {
		if e.Value != "" {
			return []string{e.Value}
		}
		return nil
	}
	root, ok := srcs[e.From]
	if !ok {
		return nil
	}
	var out []string
	for _, v := range evalPath(root, e.Path) {
		if s, ok := v.(string); ok && s != "" {
			out = append(out, s)
		}
	}
	return out
}

// renderTemplate deep-copies a JSON template substituting "$var" strings. A key whose variable is
// missing or empty is dropped.
func renderTemplate(t any, vars map[string]any) (any, bool) {
	switch x := t.(type) {
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, v := range x {
			if r, ok := renderTemplate(v, vars); ok {
				out[k] = r
			}
		}
		return out, true
	case []any:
		out := make([]any, 0, len(x))
		for _, v := range x {
			if r, ok := renderTemplate(v, vars); ok {
				out = append(out, r)
			}
		}
		return out, true
	case string:
		if strings.HasPrefix(x, "$") {
			v, ok := vars[x[1:]]
			if !ok || v == "" || v == nil {
				return nil, false
			}
			return v, true
		}
	}
	return t, true
}
