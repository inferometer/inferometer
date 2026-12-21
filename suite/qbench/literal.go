package qbench

import (
	"bytes"
	"math"
	"strconv"
	"strings"
	"unicode/utf16"
	"unicode/utf8"
)

// This file implements the subset of Python's ast.literal_eval needed by the CRUXEval and
// custom-code graders: constants (None/True/False, numbers, strings, bytes), lists, tuples,
// dicts and sets, with Python equality (including numeric bool/int/float/complex equality and
// unordered dict/set comparison). Anything outside that subset fails to parse, which makes
// CRUXEval fall back to its whitespace-insensitive string comparison exactly like qbench.py.

type litKind uint8

const (
	litNone litKind = iota
	litBool
	litInt
	litFloat
	litComplex
	litStr
	litBytes
	litList
	litTuple
	litDict
	litSet
)

type litPair struct {
	k, v litValue
}

type litValue struct {
	kind  litKind
	b     bool
	i     int64
	f     float64
	re    float64
	im    float64
	s     string
	bytes []byte
	list  []litValue
	dict  []litPair
}

func litInteger(n int64) litValue { return litValue{kind: litInt, i: n} }

// ParseLiteral parses a Python literal constant. It returns false when s is not a literal
// expression accepted by ast.literal_eval (arithmetic other than a numeric sum with a
// complex term, names/calls, comprehensions, ...).
func ParseLiteral(s string) (litValue, bool) {
	p := &litParser{s: s}
	p.skipSpace()
	v, ok := p.parseExpr()
	if !ok {
		return litValue{}, false
	}
	p.skipSpace()
	if p.pos != len(p.s) {
		return litValue{}, false
	}
	return v, true
}

type litParser struct {
	s   string
	pos int
}

func (p *litParser) skipSpace() {
	for p.pos < len(p.s) {
		switch p.s[p.pos] {
		case ' ', '\t', '\n', '\r', '\f', '\v':
			p.pos++
		default:
			return
		}
	}
}

func (p *litParser) peek() byte {
	if p.pos >= len(p.s) {
		return 0
	}
	return p.s[p.pos]
}

func (p *litParser) parseExpr() (litValue, bool) {
	v, ok := p.parseUnary()
	if !ok {
		return litValue{}, false
	}
	for {
		p.skipSpace()
		if p.pos >= len(p.s) || (p.s[p.pos] != '+' && p.s[p.pos] != '-') {
			return v, true
		}
		op := p.s[p.pos]
		p.pos++
		w, ok := p.parseUnary()
		if !ok || !isNumericLit(v) || !isNumericLit(w) || (v.kind != litComplex && w.kind != litComplex) {
			return litValue{}, false
		}
		ar, ai, _ := numParts(v)
		br, bi, _ := numParts(w)
		if op == '-' {
			br, bi = -br, -bi
		}
		v = litValue{kind: litComplex, re: ar + br, im: ai + bi}
	}
}

func isNumericLit(v litValue) bool {
	switch v.kind {
	case litBool, litInt, litFloat, litComplex:
		return true
	}
	return false
}

func numParts(v litValue) (re, im float64, ok bool) {
	switch v.kind {
	case litBool:
		if v.b {
			return 1, 0, true
		}
		return 0, 0, true
	case litInt:
		return float64(v.i), 0, true
	case litFloat:
		return v.f, 0, true
	case litComplex:
		return v.re, v.im, true
	}
	return 0, 0, false
}

func (p *litParser) parseUnary() (litValue, bool) {
	p.skipSpace()
	switch p.peek() {
	case '+':
		p.pos++
		v, ok := p.parseUnary()
		if !ok || (v.kind != litInt && v.kind != litFloat && v.kind != litComplex) {
			return litValue{}, false
		}
		return v, true
	case '-':
		p.pos++
		v, ok := p.parseUnary()
		if !ok || (v.kind != litInt && v.kind != litFloat && v.kind != litComplex) {
			return litValue{}, false
		}
		switch v.kind {
		case litInt:
			return litInteger(-v.i), true
		case litFloat:
			return litValue{kind: litFloat, f: -v.f}, true
		case litComplex:
			return litValue{kind: litComplex, re: -v.re, im: -v.im}, true
		default:
			return litValue{}, false
		}
	}
	return p.parseAtom()
}

func (p *litParser) parseAtom() (litValue, bool) {
	p.skipSpace()
	c := p.peek()
	switch {
	case c == '(':
		return p.parseParen()
	case c == '[':
		return p.parseList()
	case c == '{':
		return p.parseBrace()
	case c == '\'' || c == '"':
		return p.parseString(false, false)
	case c == 'b' || c == 'B':
		if p.pos+1 < len(p.s) && (p.s[p.pos+1] == '\'' || p.s[p.pos+1] == '"') {
			p.pos++
			return p.parseString(true, false)
		}
	case c == 'r' || c == 'R':
		if p.pos+1 < len(p.s) && (p.s[p.pos+1] == '\'' || p.s[p.pos+1] == '"') {
			p.pos++
			return p.parseString(false, true)
		}
	}
	if isIdentStart(c) {
		start := p.pos
		for p.pos < len(p.s) && isIdentCont(p.s[p.pos]) {
			p.pos++
		}
		word := p.s[start:p.pos]
		switch word {
		case "None":
			return litValue{kind: litNone}, true
		case "True":
			return litValue{kind: litBool, b: true}, true
		case "False":
			return litValue{kind: litBool}, true
		case "set":
			// ast.literal_eval accepts set() as the empty set.
			p.skipSpace()
			if p.peek() != '(' {
				return litValue{}, false
			}
			p.pos++
			p.skipSpace()
			if p.peek() != ')' {
				return litValue{}, false
			}
			p.pos++
			return litValue{kind: litSet}, true
		}
		return litValue{}, false
	}
	if isDigit(c) || (c == '.' && p.pos+1 < len(p.s) && isDigit(p.s[p.pos+1])) {
		return p.parseNumber()
	}
	return litValue{}, false
}

func isIdentStart(c byte) bool {
	return c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}
func isIdentCont(c byte) bool { return isIdentStart(c) || isDigit(c) }
func isDigit(c byte) bool     { return c >= '0' && c <= '9' }

func (p *litParser) parseNumber() (litValue, bool) {
	start := p.pos
	for p.pos < len(p.s) && (isDigit(p.s[p.pos]) || p.s[p.pos] == '_') {
		p.pos++
	}
	hasDot := false
	if p.pos < len(p.s) && p.s[p.pos] == '.' {
		hasDot = true
		p.pos++
		for p.pos < len(p.s) && (isDigit(p.s[p.pos]) || p.s[p.pos] == '_') {
			p.pos++
		}
	}
	hasExp := false
	if p.pos < len(p.s) && (p.s[p.pos] == 'e' || p.s[p.pos] == 'E') {
		save := p.pos
		p.pos++
		if p.pos < len(p.s) && (p.s[p.pos] == '+' || p.s[p.pos] == '-') {
			p.pos++
		}
		if p.pos >= len(p.s) || !isDigit(p.s[p.pos]) {
			p.pos = save
		} else {
			hasExp = true
			for p.pos < len(p.s) && (isDigit(p.s[p.pos]) || p.s[p.pos] == '_') {
				p.pos++
			}
		}
	}
	complexSuffix := false
	if p.pos < len(p.s) && (p.s[p.pos] == 'j' || p.s[p.pos] == 'J') {
		complexSuffix = true
		p.pos++
	}
	raw := strings.ReplaceAll(p.s[start:p.pos], "_", "")
	if complexSuffix {
		body := strings.TrimSuffix(strings.TrimSuffix(raw, "j"), "J")
		if body == "" {
			return litValue{}, false
		}
		f, err := strconv.ParseFloat(body, 64)
		if err != nil {
			return litValue{}, false
		}
		return litValue{kind: litComplex, im: f}, true
	}
	if hasDot || hasExp {
		f, err := strconv.ParseFloat(raw, 64)
		if err != nil {
			return litValue{}, false
		}
		return litValue{kind: litFloat, f: f}, true
	}
	n, err := strconv.ParseInt(raw, 10, 64)
	if err != nil {
		// Python ints are arbitrary precision; fall back to float only when it is exact.
		f, ferr := strconv.ParseFloat(raw, 64)
		if ferr != nil || math.Trunc(f) != f {
			return litValue{}, false
		}
		return litValue{kind: litFloat, f: f}, true
	}
	return litInteger(n), true
}

func (p *litParser) parseString(bytesLit, raw bool) (litValue, bool) {
	quote := p.peek()
	if quote != '\'' && quote != '"' {
		return litValue{}, false
	}
	p.pos++
	var sb strings.Builder
	var bb []byte
	appendStr := func(s string) {
		if bytesLit {
			bb = append(bb, []byte(s)...)
		} else {
			sb.WriteString(s)
		}
	}
	for p.pos < len(p.s) {
		c := p.s[p.pos]
		if c == quote {
			p.pos++
			if bytesLit {
				return litValue{kind: litBytes, bytes: bb}, true
			}
			return litValue{kind: litStr, s: sb.String()}, true
		}
		if c == '\n' || c == '\r' {
			return litValue{}, false
		}
		if c == '\\' {
			p.pos++
			if p.pos >= len(p.s) {
				return litValue{}, false
			}
			esc := p.s[p.pos]
			if raw {
				appendStr("\\")
				appendStr(string(esc))
				p.pos++
				continue
			}
			p.pos++
			out, ok := p.parseEscape(esc, bytesLit)
			if !ok {
				return litValue{}, false
			}
			appendStr(out)
			continue
		}
		if bytesLit {
			if c >= 0x80 {
				return litValue{}, false
			}
			bb = append(bb, c)
			p.pos++
			continue
		}
		r, size := utf8.DecodeRuneInString(p.s[p.pos:])
		if r == utf8.RuneError && size == 1 {
			return litValue{}, false
		}
		sb.WriteRune(r)
		p.pos += size
	}
	return litValue{}, false
}

func (p *litParser) parseEscape(esc byte, bytesLit bool) (string, bool) {
	switch esc {
	case '\\', '\'', '"':
		return string(esc), true
	case 'n':
		return "\n", true
	case 'r':
		return "\r", true
	case 't':
		return "\t", true
	case 'b':
		return "\b", true
	case 'f':
		return "\f", true
	case 'a':
		return "\a", true
	case 'v':
		return "\v", true
	case '\n':
		return "", true // line continuation
	case 'x':
		if p.pos+2 > len(p.s) {
			return "", false
		}
		v, err := strconv.ParseUint(p.s[p.pos:p.pos+2], 16, 8)
		if err != nil {
			return "", false
		}
		p.pos += 2
		if bytesLit {
			return string([]byte{byte(v)}), true
		}
		return string(rune(v)), true
	case 'u', 'U':
		n := 4
		if esc == 'U' {
			n = 8
		}
		if bytesLit || p.pos+n > len(p.s) {
			return "", false
		}
		v, err := strconv.ParseUint(p.s[p.pos:p.pos+n], 16, 32)
		if err != nil {
			return "", false
		}
		p.pos += n
		r := rune(v)
		if utf16.IsSurrogate(r) {
			return "", false
		}
		return string(r), true
	default:
		if esc >= '0' && esc <= '7' {
			digits := string(esc)
			for len(digits) < 3 && p.pos < len(p.s) && p.s[p.pos] >= '0' && p.s[p.pos] <= '7' {
				digits += string(p.s[p.pos])
				p.pos++
			}
			v, _ := strconv.ParseUint(digits, 8, 32)
			if v > 255 {
				return "", false
			}
			if bytesLit {
				return string([]byte{byte(v)}), true
			}
			return string(rune(v)), true
		}
		// Unknown escapes keep the backslash (matching Python's lenient string parsing).
		return "\\" + string(esc), true
	}
}

func (p *litParser) parseParen() (litValue, bool) {
	p.pos++ // (
	p.skipSpace()
	if p.peek() == ')' {
		p.pos++
		return litValue{kind: litTuple}, true
	}
	first, ok := p.parseExpr()
	if !ok {
		return litValue{}, false
	}
	p.skipSpace()
	if p.peek() == ')' {
		p.pos++
		return first, true
	}
	if p.peek() != ',' {
		return litValue{}, false
	}
	p.pos++
	vals := []litValue{first}
	for {
		p.skipSpace()
		if p.peek() == ')' {
			p.pos++
			return litValue{kind: litTuple, list: vals}, true
		}
		v, ok := p.parseExpr()
		if !ok {
			return litValue{}, false
		}
		vals = append(vals, v)
		p.skipSpace()
		if p.peek() == ',' {
			p.pos++
			continue
		}
		if p.peek() == ')' {
			p.pos++
			return litValue{kind: litTuple, list: vals}, true
		}
		return litValue{}, false
	}
}

func (p *litParser) parseList() (litValue, bool) {
	p.pos++ // [
	vals := []litValue{}
	for {
		p.skipSpace()
		if p.peek() == ']' {
			p.pos++
			return litValue{kind: litList, list: vals}, true
		}
		v, ok := p.parseExpr()
		if !ok {
			return litValue{}, false
		}
		vals = append(vals, v)
		p.skipSpace()
		if p.peek() == ',' {
			p.pos++
			continue
		}
		if p.peek() == ']' {
			p.pos++
			return litValue{kind: litList, list: vals}, true
		}
		return litValue{}, false
	}
}

func (p *litParser) parseBrace() (litValue, bool) {
	p.pos++ // {
	p.skipSpace()
	if p.peek() == '}' {
		p.pos++
		return litValue{kind: litDict}, true
	}
	first, ok := p.parseExpr()
	if !ok {
		return litValue{}, false
	}
	p.skipSpace()
	if p.peek() == ':' {
		p.pos++
		val, ok := p.parseExpr()
		if !ok {
			return litValue{}, false
		}
		dict := []litPair{{k: first, v: val}}
		for {
			p.skipSpace()
			if p.peek() == '}' {
				p.pos++
				return litValue{kind: litDict, dict: dict}, true
			}
			if p.peek() != ',' {
				return litValue{}, false
			}
			p.pos++
			p.skipSpace()
			if p.peek() == '}' {
				p.pos++
				return litValue{kind: litDict, dict: dict}, true
			}
			k, ok := p.parseExpr()
			if !ok {
				return litValue{}, false
			}
			p.skipSpace()
			if p.peek() != ':' {
				return litValue{}, false
			}
			p.pos++
			v, ok := p.parseExpr()
			if !ok {
				return litValue{}, false
			}
			dict = dictSet(dict, k, v)
		}
	}
	// set literal (one or more elements)
	vals := []litValue{first}
	for {
		p.skipSpace()
		if p.peek() == '}' {
			p.pos++
			return litValue{kind: litSet, list: vals}, true
		}
		if p.peek() != ',' {
			return litValue{}, false
		}
		p.pos++
		p.skipSpace()
		if p.peek() == '}' {
			p.pos++
			return litValue{kind: litSet, list: vals}, true
		}
		v, ok := p.parseExpr()
		if !ok {
			return litValue{}, false
		}
		vals = append(vals, v)
	}
}

func dictSet(dict []litPair, k, v litValue) []litPair {
	for i := range dict {
		if LiteralEqual(dict[i].k, k) {
			dict[i].v = v
			return dict
		}
	}
	return append(dict, litPair{k: k, v: v})
}

// LiteralEqual compares two parsed Python literals using Python == semantics for the supported
// types: bools are numbers (True == 1), int/float/complex compare numerically, containers compare
// recursively, dicts/sets ignore order, and list != tuple.
func LiteralEqual(a, b litValue) bool {
	aNum, bNum := isNumericLit(a), isNumericLit(b)
	if aNum || bNum {
		if !aNum || !bNum {
			return false
		}
		ar, ai, _ := numParts(a)
		br, bi, _ := numParts(b)
		return ar == br && ai == bi
	}
	if a.kind != b.kind {
		return false
	}
	switch a.kind {
	case litNone:
		return true
	case litStr:
		return a.s == b.s
	case litBytes:
		return bytes.Equal(a.bytes, b.bytes)
	case litList, litTuple:
		if len(a.list) != len(b.list) {
			return false
		}
		for i := range a.list {
			if !LiteralEqual(a.list[i], b.list[i]) {
				return false
			}
		}
		return true
	case litDict:
		if len(a.dict) != len(b.dict) {
			return false
		}
		used := make([]bool, len(b.dict))
		for _, ap := range a.dict {
			found := false
			for j, bp := range b.dict {
				if used[j] {
					continue
				}
				if LiteralEqual(ap.k, bp.k) && LiteralEqual(ap.v, bp.v) {
					used[j] = true
					found = true
					break
				}
			}
			if !found {
				return false
			}
		}
		// Every pair in b is matched because lengths are equal and `used` has one mark per pair.
		return true
	case litSet:
		if len(a.list) != len(b.list) {
			return false
		}
		// Python sets deduplicate equal elements; mimic by comparing unique collections.
		au := uniqueLits(a.list)
		bu := uniqueLits(b.list)
		if len(au) != len(bu) {
			return false
		}
		used := make([]bool, len(bu))
		for _, x := range au {
			found := false
			for j, y := range bu {
				if used[j] {
					continue
				}
				if LiteralEqual(x, y) {
					used[j] = true
					found = true
					break
				}
			}
			if !found {
				return false
			}
		}
		return true
	}
	return false
}

func uniqueLits(xs []litValue) []litValue {
	var out []litValue
	for _, x := range xs {
		dup := false
		for _, y := range out {
			if LiteralEqual(x, y) {
				dup = true
				break
			}
		}
		if !dup {
			out = append(out, x)
		}
	}
	return out
}
