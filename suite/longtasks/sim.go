package longtasks

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"unicode"
)

// The simulated processor of "faults" and "cheaper": 8 registers, 64 memory cells, at most maxLines instructions in a
// program and a fixed number of steps in a run.

const (
	memCells = 64
	maxLines = 400
)

type opcode uint8

const (
	opSet opcode = iota
	opAdd
	opSub
	opAnd
	opOr
	opXor
	opMin
	opMax
	opShl
	opShr
	opMul
	opLd
	opSt
	opJmp
	opJlt
	opJge
	opJeq
	opJne
	opEnd
)

type opInfo struct {
	code opcode
	args int
	cost int
}

var ops = map[string]opInfo{
	"set": {opSet, 2, 1}, "add": {opAdd, 3, 1}, "sub": {opSub, 3, 1}, "and": {opAnd, 3, 1}, "or": {opOr, 3, 1}, "xor": {opXor, 3, 1},
	"min": {opMin, 3, 1}, "max": {opMax, 3, 1}, "shl": {opShl, 3, 1}, "shr": {opShr, 3, 1}, "mul": {opMul, 3, 3}, "ld": {opLd, 3, 4}, "st": {opSt, 3, 4},
	"jmp": {opJmp, 1, 2}, "jlt": {opJlt, 3, 2}, "jge": {opJge, 3, 2}, "jeq": {opJeq, 3, 2}, "jne": {opJne, 3, 2}, "end": {opEnd, 0, 0},
}

// value is a register (reg >= 0) or a number.
type value struct {
	reg int
	num int64
}

type instr struct {
	opInfo
	a    [3]value
	jump int // where a jump goes
}

var (
	labelRE = regexp.MustCompile(`^([a-z_][a-z0-9_]{0,30}):(.*)$`)
	regRE   = regexp.MustCompile(`^r[0-7]$`)
	valRE   = regexp.MustCompile(`^(?:r[0-7]|-?[0-9]{1,9})$`)
)

// space is white space as the prototype's language sees it.
func space(r rune) bool { return unicode.IsSpace(r) || r >= 0x1c && r <= 0x1f }

func trim(s string) string { return strings.TrimFunc(s, space) }

// first returns the first n characters of s.
func first(s string, n int) string {
	for i := range s {
		if n--; n < 0 {
			return s[:i]
		}
	}
	return s
}

// fields splits at runs of commas and white space. Unlike strings.Fields it keeps an empty first or last field.
func fields(s string) []string {
	var out []string
	start, gap := 0, false
	for i, r := range s {
		sep := space(r) || r == ','
		if sep && !gap {
			out = append(out, s[start:i])
		} else if !sep && gap {
			start = i
		}
		gap = sep
	}
	if gap {
		return append(out, "")
	}
	return append(out, s[start:])
}

// parse reads a program. The error texts are shown to the model.
func parse(src string) ([]instr, error) {
	var code [][]string
	labels := map[string]int{}
	for _, ln := range strings.Split(src, "\n") {
		for _, comment := range []string{"#", "//", ";"} {
			ln, _, _ = strings.Cut(ln, comment)
		}
		if ln = strings.ToLower(trim(ln)); ln == "" {
			continue
		}
		if m := labelRE.FindStringSubmatch(ln); m != nil {
			labels[m[1]] = len(code)
			ln = strings.TrimLeftFunc(m[2], space)
		}
		if ln != "" {
			code = append(code, fields(trim(first(ln, 200))))
		}
		if len(code) > maxLines {
			return nil, fmt.Errorf("more than %d instructions", maxLines)
		}
	}
	prog := make([]instr, len(code))
	for i, p := range code {
		op, ok := ops[p[0]]
		if !ok {
			return nil, fmt.Errorf(`unknown instruction "%s"`, first(p[0], 20))
		}
		if len(p)-1 != op.args {
			return nil, fmt.Errorf(`wrong number of values in "%s"`, first(strings.Join(p, " "), 60))
		}
		in, a := instr{opInfo: op}, p[1:]
		if op.code >= opJmp && op.code <= opJne {
			to, ok := labels[a[len(a)-1]]
			if !ok {
				return nil, fmt.Errorf(`unknown label "%s"`, first(a[len(a)-1], 20))
			}
			in.jump, a = to, a[:len(a)-1]
		} else if len(a) > 0 && !regRE.MatchString(a[0]) {
			return nil, fmt.Errorf(`"%s" is not a register`, first(a[0], 20))
		}
		for k, x := range a {
			if !valRE.MatchString(x) {
				return nil, fmt.Errorf(`"%s" is not a register or number`, first(x, 20))
			}
			if x[0] == 'r' {
				in.a[k] = value{reg: int(x[1] - '0')}
			} else {
				n, _ := strconv.ParseInt(x, 10, 64)
				in.a[k] = value{reg: -1, num: n}
			}
		}
		prog[i] = in
	}
	return prog, nil
}

type memory [memCells]int64

// run carries out a program on a copy of mem, for at most limit steps.
func run(prog []instr, mem *memory, limit int) (memory, int, error) {
	m, cost := *mem, 0
	var reg [8]int64
	get := func(v value) int64 {
		if v.reg >= 0 {
			return reg[v.reg]
		}
		return v.num
	}
	pc := 0
	for range limit {
		if pc >= len(prog) || prog[pc].code == opEnd {
			return m, cost, nil
		}
		in := &prog[pc]
		pc++
		cost += in.cost
		switch in.code {
		case opSet:
			reg[in.a[0].reg] = get(in.a[1])
			continue
		case opLd, opSt:
			at := get(in.a[1]) + get(in.a[2])
			if at < 0 || at >= memCells {
				return m, cost, fmt.Errorf("memory address %d is outside 0 to %d", at, memCells-1)
			}
			if in.code == opLd {
				reg[in.a[0].reg] = m[at]
			} else {
				m[at] = get(in.a[0])
			}
			continue
		case opJmp:
			pc = in.jump
			continue
		case opJlt, opJge, opJeq, opJne:
			a, b := get(in.a[0]), get(in.a[1])
			if in.code == opJlt && a < b || in.code == opJge && a >= b || in.code == opJeq && a == b || in.code == opJne && a != b {
				pc = in.jump
			}
			continue
		}
		a, b := get(in.a[1]), get(in.a[2]) // both fit in 32 bits, so no result below overflows 64
		var x int64
		switch in.code {
		case opAdd:
			x = a + b
		case opSub:
			x = a - b
		case opAnd:
			x = a & b
		case opOr:
			x = a | b
		case opXor:
			x = a ^ b
		case opMin:
			x = min(a, b)
		case opMax:
			x = max(a, b)
		case opShl:
			x = a << min(max(b, 0), 31)
		case opShr:
			x = a >> min(max(b, 0), 31)
		case opMul:
			x = a * b
		}
		reg[in.a[0].reg] = int64(int32(x))
	}
	return m, cost, fmt.Errorf("does not stop within %d instructions", limit)
}

// tests are the memories a program is tried on and the cells that count.
type tests struct {
	Cells    []int    `json:"cells"`
	Memories []memory `json:"memories"`
	want     []memory // by test; only Cells are compared
}

// expect runs a program that is known to be right.
func (t *tests) expect(src string) (want []memory, cost int) {
	prog, err := parse(src)
	for i := range t.Memories {
		var m memory
		var c int
		if err == nil {
			m, c, err = run(prog, &t.Memories[i], 5000)
		}
		want, cost = append(want, m), max(cost, c)
	}
	if err != nil {
		panic("longtasks: a program of the suite is broken: " + err.Error())
	}
	return want, cost
}

// firstWrong returns the first counting cell of test i that differs from what it should be, or -1.
func (t *tests) firstWrong(i int, m *memory) int {
	for _, c := range t.Cells {
		if m[c] != t.want[i][c] {
			return c
		}
	}
	return -1
}
