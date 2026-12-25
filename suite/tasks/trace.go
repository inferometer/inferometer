package tasks

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// trace: random small Python-like programs plus the interpreter that defines the answer.

type traceFamily struct{}

func init() { Register(traceFamily{}) }

func (traceFamily) Name() string { return "trace" }

// Grade keeps the pre-1.9 strict comparison; use GradeAt for a versioned grade.
func (traceFamily) Grade(it Item, out string) bool { return (traceFamily{}).GradeAt(1, 8, it, out) }

// GradeAt applies the whitespace-insensitive comparison from suite 1.9 only. Suite 1.8 and earlier
// compare the normalized strings exactly, so replaying an old run gives exactly the old score.
func (traceFamily) GradeAt(major, minor int, it Item, out string) bool {
	got, ok := ExtractFinal(out)
	if !ok || got == "" {
		return false
	}
	if major > 1 || (major == 1 && minor >= 9) {
		return normalizeTrace(got) == normalizeTrace(it.Answer)
	}
	return Normalize(got) == Normalize(it.Answer)
}

// ---- AST ----

// expr kinds: 'n' number, 'v' variable, 'b' binary op, 'i' list index (wrapped mod len), 'l' len(list)
type expr struct {
	k    byte
	n    int64
	name string
	op   string
	l, r *expr
}

type cond struct {
	l, r *expr
	op   string
}

// stmt kinds: assign, aug, append, setidx, for, if, print, printlist
type stmt struct {
	k         string
	name      string
	op        string // aug: "+" or "-"; for: loop var is name
	e         *expr  // value / index-wrapped expression
	idx       *expr  // setidx index
	n         int    // for: range count
	c         *cond
	body, els []stmt
}

var (
	errOverflow = errors.New("trace: overflow")
	errSteps    = errors.New("trace: step limit")
	errRuntime  = errors.New("trace: runtime error")
)

const (
	traceMaxAbs   = int64(1) << 50
	traceMaxSteps = 20000
)

type env struct {
	vars  map[string]int64
	lists map[string][]int64
	steps int
	stmts int // executed statements; each loop round counts as one
	out   []string
}

func floorMod(a, b int64) int64 {
	m := a % b
	if m != 0 && (m < 0) != (b < 0) {
		m += b
	}
	return m
}

func floorDiv(a, b int64) int64 {
	q := a / b
	if a%b != 0 && (a < 0) != (b < 0) {
		q--
	}
	return q
}

func (e *env) eval(x *expr) (int64, error) {
	e.steps++
	if e.steps > traceMaxSteps {
		return 0, errSteps
	}
	switch x.k {
	case 'n':
		return x.n, nil
	case 'v':
		v, ok := e.vars[x.name]
		if !ok {
			return 0, errRuntime
		}
		return v, nil
	case 'l':
		l, ok := e.lists[x.name]
		if !ok {
			return 0, errRuntime
		}
		return int64(len(l)), nil
	case 'i':
		l, ok := e.lists[x.name]
		if !ok || len(l) == 0 {
			return 0, errRuntime
		}
		i, err := e.eval(x.l)
		if err != nil {
			return 0, err
		}
		return l[floorMod(i, int64(len(l)))], nil
	case 'b':
		a, err := e.eval(x.l)
		if err != nil {
			return 0, err
		}
		b, err := e.eval(x.r)
		if err != nil {
			return 0, err
		}
		var v int64
		switch x.op {
		case "+":
			v = a + b
		case "-":
			v = a - b
		case "*":
			v = a * b
		case "%":
			if b == 0 {
				return 0, errRuntime
			}
			v = floorMod(a, b)
		case "//":
			if b == 0 {
				return 0, errRuntime
			}
			v = floorDiv(a, b)
		default:
			return 0, errRuntime
		}
		if v > traceMaxAbs || v < -traceMaxAbs {
			return 0, errOverflow
		}
		return v, nil
	}
	return 0, errRuntime
}

func (e *env) cond(c *cond) (bool, error) {
	a, err := e.eval(c.l)
	if err != nil {
		return false, err
	}
	b, err := e.eval(c.r)
	if err != nil {
		return false, err
	}
	switch c.op {
	case "<":
		return a < b, nil
	case ">":
		return a > b, nil
	case "==":
		return a == b, nil
	case "!=":
		return a != b, nil
	case "<=":
		return a <= b, nil
	case ">=":
		return a >= b, nil
	}
	return false, errRuntime
}

func (e *env) run(block []stmt) error {
	for i := range block {
		s := &block[i]
		e.steps++
		e.stmts++
		if e.steps > traceMaxSteps {
			return errSteps
		}
		switch s.k {
		case "assign", "aug":
			v, err := e.eval(s.e)
			if err != nil {
				return err
			}
			if s.k == "aug" {
				cur, ok := e.vars[s.name]
				if !ok {
					return errRuntime
				}
				if s.op == "+" {
					v = cur + v
				} else {
					v = cur - v
				}
				if v > traceMaxAbs || v < -traceMaxAbs {
					return errOverflow
				}
			}
			e.vars[s.name] = v
		case "append":
			v, err := e.eval(s.e)
			if err != nil {
				return err
			}
			e.lists[s.name] = append(e.lists[s.name], v)
		case "setidx":
			l := e.lists[s.name]
			if len(l) == 0 {
				return errRuntime
			}
			i, err := e.eval(s.idx)
			if err != nil {
				return err
			}
			v, err := e.eval(s.e)
			if err != nil {
				return err
			}
			l[floorMod(i, int64(len(l)))] = v
		case "for":
			for it := 0; it < s.n; it++ {
				e.stmts++
				e.vars[s.name] = int64(it)
				if err := e.run(s.body); err != nil {
					return err
				}
			}
		case "if":
			ok, err := e.cond(s.c)
			if err != nil {
				return err
			}
			if ok {
				err = e.run(s.body)
			} else {
				err = e.run(s.els)
			}
			if err != nil {
				return err
			}
		case "print":
			v, err := e.eval(s.e)
			if err != nil {
				return err
			}
			e.out = append(e.out, strconv.FormatInt(v, 10))
		case "printlist":
			e.out = append(e.out, fmtList(e.lists[s.name]))
		default:
			return errRuntime
		}
	}
	return nil
}

func fmtList(l []int64) string {
	parts := make([]string, len(l))
	for i, v := range l {
		parts[i] = strconv.FormatInt(v, 10)
	}
	return "[" + strings.Join(parts, ", ") + "]"
}

// runProgram interprets a program and returns the printed lines.
func runProgram(p []stmt) ([]string, error) {
	e := &env{vars: map[string]int64{}, lists: map[string][]int64{}}
	if err := e.run(p); err != nil {
		return nil, err
	}
	return e.out, nil
}

// ---- rendering ----

func renderExpr(x *expr, top bool) string {
	switch x.k {
	case 'n':
		return strconv.FormatInt(x.n, 10)
	case 'v':
		return x.name
	case 'l':
		return "len(" + x.name + ")"
	case 'i':
		return x.name + "[(" + renderExpr(x.l, true) + ") % len(" + x.name + ")]"
	}
	s := renderExpr(x.l, false) + " " + x.op + " " + renderExpr(x.r, false)
	if top {
		return s
	}
	return "(" + s + ")"
}

func renderBlock(sb *strings.Builder, block []stmt, ind int) {
	pad := strings.Repeat("    ", ind)
	for _, s := range block {
		switch s.k {
		case "assign":
			fmt.Fprintf(sb, "%s%s = %s\n", pad, s.name, renderExpr(s.e, true))
		case "aug":
			fmt.Fprintf(sb, "%s%s %s= %s\n", pad, s.name, s.op, renderExpr(s.e, true))
		case "append":
			fmt.Fprintf(sb, "%s%s.append(%s)\n", pad, s.name, renderExpr(s.e, true))
		case "setidx":
			fmt.Fprintf(sb, "%s%s[(%s) %% len(%s)] = %s\n", pad, s.name, renderExpr(s.idx, true), s.name, renderExpr(s.e, true))
		case "for":
			fmt.Fprintf(sb, "%sfor %s in range(%d):\n", pad, s.name, s.n)
			renderBlock(sb, s.body, ind+1)
		case "if":
			fmt.Fprintf(sb, "%sif %s %s %s:\n", pad, renderExpr(s.c.l, true), s.c.op, renderExpr(s.c.r, true))
			renderBlock(sb, s.body, ind+1)
			if len(s.els) > 0 {
				fmt.Fprintf(sb, "%selse:\n", pad)
				renderBlock(sb, s.els, ind+1)
			}
		case "print":
			fmt.Fprintf(sb, "%sprint(%s)\n", pad, renderExpr(s.e, true))
		case "printlist":
			fmt.Fprintf(sb, "%sprint(%s)\n", pad, s.name)
		}
	}
}

// ---- generator ----

type tgen struct {
	r     *RNG
	ints  []string
	lists []string
	d     int
}

func (g *tgen) leaf(scope []string) *expr {
	switch c := g.r.Intn(10); {
	case c < 4:
		return &expr{k: 'n', n: int64(g.r.Range(1, 9))}
	case c < 8:
		return &expr{k: 'v', name: pick(g.r, scope)}
	case c < 9:
		return &expr{k: 'l', name: pick(g.r, g.lists)}
	default:
		return &expr{k: 'i', name: pick(g.r, g.lists), l: &expr{k: 'v', name: pick(g.r, scope)}}
	}
}

func (g *tgen) expr(depth int, scope []string) *expr {
	if depth == 0 || g.r.Chance(20) {
		return g.leaf(scope)
	}
	switch g.r.Intn(6) {
	case 0, 1:
		return &expr{k: 'b', op: "+", l: g.expr(depth-1, scope), r: g.expr(depth-1, scope)}
	case 2:
		return &expr{k: 'b', op: "-", l: g.expr(depth-1, scope), r: g.expr(depth-1, scope)}
	case 3:
		return &expr{k: 'b', op: "*", l: g.expr(depth-1, scope), r: &expr{k: 'n', n: int64(g.r.Range(2, 4))}}
	case 4:
		return &expr{k: 'b', op: "%", l: g.expr(depth-1, scope), r: &expr{k: 'n', n: int64(g.r.Range(2, 7))}}
	default:
		return &expr{k: 'b', op: "//", l: g.expr(depth-1, scope), r: &expr{k: 'n', n: int64(g.r.Range(2, 5))}}
	}
}

var cmpOps = []string{"<", ">", "==", "!=", "<=", ">="}
var loopVars = []string{"i", "j", "k"}

func (g *tgen) block(n, loopDepth, mult int, scope []string) []stmt {
	maxLoop := 1
	if g.d >= 3 {
		maxLoop = 2
	}
	var out []stmt
	for len(out) < n {
		var s stmt
		switch c := g.r.Intn(100); {
		case c < 25:
			s = stmt{k: "assign", name: pick(g.r, g.ints), e: g.expr(2, scope)}
		case c < 45:
			s = stmt{k: "aug", name: pick(g.r, g.ints), op: pick(g.r, []string{"+", "-"}), e: g.expr(1, scope)}
		case c < 55:
			s = stmt{k: "append", name: pick(g.r, g.lists), e: g.expr(2, scope)}
		case c < 65:
			s = stmt{k: "setidx", name: pick(g.r, g.lists), idx: g.expr(1, scope), e: g.expr(2, scope)}
		case c < 82:
			s = stmt{k: "if", c: &cond{l: g.expr(1, scope), op: pick(g.r, cmpOps), r: g.expr(1, scope)}}
			s.body = g.block(g.r.Range(1, 2), loopDepth+10, mult, scope) // +10: no loops inside if bodies
			if g.r.Chance(50) {
				s.els = g.block(g.r.Range(1, 2), loopDepth+10, mult, scope)
			}
		default:
			if loopDepth >= maxLoop || mult*2 > 24 {
				continue
			}
			cnt := g.r.Range(2, 5)
			for mult*cnt > 24 {
				cnt--
			}
			v := loopVars[loopDepth]
			inner := append(append([]string(nil), scope...), v)
			bn := g.r.Range(1, 3)
			if g.d >= 3 {
				bn = g.r.Range(2, 4)
			}
			s = stmt{k: "for", name: v, n: cnt, body: g.block(bn, loopDepth+1, mult*cnt, inner)}
		}
		out = append(out, s)
	}
	return out
}

func (g *tgen) program() []stmt {
	var p []stmt
	for _, v := range g.ints {
		p = append(p, stmt{k: "assign", name: v, e: &expr{k: 'n', n: int64(g.r.Range(0, 9))}})
	}
	for _, l := range g.lists {
		for i := 0; i < 3; i++ {
			p = append(p, stmt{k: "append", name: l, e: &expr{k: 'n', n: int64(g.r.Range(0, 9))}})
		}
	}
	p = append(p, g.block(3+2*g.d, 0, 1, g.ints)...)
	p = append(p, stmt{k: "print", e: &expr{k: 'v', name: g.ints[0]}})
	if g.d >= 2 {
		p = append(p, stmt{k: "print", e: g.expr(1, g.ints)})
	}
	for _, l := range g.lists {
		p = append(p, stmt{k: "printlist", name: l})
	}
	return p
}

// initial assignments/appends are rendered with the same renderer (append of a constant per element).

func (traceFamily) Generate(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	g := &tgen{r: r, d: d, ints: []string{"a", "b", "c"}, lists: []string{"xs"}}
	if d >= 3 {
		g.ints = append(g.ints, "x")
	}
	if d >= 4 {
		g.lists = append(g.lists, "ys")
	}
	var prog []stmt
	var out []string
	for try := 0; try < 200; try++ {
		prog = g.program()
		o, err := runProgram(prog)
		if err == nil && len(o) > 0 {
			out = o
			break
		}
		prog = nil
	}
	if prog == nil { // practically unreachable deterministic fallback
		prog = []stmt{{k: "assign", name: "a", e: &expr{k: 'n', n: 1}}, {k: "print", e: &expr{k: 'v', name: "a"}}}
		out = []string{"1"}
		g.ints, g.lists = []string{"a"}, nil
	}
	var sb strings.Builder
	renderInit(&sb, prog, len(g.ints), len(g.lists))
	prompt := "What does the following Python program print?\n\n```python\n" + sb.String() + "```\n\n" +
		fmt.Sprintf("The program prints %d line(s). Think step by step, then finish with `Final answer: <answer>` where <answer> is the printed lines in order, separated by ` | ` (for example `5 | [1, 2, 3]`).", len(out))
	return Item{Family: "trace", Difficulty: d, Prompt: prompt, Answer: strings.Join(out, " | "), MaxTokens: 384}
}

// renderInit renders the program, collapsing the leading list-initialising appends into list literals.
func renderInit(sb *strings.Builder, prog []stmt, nInts, nLists int) {
	i := 0
	for ; i < nInts; i++ {
		fmt.Fprintf(sb, "%s = %d\n", prog[i].name, prog[i].e.n)
	}
	for l := 0; l < nLists; l++ {
		var vals []string
		for j := 0; j < 3; j++ {
			vals = append(vals, strconv.FormatInt(prog[i].e.n, 10))
			i++
		}
		fmt.Fprintf(sb, "%s = [%s]\n", prog[i-1].name, strings.Join(vals, ", "))
	}
	renderBlock(sb, prog[i:], 0)
}
