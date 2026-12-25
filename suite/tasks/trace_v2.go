package tasks

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// trace, suite major 2: small Python programs. They are short, because length only costs tokens (30 of 30 programs of
// up to 20 plain statements were right for three models of 4 to 9 billion parameters), but every statement counts and
// the usual slips change the output:
//
//   - // and % of a negative number round down, not towards zero,
//   - a loop ends early with break,
//   - from difficulty 2 a slice leaves out its end, and there are two lists,
//   - from difficulty 3 an "if" stands inside an "if" inside a loop.
//
// A program is only used when making that slip, or leaving out any statement of the top level, changes what it prints.
// The interpreter is checked against python3 (TestTraceV2InPython).

type traceShape struct {
	top, steps [2]int // statements at the top level; executed statements (each loop round and each "if" counts as one)
	lines      int
	lists      int
	slice      bool // a slice must matter
	nested     bool // an "if" inside an "if" must run
}

// A 4B model wrote about 550 tokens plus 40 per executed statement, so difficulty 4 needs about 1,400 of the 2,048.
var traceShapes = [4]traceShape{
	{top: [2]int{3, 4}, steps: [2]int{8, 11}, lines: 17, lists: 1},
	{top: [2]int{4, 5}, steps: [2]int{11, 13}, lines: 21, lists: 2, slice: true},
	{top: [2]int{4, 6}, steps: [2]int{14, 17}, lines: 26, lists: 2, slice: true, nested: true},
	{top: [2]int{5, 7}, steps: [2]int{18, 21}, lines: 30, lists: 2, slice: true, nested: true},
}

const (
	traceTries  = 400000
	traceMaxVal = 999 // larger numbers test long multiplication, not tracing
	traceMaxLen = 8   // elements of a list
)

// ---------- programs ----------

// pyExpr is a number: 'n' constant, 'v' variable, 'l' len(list), 'x' list[a], or an operation on a and b.
type pyExpr struct {
	op   string
	n    int
	name string
	a, b *pyExpr
}

// pySlice is list[lo:hi], or list[::-1] when reversed. A nil bound is left out.
type pySlice struct {
	list     string
	lo, hi   *int
	reversed bool
}

type pyCond struct {
	op   string
	a, b *pyExpr
}

type pyStmt struct {
	op    string // "=", "+=", "-=", "append", "insert", "pop", "put", "slice", "range", "each", "if", "break"
	name  string // the target; for "insert", "put" and "append" the list
	list  string // "pop": the list
	n     int    // position, or number of rounds
	e     *pyExpr
	cut   pySlice
	plus  *pySlice // "slice": a second slice that is added
	cond  pyCond
	block []pyStmt
	els   []pyStmt
}

func (x *pyExpr) String() string {
	switch x.op {
	case "n":
		return strconv.Itoa(x.n)
	case "v":
		return x.name
	case "l":
		return "len(" + x.name + ")"
	case "x":
		return x.name + "[" + x.a.String() + "]"
	}
	side := func(y *pyExpr) string {
		if y.b != nil {
			return "(" + y.String() + ")"
		}
		return y.String()
	}
	return side(x.a) + " " + x.op + " " + side(x.b)
}

func (s pySlice) String() string {
	if s.reversed {
		return s.list + "[::-1]"
	}
	bound := func(p *int) string {
		if p == nil {
			return ""
		}
		return strconv.Itoa(*p)
	}
	return s.list + "[" + bound(s.lo) + ":" + bound(s.hi) + "]"
}

func pyRender(sb *strings.Builder, block []pyStmt, pad string) {
	for _, s := range block {
		line := ""
		switch s.op {
		case "=", "+=", "-=":
			line = fmt.Sprintf("%s %s %s", s.name, s.op, s.e)
		case "append":
			line = fmt.Sprintf("%s.append(%s)", s.name, s.e)
		case "insert":
			line = fmt.Sprintf("%s.insert(%d, %s)", s.name, s.n, s.e)
		case "pop":
			line = fmt.Sprintf("%s = %s.pop(%d)", s.name, s.list, s.n)
		case "put":
			line = fmt.Sprintf("%s[%d] = %s", s.name, s.n, s.e)
		case "slice":
			line = fmt.Sprintf("%s = %s", s.name, s.cut)
			if s.plus != nil {
				line += " + " + s.plus.String()
			}
		case "range":
			line = fmt.Sprintf("for %s in range(%d):", s.name, s.n)
		case "each":
			line = fmt.Sprintf("for %s in %s:", s.name, s.cut)
		case "if":
			line = fmt.Sprintf("if %s %s %s:", s.cond.a, s.cond.op, s.cond.b)
		case "break":
			line = "break"
		}
		sb.WriteString(pad + line + "\n")
		pyRender(sb, s.block, pad+"    ")
		if len(s.els) > 0 {
			sb.WriteString(pad + "else:\n")
			pyRender(sb, s.els, pad+"    ")
		}
	}
}

// ---------- interpreter ----------

// pyMachine runs a program as Python does. With a slip set it makes that mistake instead.
type pyMachine struct {
	pyVars
	steps  int
	rounds int  // of the loop
	deep   bool // an "if" inside an "if" was reached
	slip   pySlip
	tidy   bool // fail when a value or a list grows out of bounds, which Python would not do
}

// pyVars are the values of a, b, c, the loop variables i and v, and of the lists. A slice in it is never changed in place.
type pyVars struct {
	ints  [5]int
	bound [5]bool
	lists [2][]int
}

func pyInt(name string) int { return strings.Index("abciv", name) }

func pyListAt(name string) int {
	if name == "ys" {
		return 1
	}
	return 0
}

func (v *pyVars) set(name string, x int) { v.ints[pyInt(name)], v.bound[pyInt(name)] = x, true }

func (v *pyVars) list(name string) []int { return v.lists[pyListAt(name)] }

type pySlip int

const (
	slipNone  pySlip = iota
	slipRound        // // and % round towards zero
	slipBreak        // break does nothing, like pass
	slipSlice        // a slice includes its end
)

func (m *pyMachine) small(v int) bool { return !m.tidy || v <= traceMaxVal && v >= -traceMaxVal }

func (m *pyMachine) eval(x *pyExpr) (v int, ok bool) {
	switch x.op {
	case "n":
		return x.n, true
	case "v":
		return m.ints[pyInt(x.name)], m.bound[pyInt(x.name)]
	case "l":
		return len(m.list(x.name)), true
	case "x":
		i, ok := m.eval(x.a)
		l := m.list(x.name)
		if i < 0 {
			i += len(l)
		}
		if !ok || i < 0 || i >= len(l) {
			return 0, false
		}
		return l[i], true
	}
	a, ok1 := m.eval(x.a)
	b, ok2 := m.eval(x.b)
	if !ok1 || !ok2 {
		return 0, false
	}
	switch x.op {
	case "+":
		v = a + b
	case "-":
		v = a - b
	case "*":
		v = a * b
	default:
		if b == 0 {
			return 0, false
		}
		q, r := a/b, a%b
		if r != 0 && (r < 0) != (b < 0) && m.slip != slipRound {
			q, r = q-1, r+b
		}
		if v = q; x.op == "%" {
			v = r
		}
	}
	return v, m.small(v)
}

func (m *pyMachine) slice(s pySlice) []int {
	l := slices.Clone(m.list(s.list))
	if s.reversed {
		slices.Reverse(l)
		return l
	}
	at := func(p *int, open int) int {
		if p == nil {
			return open
		}
		if *p < 0 {
			return max(0, *p+len(l))
		}
		return min(*p, len(l))
	}
	lo, hi := at(s.lo, 0), at(s.hi, len(l))
	if m.slip == slipSlice {
		hi = min(hi+1, len(l))
	}
	return l[lo:max(lo, hi)]
}

// run executes a block. stop says that a break leaves the innermost loop.
func (m *pyMachine) run(block []pyStmt, ifs int) (stop, ok bool) {
	set := func(list string, l []int) bool {
		m.lists[pyListAt(list)] = l
		return !m.tidy || len(l) > 0 && len(l) <= traceMaxLen
	}
	for i := range block {
		s := &block[i]
		m.steps++
		if m.steps > 200 {
			return false, false
		}
		v := 0
		if s.e != nil {
			if v, ok = m.eval(s.e); !ok {
				return false, false
			}
		}
		l := m.list(s.name)
		ok = true
		switch s.op {
		case "=":
			m.set(s.name, v)
		case "+=", "-=":
			if s.op == "-=" {
				v = -v
			}
			v += m.ints[pyInt(s.name)]
			m.set(s.name, v)
			ok = m.small(v)
		case "append":
			ok = set(s.name, append(slices.Clone(l), v))
		case "insert":
			ok = (!m.tidy || s.n <= len(l)) && set(s.name, slices.Insert(slices.Clone(l), min(s.n, len(l)), v))
		case "put", "pop":
			if s.op == "pop" {
				l = m.list(s.list)
			}
			at := s.n
			if at < 0 {
				at += len(l)
			}
			if at < 0 || at >= len(l) {
				return false, false
			}
			l = slices.Clone(l)
			if s.op == "put" {
				l[at] = v
				m.lists[pyListAt(s.name)] = l
			} else {
				m.set(s.name, l[at])
				ok = set(s.list, slices.Delete(l, at, at+1))
			}
		case "slice":
			l = m.slice(s.cut)
			if s.plus != nil {
				l = append(l, m.slice(*s.plus)...)
			}
			ok = set(s.name, l)
		case "range", "each":
			over := m.slice(s.cut)
			if s.op == "range" {
				over = nil
				for k := 0; k < s.n; k++ {
					over = append(over, k)
				}
			}
			for _, x := range over {
				m.steps++
				m.rounds++
				m.set(s.name, x)
				stop, ok := m.run(s.block, 0)
				if !ok {
					return false, false
				}
				if stop {
					break
				}
			}
		case "if":
			m.deep = m.deep || ifs > 0
			a, ok1 := m.eval(s.cond.a)
			b, ok2 := m.eval(s.cond.b)
			if !ok1 || !ok2 {
				return false, false
			}
			yes := false
			switch s.cond.op {
			case "<":
				yes = a < b
			case ">":
				yes = a > b
			case "==":
				yes = a == b
			case "!=":
				yes = a != b
			case "<=":
				yes = a <= b
			case ">=":
				yes = a >= b
			}
			branch := s.els
			if yes {
				branch = s.block
			}
			if stop, ok := m.run(branch, ifs+1); stop || !ok {
				return stop, ok
			}
		case "break":
			return m.slip != slipBreak, true
		}
		if !ok {
			return false, false
		}
	}
	return false, true
}

// pyRun runs a program from its initial values and returns the printed values: a, b and the lists.
func pyRun(start pyVars, block []pyStmt, slip pySlip, tidy bool) (m *pyMachine, ok bool) {
	m = &pyMachine{pyVars: start, slip: slip, tidy: tidy}
	_, ok = m.run(block, 0)
	return m, ok
}

// prints reports whether two states print the same.
func (v *pyVars) printsAs(w *pyVars) bool {
	return v.ints[0] == w.ints[0] && v.ints[1] == w.ints[1] && slices.Equal(v.lists[0], w.lists[0]) && slices.Equal(v.lists[1], w.lists[1])
}

func pyList(l []int) string {
	s := make([]string, len(l))
	for i, v := range l {
		s[i] = strconv.Itoa(v)
	}
	return "[" + strings.Join(s, ", ") + "]"
}

// ---------- generator ----------

type pyGen struct {
	r           *RNG
	ints, lists []string
	shape       traceShape
}

func (g *pyGen) leaf(scope []string) *pyExpr {
	switch c := g.r.Intn(10); {
	case c < 3:
		return &pyExpr{op: "n", n: g.r.Range(2, 9)}
	case c < 7:
		return &pyExpr{op: "v", name: pick(g.r, scope)}
	case c < 9:
		at := &pyExpr{op: "n", n: pick(g.r, []int{-2, -1, 0, 1, 2})}
		if len(scope) > len(g.ints) && g.r.Chance(50) { // xs[i] in a loop
			at = &pyExpr{op: "v", name: scope[len(scope)-1]}
		}
		return &pyExpr{op: "x", name: pick(g.r, g.lists), a: at}
	}
	return &pyExpr{op: "l", name: pick(g.r, g.lists)}
}

func (g *pyGen) expr(depth int, scope []string) *pyExpr {
	if depth == 0 || g.r.Chance(15) {
		return g.leaf(scope)
	}
	a := g.expr(depth-1, scope)
	num := func(lo, hi int) *pyExpr { return &pyExpr{op: "n", n: g.r.Range(lo, hi)} }
	var x *pyExpr
	switch g.r.Intn(8) {
	case 0, 1:
		x = &pyExpr{op: "+", a: a, b: g.leaf(scope)}
	case 2, 3:
		x = &pyExpr{op: "-", a: a, b: g.leaf(scope)}
	case 4:
		x = &pyExpr{op: "*", a: a, b: num(2, 3)}
	case 5, 6:
		x = &pyExpr{op: "//", a: a, b: num(2, 5)}
	default:
		x = &pyExpr{op: "%", a: a, b: num(3, 7)}
	}
	if a.op == "n" && x.b.op == "n" || a.op == "v" && x.b.op == "v" && a.name == x.b.name { // no "7 // 2", no "i - i"
		x.a, x.b = &pyExpr{op: "v", name: pick(g.r, scope)}, num(2, 5)
	}
	return x
}

func (g *pyGen) cond(scope []string) pyCond {
	c := pyCond{op: pick(g.r, []string{"<", ">", "==", "!=", "<=", ">="}), a: &pyExpr{op: "v", name: pick(g.r, scope)}, b: g.leaf(scope)}
	for c.b.op == "v" && c.b.name == c.a.name {
		c.b = g.leaf(scope)
	}
	return c
}

func (g *pyGen) slice(list string) pySlice {
	num := func(lo, hi int) *int { n := g.r.Range(lo, hi); return &n }
	switch g.r.Intn(5) {
	case 0:
		return pySlice{list: list, reversed: true}
	case 1:
		return pySlice{list: list, lo: num(1, 2)}
	case 2:
		return pySlice{list: list, hi: num(2, 4)}
	case 3:
		return pySlice{list: list, hi: num(-2, -1)}
	}
	return pySlice{list: list, lo: num(1, 2), hi: num(3, 4)}
}

// rounds is a statement that divides something that may well be negative.
func (g *pyGen) rounds() pyStmt {
	x := &pyExpr{op: "-", a: &pyExpr{op: "v", name: pick(g.r, g.ints)}, b: g.leaf(g.ints)}
	for x.b.op == "v" && x.b.name == x.a.name {
		x.b = g.leaf(g.ints)
	}
	x = &pyExpr{op: pick(g.r, []string{"//", "%"}), a: x, b: &pyExpr{op: "n", n: g.r.Range(2, 7)}}
	if g.r.Chance(40) {
		return pyStmt{op: "append", name: pick(g.r, g.lists), e: x}
	}
	return pyStmt{op: pick(g.r, []string{"=", "+=", "-="}), name: pick(g.r, g.ints), e: x}
}

func (g *pyGen) cuts() pyStmt {
	s := pyStmt{op: "slice", name: pick(g.r, g.lists), cut: g.slice(pick(g.r, g.lists))}
	if g.r.Chance(50) {
		p := g.slice(pick(g.r, g.lists))
		s.plus = &p
	}
	return s
}

// plain is one statement without a block.
func (g *pyGen) plain(scope []string) pyStmt {
	r, list := g.r, pick(g.r, g.lists)
	switch c := r.Intn(100); {
	case c < 28:
		s := pyStmt{op: "=", name: pick(r, g.ints), e: g.expr(2, scope)}
		for s.e.op == "v" && s.e.name == s.name {
			s.e = g.expr(2, scope)
		}
		return s
	case c < 50:
		return pyStmt{op: pick(r, []string{"+=", "-="}), name: pick(r, g.ints), e: g.expr(1, scope)}
	case c < 60:
		return pyStmt{op: "append", name: list, e: g.expr(1, scope)}
	case c < 68:
		return pyStmt{op: "insert", name: list, n: r.Range(0, 2), e: g.expr(1, scope)}
	case c < 78:
		return pyStmt{op: "pop", name: pick(r, g.ints), list: list, n: r.Range(-1, 1)}
	case c < 88:
		return pyStmt{op: "put", name: list, n: pick(r, []int{-1, 0, 1, 2}), e: g.expr(1, scope)}
	}
	return g.cuts()
}

func (g *pyGen) branch(scope []string, nested bool) pyStmt {
	s := pyStmt{op: "if", cond: g.cond(scope), block: []pyStmt{g.plain(scope)}}
	if nested {
		s.block = append(s.block, g.branch(scope, false))
	}
	if g.r.Chance(50) {
		s.els = []pyStmt{g.plain(scope)}
	}
	return s
}

func (g *pyGen) loop() pyStmt {
	s := pyStmt{op: "range", name: "i", n: g.r.Range(3, 5)}
	if g.r.Chance(40) {
		s = pyStmt{op: "each", name: "v", cut: g.slice(pick(g.r, g.lists))}
	}
	scope := append(slices.Clone(g.ints), s.name)
	s.block = []pyStmt{g.plain(scope)}
	if g.shape.nested {
		s.block = append(s.block, g.branch(scope, true))
	} else if g.r.Chance(40) {
		s.block = append(s.block, g.branch(scope, false))
	}
	end := pyStmt{op: "if", cond: g.cond(scope), block: []pyStmt{{op: "break"}}}
	if g.r.Chance(30) {
		end.block = []pyStmt{g.plain(scope), {op: "break"}}
	}
	s.block = slices.Insert(s.block, g.r.Range(0, len(s.block)), end)
	return s
}

// traceV2 draws programs until one fits its difficulty.
func traceV2(seed uint64, index int) Item {
	shape := traceShapes[DifficultyFor(index)-1]
	r := NewRNG(seed)
	g := &pyGen{r: r, ints: []string{"a", "b", "c"}, lists: []string{"xs", "ys"}[:shape.lists], shape: shape}
	for try := 0; try < traceTries; try++ {
		var start pyVars
		for _, v := range g.ints {
			start.set(v, r.Range(-9, 9))
		}
		for l := range g.lists {
			for k := r.Range(3, 5); k > 0; k-- {
				start.lists[l] = append(start.lists[l], r.Range(-9, 9))
			}
		}
		body := []pyStmt{g.loop(), g.rounds()}
		if shape.slice {
			body = append(body, g.cuts())
		}
		shuffle(r, body)
		for n := r.Range(shape.top[0], shape.top[1]); len(body) < n; {
			s := g.plain(g.ints)
			if r.Chance(20) {
				s = g.branch(g.ints, false)
			}
			body = slices.Insert(body, r.Range(0, len(body)), s)
		}
		end, ok := pyRun(start, body, slipNone, true)
		if !ok || end.steps < shape.steps[0] || end.steps > shape.steps[1] || end.rounds < 2 || shape.nested && !end.deep || end.ints[0] == end.ints[1] {
			continue
		}
		idle := start.ints[0] == end.ints[0] || start.ints[1] == end.ints[1] // a printed line is still the first value
		for l := range g.lists {
			idle = idle || slices.Equal(start.lists[l], end.lists[l])
		}
		same := func(slip pySlip, block []pyStmt) bool {
			m, ok := pyRun(start, block, slip, false)
			return ok && m.printsAs(&end.pyVars)
		}
		if idle || same(slipRound, body) || same(slipBreak, body) || shape.slice && same(slipSlice, body) {
			continue
		}
		for i := range body { // every statement of the top level matters
			idle = idle || same(slipNone, slices.Delete(slices.Clone(body), i, i+1))
		}
		if idle {
			continue
		}
		var sb strings.Builder
		for _, v := range g.ints {
			fmt.Fprintf(&sb, "%s = %d\n", v, start.ints[pyInt(v)])
		}
		for l, name := range g.lists {
			fmt.Fprintf(&sb, "%s = %s\n", name, pyList(start.lists[l]))
		}
		pyRender(&sb, body, "")
		out := []string{strconv.Itoa(end.ints[0]), strconv.Itoa(end.ints[1])}
		sb.WriteString("print(a)\nprint(b)\n")
		for l, name := range g.lists {
			fmt.Fprintf(&sb, "print(%s)\n", name)
			out = append(out, pyList(end.lists[l]))
		}
		if strings.Count(sb.String(), "\n") > shape.lines {
			continue
		}
		prompt := "What does the following Python program print?\n\n```python\n" + sb.String() + "```\n\n" +
			fmt.Sprintf("The program prints %d lines. Think step by step, then finish with `Final answer: <answer>` where <answer> is the printed lines in order, separated by ` | ` (for example `5 | [1, 2, 3]`).", len(out))
		return Item{Prompt: prompt, Answer: strings.Join(out, " | ")}
	}
	// Not reached for any tested seed (TestTraceV2Shape); a fixed item keeps the function total.
	return Item{Prompt: "What does the Python program `print(1)` print?\n\nFinish with `Final answer: <answer>`.", Answer: "1"}
}
