package tasks

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// The trace programs of difficulty 3 and 4. Each template is about one thing that people and models get wrong. It draws
// numbers, runs the program in Go twice, once as Python does and once with the usual mistake, and keeps the program when
// the two outputs differ. To make a difficulty easier or harder, move a template to another line of this table or change
// the numbers at its top. A program has 8 to 22 lines and executes at most about 25 steps.
var traceTemplates = map[int][]func(*RNG) Item{
	3: {traceAlias, traceArgument, traceLoopCopy, traceText, traceDict},
	4: {traceRecursion, traceClosure, traceSorted, traceComprehension, traceSharedRows},
}

// draw returns n numbers from lo to hi.
func draw(r *RNG, n, lo, hi int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = r.Range(lo, hi)
	}
	return out
}

func distinct(xs []int) bool {
	for i, x := range xs {
		if slices.Contains(xs[:i], x) {
			return false
		}
	}
	return true
}

func mod(a, m int) int { return ((a % m) + m) % m }

// program joins lines and fills in values.
func program(format string, args ...any) string {
	return strings.TrimPrefix(fmt.Sprintf(format, args...), "\n")
}

// ---------- difficulty 3 ----------

// traceAlias: ys = xs is a second name for one list until xs is bound to a new one; xs[:] is a copy.
func traceAlias(r *RNG) Item {
	for {
		start := draw(r, r.Range(3, 4), 1, 9)
		k := draw(r, 4, 2, 9)
		i, j := r.Range(0, 1), r.Range(0, 2)
		first := r.Chance(50) // which name changes first
		run := func(copied bool) []string {
			xs := &[]int{}
			*xs = slices.Clone(start)
			ys, zs := xs, slices.Clone(start)
			if copied {
				l := slices.Clone(start)
				ys = &l
			}
			app := func(l *[]int, v int) { *l = append(*l, v) }
			if first {
				app(ys, k[0])
				(*xs)[i] = (*ys)[len(*ys)-1] - len(*xs)
			} else {
				app(xs, k[0])
				(*ys)[i] = (*xs)[len(*xs)-1] - len(*ys)
			}
			zs[j] += len(*xs)
			l := append(slices.Clone((*xs)[1:]), k[1])
			xs = &l
			app(xs, (*ys)[0]+k[2])
			(*ys)[1] = (*xs)[0] * 2
			zs = append(zs, (*ys)[len(*ys)-1]-k[3])
			return []string{pyList(*xs), pyList(*ys), pyList(zs)}
		}
		out := run(false)
		if wrong := run(true); wrong[0] == out[0] || wrong[1] == out[1] {
			continue
		}
		one, two := "ys", "xs"
		if !first {
			one, two = two, one
		}
		return traceItem(program(`
xs = %s
ys = xs
zs = xs[:]
%s.append(%d)
%s[%d] = %s[-1] - len(%s)
zs[%d] += len(xs)
xs = xs[1:] + [%d]
xs.append(ys[0] + %d)
ys[1] = xs[0] * 2
zs.append(ys[-1] - %d)
print(xs)
print(ys)
print(zs)
`, pyList(start), one, k[0], two, i, one, two, j, k[1], k[2], k[3]), out)
	}
}

// traceArgument: a function changes the list it is given, but not the number; items = items + [...] makes a new list.
func traceArgument(r *RNG) Item {
	for {
		start, k, n0 := draw(r, 3, 1, 9), draw(r, 3, 2, 6), r.Range(2, 7)
		run := func(slip bool) []string {
			xs, n := slices.Clone(start), n0
			step := func(m int) int {
				items := slices.Clone(xs)
				items = append(items, m*k[0])
				m += k[1]
				items[0] -= m
				if !slip {
					xs = slices.Clone(items)
				}
				items = append(items, m)
				items[1] += k[2]
				return items[len(items)-1] + len(items)
			}
			a := step(n)
			b := step(a - n)
			return []string{strconv.Itoa(n), strconv.Itoa(a), strconv.Itoa(b), pyList(xs)}
		}
		out := run(false)
		if slices.Equal(run(true), out) || out[1] == out[2] {
			continue
		}
		return traceItem(program(`
def step(items, n):
    items.append(n * %d)
    n += %d
    items[0] -= n
    items = items + [n]
    items[1] += %d
    return items[-1] + len(items)

xs = %s
n = %d
a = step(xs, n)
b = step(xs, a - n)
print(n)
print(a)
print(b)
print(xs)
`, k[0], k[1], k[2], pyList(start), n0), out)
	}
}

// traceLoopCopy: a list is changed while a loop goes over its copy; remove takes out the first equal element.
func traceLoopCopy(r *RNG) Item {
	for {
		start, m, t, k := draw(r, 6, 1, 14), r.Range(2, 3), r.Range(6, 9), r.Range(2, 5)
		run := func(live bool) []string {
			xs, total := slices.Clone(start), 0
			over := slices.Clone(start)
			for i := 0; i < len(over) && i < 60; i++ {
				v := over[i]
				if v%m == 0 {
					xs = slices.Delete(slices.Clone(xs), slices.Index(xs, v), slices.Index(xs, v)+1)
				} else if v > t {
					xs = append(slices.Clone(xs), v-k)
					total += len(xs)
				} else {
					total -= v
				}
				if live {
					over = xs
				}
			}
			return []string{strconv.Itoa(total), pyList(xs)}
		}
		removed, added := 0, 0
		for _, v := range start {
			if v%m == 0 {
				removed++
			} else if v > t {
				added++
			}
		}
		if removed < 2 || added < 2 || removed+added > 5 || distinct(start) {
			continue
		}
		out := run(false)
		if wrong := run(true); wrong[0] == out[0] || wrong[1] == out[1] {
			continue
		}
		return traceItem(program(`
xs = %s
total = 0
for v in xs[:]:
    if v %% %d == 0:
        xs.remove(v)
    elif v > %d:
        xs.append(v - %d)
        total += len(xs)
    else:
        total -= v
print(total)
print(xs)
`, pyList(start), m, t, k), out)
	}
}

var traceWords = []string{"lantern", "orchard", "harvest", "kitten", "marble", "bridge", "dragon", "meadow", "winter", "copper", "saddle", "pepper", "button", "garden", "velvet", "ribbon", "falcon", "thimble", "cabbage", "blanket"}

// traceText: slices of strings, forwards and backwards, and join.
func traceText(r *RNG) Item {
	rev := func(s string) string {
		b := []byte(s)
		slices.Reverse(b)
		return string(b)
	}
	for {
		s, t := pick(r, traceWords), pick(r, traceWords)
		lo, c, x := r.Range(1, 2), r.Range(2, 3), r.Range(1, 2)
		hi := lo + r.Range(2, 3)
		if s == t {
			continue
		}
		run := func(slip int) []string {
			u := s[lo:hi+slip] + t[len(t)-c:]
			var every []byte
			for i := x - 1; i < len(t); i += 2 {
				every = append(every, t[i])
			}
			v := strings.Join([]string{rev(u), string(every), strconv.Itoa(len(s + u))}, "-")
			old := v[1:2]
			w := strings.ReplaceAll(v, old, "oo"[:x])
			return []string{u, w, strconv.Itoa(strings.LastIndex(w, "-")), w[len(w)-5 : len(w)-1], old}
		}
		out := run(0)
		if wrong := run(1); wrong[1] == out[1] || strings.Count(out[1], "-") != 2 || strings.Count(rev(out[0]), out[4]) < 2 && x == 2 || out[4] == "o" {
			continue
		}
		return traceItem(program(`
s = "%s"
t = "%s"
u = s[%d:%d] + t[-%d:]
v = "-".join([u[::-1], t[%d::2], str(len(s + u))])
w = v.replace(v[1], "%s")
print(u)
print(w)
print(w.rfind("-"))
print(w[-5:-1])
`, s, t, lo, hi, c, x-1, "oo"[:x]), out[:4])
	}
}

// traceDict: get with a default, and a key that is deleted and comes back at the end.
func traceDict(r *RNG) Item {
	for {
		a, b, def, m := r.Range(2, 9), r.Range(2, 9), r.Range(1, 6), r.Range(3, 5)
		keys := make([]byte, r.Range(6, 7))
		for i := range keys {
			keys[i] = "abcd"[r.Intn(4)]
		}
		again := false
		run := func(keep bool) []string {
			order, val := []byte("ab"), map[byte]int{'a': a, 'b': b}
			gone := map[byte]bool{}
			for _, k := range keys {
				old, there := val[k]
				if !there {
					old = def
				}
				n := len(val)
				if !there {
					again = again || gone[k]
					if !keep || !gone[k] {
						order = append(order, k)
					}
				}
				if val[k] = old + n; val[k]%m == 0 {
					delete(val, k)
					gone[k] = true
					if !keep {
						order = slices.DeleteFunc(slices.Clone(order), func(c byte) bool { return c == k })
					}
				}
			}
			var vals []int
			sum := 0
			for _, k := range order {
				if v, ok := val[k]; ok {
					vals, sum = append(vals, v), sum+v
				}
			}
			return []string{strconv.Itoa(sum), strconv.Itoa(len(vals)), pyList(vals)}
		}
		out := run(false)
		if !again || slices.Equal(run(true), out) || out[1] < "3" {
			continue
		}
		return traceItem(program(`
d = {"a": %d, "b": %d}
for k in "%s":
    d[k] = d.get(k, %d) + len(d)
    if d[k] %% %d == 0:
        del d[k]
print(sum(d.values()))
print(len(d))
print(list(d.values()))
`, a, b, keys, def, m), out)
	}
}

// ---------- difficulty 4 ----------

// traceRecursion: a function with two calls of itself, and the order in which the calls end.
func traceRecursion(r *RNG) Item {
	for {
		n, base, c, k := r.Range(5, 7), r.Range(1, 2), r.Range(1, 5), r.Range(2, 3)
		x := r.Range(1, 2)
		y := x + r.Range(1, 2)
		run := func(base int) (out []string, calls int) {
			var log []int
			var f func(n int) int
			f = func(n int) int {
				calls++
				if n <= base {
					log = append(log, n)
					return n + c
				}
				a := f(n - x)
				b := f(n - y)
				if a > b {
					log = append(log, a-b)
					return a - b
				}
				return a*k + b
			}
			v := f(n)
			return []string{strconv.Itoa(v), strconv.Itoa(len(log)), pyList(log[max(0, len(log)-5):])}, calls
		}
		out, calls := run(base)
		if wrong, _ := run(base - 1); calls < 7 || calls > 13 || slices.Equal(wrong, out) || len(out[0]) > 3 {
			continue
		}
		return traceItem(program(`
log = []

def f(n):
    if n <= %d:
        log.append(n)
        return n + %d
    a = f(n - %d)
    b = f(n - %d)
    if a > b:
        log.append(a - b)
        return a - b
    return a * %d + b

print(f(%d))
print(len(log))
print(log[-5:])
`, base, c, x, y, k, n), out)
	}
}

// traceClosure: each call of make has its own total, a second name shares it, and lambdas made in a loop all see the
// last value of the loop variable.
func traceClosure(r *RNG) Item {
	for {
		s, t, p, n := draw(r, 2, 1, 9), draw(r, 2, 2, 4), draw(r, 5, 1, 5), r.Range(3, 4)
		run := func(slip bool) []string {
			maker := func(total, step int) func(int) int {
				return func(x int) int { total += x * step; return total }
			}
			f, g := maker(s[0], t[0]), maker(s[1], t[1])
			a := f(p[0])
			b := g(a - p[1])
			h := f
			if slip {
				h = maker(s[0], t[0])
			}
			c := h(p[2]) - g(1)
			var last []int
			for j := 0; j < 3; j++ {
				i := n - 1
				if slip {
					i = j
				}
				last = append(last, (f(1)+j)*i)
			}
			return []string{strconv.Itoa(a), strconv.Itoa(b), strconv.Itoa(c), pyList(last)}
		}
		out := run(false)
		if wrong := run(true); wrong[2] == out[2] || wrong[3] == out[3] {
			continue
		}
		return traceItem(program(`
def make(total, step):
    def add(x):
        nonlocal total
        total += x * step
        return total
    return add

f = make(%d, %d)
g = make(%d, %d)
a = f(%d)
b = g(a - %d)
h = f
c = h(%d) - g(1)
fs = []
for i in range(%d):
    fs.append(lambda j: (f(1) + j) * i)
print(a)
print(b)
print(c)
print([fs[j](j) for j in range(3)])
`, s[0], t[0], s[1], t[1], p[0], p[1], p[2], n), out)
	}
}

// traceSorted: sorted keeps the order of equal keys, also with reverse=True.
func traceSorted(r *RNG) Item {
	for {
		xs, m, k := draw(r, 7, 11, 49), r.Range(3, 5), r.Range(1, 3)
		if !distinct(xs) {
			continue
		}
		run := func(slip bool) []string {
			by := func(l []int, key func(int) int, reverse bool) []int {
				l = slices.Clone(l)
				if slip { // equal keys in the order of their values
					slices.Sort(l)
					if reverse {
						slices.Reverse(l)
					}
				}
				slices.SortStableFunc(l, func(a, b int) int {
					if reverse {
						a, b = b, a
					}
					return key(a) - key(b)
				})
				return l
			}
			ys := by(xs, func(v int) int { return v % m }, false)
			zs := by(ys[k:], func(v int) int { return v / 10 }, true)
			return []string{strconv.Itoa(slices.Index(ys, zs[0])), strconv.Itoa(zs[1] - ys[len(ys)-2]), pyList(ys), pyList(zs)}
		}
		out, wrong := run(false), run(true)
		if wrong[2] == out[2] || wrong[3] == out[3] || out[0] == "0" {
			continue
		}
		return traceItem(program(`
xs = %s

def tens(v):
    return v // 10

ys = sorted(xs, key=lambda v: v %% %d)
zs = sorted(ys[%d:], key=tens, reverse=True)
i = ys.index(zs[0])
d = zs[1] - ys[-2]
print(i)
print(d)
print(ys)
print(zs)
`, pyList(xs), m, k), out)
	}
}

// traceComprehension: enumerate counts all elements, also those that the condition leaves out.
func traceComprehension(r *RNG) Item {
	for {
		xs, from, m, k := draw(r, 7, -9, 9), r.Range(1, 3), r.Range(3, 4), r.Range(1, 4)
		run := func(slip bool) []string {
			var ys, zs []int
			for i, v := range xs {
				if i += from; mod(v+i, m) != 1 {
					if slip {
						i = from + len(ys)
					}
					ys = append(ys, v*i-k)
				}
			}
			for i := 0; i+1 < len(ys); i++ {
				if a, b := ys[i], ys[i+1]; a > b || mod(a, 2) == 1 {
					zs = append(zs, a-b)
				}
			}
			if len(zs) < 3 || len(ys) > 6 {
				return nil
			}
			best := zs[0]
			for _, v := range zs {
				if max(v, -v) > max(best, -best) {
					best = v
				}
			}
			small := 0
			for _, v := range ys {
				if mod(v, 5) < 2 {
					small++
				}
			}
			return []string{strconv.Itoa(best), strconv.Itoa(small), pyList(ys), pyList(zs)}
		}
		out := run(false)
		if out == nil || !strings.HasPrefix(out[0], "-") && r.Chance(70) || slices.Equal(run(true), out) {
			continue
		}
		return traceItem(program(`
xs = %s
ys = [v * i - %d for i, v in enumerate(xs, %d) if (v + i) %% %d != 1]
zs = [a - b for a, b in zip(ys, ys[1:]) if a > b or a %% 2 == 1]
best = max(zs, key=abs)
small = sum(1 for v in ys if v %% 5 < 2)
print(best)
print(small)
print(ys)
print(zs)
`, pyList(xs), k, from, m), out)
	}
}

// traceSharedRows: a grid that holds the same row more than once.
func traceSharedRows(r *RNG) Item {
	for {
		start, k, c := draw(r, 3, 1, 9), draw(r, 3, 2, 9), r.Range(0, 2)
		shared := []bool{true, true, true, false} // the row itself, or a copy
		shuffle(r, shared)
		run := func(copies bool) []string {
			row := &[]int{}
			*row = slices.Clone(start)
			var grid []*[]int
			for _, s := range shared {
				if s && !copies {
					grid = append(grid, row)
				} else {
					l := slices.Clone(start)
					grid = append(grid, &l)
				}
			}
			(*grid[0])[c] += k[0]
			*grid[1] = append(*grid[1], (*grid[2])[c])
			l := append(slices.Clone(*grid[2]), k[1])
			grid[2] = &l
			for _, g := range grid {
				(*g)[0] += k[2]
			}
			n := 0
			for _, g := range grid {
				n += len(*g)
			}
			return []string{strconv.Itoa(n), pyList(*row), pyList(*grid[1]), pyList(*grid[2]), pyList(*grid[3])}
		}
		out := run(false)
		if wrong := run(true); wrong[2] == out[2] || wrong[3] == out[3] && wrong[4] == out[4] {
			continue
		}
		var rows []string
		for _, s := range shared {
			rows = append(rows, map[bool]string{true: "row", false: "row[:]"}[s])
		}
		return traceItem(program(`
row = %s
grid = [%s]
grid[0][%d] += %d
grid[1].append(grid[2][%d])
grid[2] = grid[2] + [%d]
for g in grid:
    g[0] += %d
print(sum(len(g) for g in grid))
print(row)
print(grid[1])
print(grid[2])
print(grid[3])
`, pyList(start), strings.Join(rows, ", "), c, k[0], c, k[1], k[2]), out)
	}
}
