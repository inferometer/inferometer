package tasks

import (
	"fmt"
	"strings"
)

// logic_grid: n houses in a row (n = 3 or 4), three categories (people + two themed
// attributes), a random solution and clues added until a brute-force solver finds
// exactly one solution; redundant clues are then pruned.

type logicGrid struct{}

func init() { Register(logicGrid{}) }

func (logicGrid) Name() string                   { return "logic_grid" }
func (logicGrid) Grade(it Item, out string) bool { return gradeFinal(it, out) }

type lgTheme struct {
	values   []string
	phrase   string // fmt: description of the person, e.g. "the %s owner"
	question string // fmt with house number
}

var lgThemes = []lgTheme{
	{[]string{"cat", "dog", "fish", "bird", "rabbit"}, "the %s owner", "Which pet belongs to the person in house %d?"},
	{[]string{"tea", "coffee", "milk", "juice", "water"}, "the %s drinker", "What does the person in house %d drink?"},
	{[]string{"apple", "pear", "plum", "grape", "melon"}, "the %s eater", "Which fruit does the person in house %d eat?"},
	{[]string{"tennis", "chess", "golf", "rowing", "judo"}, "the %s player", "Which sport does the person in house %d play?"},
}

var lgNames = []string{"Alice", "Bob", "Carol", "David", "Erin"}

type clue struct {
	kind string // pos, same, left, next, notsame
	c1   int
	v1   int
	c2   int
	v2   int
	k    int // pos: house index (0-based)
}

// assignment: pos[c][v] = house of value v in category c.
type assignment [3][4]int8

func (c clue) holds(a *assignment) bool {
	p1 := int(a[c.c1][c.v1])
	switch c.kind {
	case "pos":
		return p1 == c.k
	}
	p2 := int(a[c.c2][c.v2])
	switch c.kind {
	case "same":
		return p1 == p2
	case "left":
		return p1+1 == p2
	case "next":
		return p1+1 == p2 || p2+1 == p1
	case "notsame":
		return p1 != p2
	}
	return false
}

func permutations(n int) [][]int8 {
	var out [][]int8
	var rec func(cur []int8, used int)
	rec = func(cur []int8, used int) {
		if len(cur) == n {
			out = append(out, append([]int8(nil), cur...))
			return
		}
		for i := 0; i < n; i++ {
			if used&(1<<i) == 0 {
				rec(append(cur, int8(i)), used|1<<i)
			}
		}
	}
	rec(nil, 0)
	return out
}

// countSolutions counts assignments consistent with all clues (stops at limit).
func countSolutions(n int, clues []clue, limit int) int {
	perms := permutations(n)
	var a assignment
	count := 0
	// category 0 is fixed to the identity (people sit in house order) to cut symmetry:
	// person v is in house v. This does not lose generality because people are
	// distinguishable only by clues, and the generator relabels accordingly.
	for v := 0; v < n; v++ {
		a[0][v] = int8(v)
	}
	for _, p1 := range perms {
		copy(a[1][:], p1)
		for _, p2 := range perms {
			copy(a[2][:], p2)
			ok := true
			for i := range clues {
				if !clues[i].holds(&a) {
					ok = false
					break
				}
			}
			if ok {
				count++
				if count >= limit {
					return count
				}
			}
		}
	}
	return count
}

func (logicGrid) Generate(seed uint64, difficulty int) Item {
	it, _, _ := genLogic(seed, difficulty)
	return it
}

// genLogic also returns the puzzle size and clue list (used by tests to re-verify uniqueness).
func genLogic(seed uint64, difficulty int) (Item, int, []clue) {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	n := 3
	if d >= 3 {
		n = 4
	}
	// Themes for categories 1 and 2.
	ti := []int{0, 1, 2, 3}
	shuffle(r, ti)
	themes := [3]*lgTheme{nil, &lgThemes[ti[0]], &lgThemes[ti[1]]}
	// Person names are shuffled; person v sits in house v (category 0 is identity),
	// so the solution is a random pairing of attribute values to people/houses.
	names := append([]string(nil), lgNames...)
	shuffle(r, names)
	names = names[:n]
	var sol assignment
	for v := 0; v < n; v++ {
		sol[0][v] = int8(v)
	}
	vals := [3][]string{names, nil, nil}
	for c := 1; c <= 2; c++ {
		vs := append([]string(nil), themes[c].values...)
		shuffle(r, vs)
		vals[c] = vs[:n]
		perm := make([]int8, n)
		for i := range perm {
			perm[i] = int8(i)
		}
		for i := n - 1; i > 0; i-- {
			j := r.Intn(i + 1)
			perm[i], perm[j] = perm[j], perm[i]
		}
		for v := 0; v < n; v++ {
			sol[c][v] = perm[v]
		}
	}
	// Candidate true clues.
	var pool, posClues []clue
	for c1 := 0; c1 < 3; c1++ {
		for v1 := 0; v1 < n; v1++ {
			posClues = append(posClues, clue{kind: "pos", c1: c1, v1: v1, k: int(sol[c1][v1])})
			for c2 := 0; c2 < 3; c2++ {
				if c2 == c1 {
					continue
				}
				for v2 := 0; v2 < n; v2++ {
					for _, kind := range []string{"same", "left", "next", "notsame"} {
						c := clue{kind: kind, c1: c1, v1: v1, c2: c2, v2: v2}
						if kind == "same" && c1 > c2 { // symmetric, keep one orientation
							continue
						}
						if kind == "notsame" && c1 > c2 {
							continue
						}
						if c.holds(&sol) {
							pool = append(pool, c)
						}
					}
				}
			}
		}
	}
	// Weight: "same" and "notsame" are informative but "notsame" is weak; keep all, shuffled.
	shuffle(r, pool)
	shuffle(r, posClues)
	var queue []clue
	if d == 1 {
		queue = append(append(queue, pool...), posClues...)
		shuffle(r, queue)
	} else {
		queue = append(append(queue, pool...), posClues...)
	}
	var clues []clue
	for _, c := range queue {
		clues = append(clues, c)
		if countSolutions(n, clues, 2) == 1 {
			break
		}
	}
	// Prune redundant clues (in generation order, deterministic).
	for i := 0; i < len(clues); {
		trial := append(append([]clue(nil), clues[:i]...), clues[i+1:]...)
		if countSolutions(n, trial, 2) == 1 {
			clues = trial
		} else {
			i++
		}
	}
	// Question: category 0 (who) or 1/2 at a given house.
	qc := r.Intn(3)
	qh := r.Intn(n)
	var ans string
	for v := 0; v < n; v++ {
		if int(sol[qc][v]) == qh {
			ans = vals[qc][v]
		}
	}
	desc := func(c, v int) string {
		if c == 0 {
			return vals[0][v]
		}
		return fmt.Sprintf(themes[c].phrase, vals[c][v])
	}
	capFirst := func(s string) string { return strings.ToUpper(s[:1]) + s[1:] }
	var sb strings.Builder
	fmt.Fprintf(&sb, "There are %d houses in a row, numbered 1 to %d from left to right. Each house has exactly one person. Their names are %s. The %ss used are %s, and the %ss used are %s; each appears exactly once.\n\nClues:\n",
		n, n, strings.Join(names, ", "), themeNoun(ti[0]), strings.Join(vals[1], ", "), themeNoun(ti[1]), strings.Join(vals[2], ", "))
	for i, c := range clues {
		var s string
		switch c.kind {
		case "pos":
			s = fmt.Sprintf("%s lives in house %d.", capFirst(desc(c.c1, c.v1)), c.k+1)
		case "same":
			s = fmt.Sprintf("%s is %s.", capFirst(desc(c.c1, c.v1)), desc(c.c2, c.v2))
		case "left":
			s = fmt.Sprintf("%s lives directly to the left of %s (in the next lower-numbered house).", capFirst(desc(c.c1, c.v1)), desc(c.c2, c.v2))
		case "next":
			s = fmt.Sprintf("%s lives right next to %s.", capFirst(desc(c.c1, c.v1)), desc(c.c2, c.v2))
		case "notsame":
			s = fmt.Sprintf("%s is not %s.", capFirst(desc(c.c1, c.v1)), desc(c.c2, c.v2))
		}
		fmt.Fprintf(&sb, "%d. %s\n", i+1, s)
	}
	q := "Who lives in house %d?"
	if qc > 0 {
		q = themes[qc].question
	}
	sb.WriteString("\n" + fmt.Sprintf(q, qh+1) + " The clues determine a unique solution.\n\nThink step by step, then finish with `Final answer: <one word>`.")
	return Item{Family: "logic_grid", Difficulty: d, Prompt: sb.String(), Answer: strings.ToLower(ans), MaxTokens: 384}, n, clues
}

func themeNoun(i int) string {
	return []string{"pet", "drink", "fruit", "sport"}[i]
}
