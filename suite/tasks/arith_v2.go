package tasks

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// arith_word, suite major 2. Steps in the order of the text are no difficulty: a 4B model did 40 of 40 stories of 5 to 14
// such steps. So a story is short, and the difficulty is what has to be found out:
//
//	1  five steps forwards, two people
//	2  forwards with a percentage, a rate, a rest or a rounded division
//	3  backwards, or one unknown
//	4  two or three unknowns or conditions together
//
// arithTemplates is the place to turn: move a template to another line to change its difficulty, or change the numbers at
// the top of the template. Every answer is a whole number, the only one that fits the text, and not one of the values that
// a careless reading gives: the usual wrong ones of the template, and all numbers applied in the order of the text.
var arithTemplates = [4][]func(*RNG, awWords) (awStory, bool){
	{awForward},
	{awPacks, awPercent, awMachine, awRest, awChange},
	{awReverse, awRatio, awPriceBefore, awAverage, awTank},
	{awPacking, awCheapest, awExchange, awTicketSale, awCatchUp},
}

// awWords are the names and things of a story, all different.
type awWords struct{ names, things []string }

type awStory struct {
	lines   []string
	ordered bool // the lines stay in this order
	ask     string
	answer  int
	wrong   []int // what the usual mistakes give
}

func arithV2(seed uint64, index int) Item {
	r, d := NewRNG(seed), DifficultyFor(index)
	ts := arithTemplates[d-1]
	for {
		w := awWords{slices.Clone(awNames), slices.Clone(awItems)}
		shuffle(r, w.names)
		shuffle(r, w.things)
		s, ok := ts[kindFor(index, len(ts))](r, w)
		if !ok || s.answer < 1 || slices.Contains(s.wrong, s.answer) {
			continue
		}
		if !s.ordered {
			shuffle(r, s.lines)
		}
		inOrder := d > 1 && awInOrder(strings.Join(s.lines, " ")) == s.answer
		if d > 1 && r.Chance(50) { // a number that does not matter
			s.lines = slices.Insert(s.lines, r.Range(0, len(s.lines)), fmt.Sprintf(pick(r, awAsides), w.names[0], r.Range(21, 68)))
		}
		text := strings.Join(s.lines, " ")
		if inOrder || d > 1 && awInOrder(text) == s.answer {
			continue
		}
		return Item{Answer: strconv.Itoa(s.answer),
			Prompt: text + "\n\n" + s.ask + "\n\nThink step by step, then finish with `Final answer: <number>` (an integer, digits only)."}
	}
}

var awAsides = []string{"%s is %d years old.", "%s lives at number %d of the street."}

var (
	awNumberRE = regexp.MustCompile(`(\d+)(%?)`)
	awMinusRE  = regexp.MustCompile(`\b(?:gives?|gave|sells?|sold|loses?|off|takes?|taken|leaves?|left|less|fewer|break|already|discount)\b`)
	awTimesRE  = regexp.MustCompile(`(?i)\b(?:each|every|times|per)\b`)
	awPartRE   = regexp.MustCompile(`\b(?:packs|boxes|bags|rows) of $`)
)

// awInOrder is the answer of a reader who applies every number of a text in its order: the first number is the start, and
// the words of a sentence say what to do with the others.
func awInOrder(text string) int {
	n, first := 0, true
	for _, s := range strings.SplitAfter(text, ". ") {
		for _, m := range awNumberRE.FindAllStringSubmatchIndex(s, -1) {
			k, _ := strconv.Atoi(s[m[2]:m[3]])
			switch {
			case first:
				n, first = k, false
			case m[4] < m[5] && awMinusRE.MatchString(s):
				n -= n * k / 100
			case m[4] < m[5]:
				n += n * k / 100
			case awPartRE.MatchString(s[:m[0]]) && k > 0:
				n /= k
			case awMinusRE.MatchString(s):
				n -= k
			case awTimesRE.MatchString(s):
				n *= k
			default:
				n += k
			}
		}
	}
	return n
}

// ---------- difficulty 1 ----------

// awStep is one event of a story: a kind, the person it happens to, another person, and a number.
type awStep struct{ kind, a, b, k, m int }

const (
	awBuys = iota
	awLoses
	awBags     // m bags of k
	awTimes    // the count times k
	awGives    // k to b
	awShare    // 1/k of the own count to b
	awSameAs   // buys as many as b has
	awSellHalf // sells half
	awKinds
)

// awApply returns the counts after a step. ok is false when the step asks for a part that is not a whole number.
func awApply(cur []int, s awStep) (next []int, ok bool) {
	next = append([]int(nil), cur...)
	switch s.kind {
	case awBuys:
		next[s.a] += s.k
	case awLoses:
		next[s.a] -= s.k
	case awBags:
		next[s.a] += s.k * s.m
	case awTimes:
		next[s.a] *= s.k
	case awGives:
		next[s.a] -= s.k
		next[s.b] += s.k
	case awShare:
		if cur[s.a]%s.k != 0 {
			return nil, false
		}
		next[s.a] -= cur[s.a] / s.k
		next[s.b] += cur[s.a] / s.k
	case awSameAs:
		next[s.a] += cur[s.b]
	case awSellHalf:
		if cur[s.a]%2 != 0 {
			return nil, false
		}
		next[s.a] /= 2
	}
	return next, true
}

// awFits reports whether a step makes sense in a story: nobody runs out or gets too much, and no part is tiny.
func awFits(cur, next []int, s awStep) bool {
	small := s.kind == awShare && cur[s.a]/s.k < 3 || s.kind == awSellHalf && cur[s.a] < 8
	return !small && next[s.a] >= 1 && next[s.a] <= 2000 && next[s.b] <= 2000
}

func awRun(cur []int, steps []awStep) (end []int, ok bool) {
	for _, s := range steps {
		if cur, ok = awApply(cur, s); !ok {
			return nil, false
		}
	}
	return cur, true
}

func awSay(s awStep, names []string, thing string) string {
	A, B := names[s.a], names[s.b]
	switch s.kind {
	case awBuys:
		return fmt.Sprintf("%s buys %d more %s.", A, s.k, thing)
	case awLoses:
		return fmt.Sprintf("%s loses %d %s.", A, s.k, thing)
	case awBags:
		return fmt.Sprintf("%s receives %d bags with %d %s in each bag.", A, s.m, s.k, thing)
	case awTimes:
		return fmt.Sprintf("%s's number of %s %s.", A, thing, []string{"doubles", "triples"}[s.k-2])
	case awGives:
		return fmt.Sprintf("%s gives %d %s to %s.", A, s.k, thing, B)
	case awShare:
		return fmt.Sprintf("%s gives %s exactly %s of the %s that %s has at this moment.", A, B, []string{"half", "one third", "one quarter", "one fifth"}[s.k-2], thing, A)
	case awSameAs:
		return fmt.Sprintf("%s buys as many %s as %s has at this moment.", A, thing, B)
	}
	return fmt.Sprintf("%s sells exactly half of the %s that %s has at this moment.", A, thing, A)
}

// awForward keeps the counts of two people over five steps, with transfers and steps that refer to a current count.
// It is only used when most steps are needed, swapping neighbours changes the answer in at least two places, no sentence
// occurs twice, and no two steps in a row are of the same kind for the same people.
func awForward(r *RNG, w awWords) (awStory, bool) {
	const np, total = 2, 5
	names, thing := w.names[:np], w.things[0]
	ask := r.Intn(3) // the total, a difference, one person's count
	start := make([]int, np)
	for i := range start {
		start[i] = r.Range(12, 90)
	}
	cur := start
	var steps []awStep
	said := map[string]bool{}
	for tries := 0; len(steps) < total && tries < 1000; tries++ {
		a := r.Intn(np)
		s := awStep{kind: r.Intn(awKinds), a: a, b: a}
		switch s.kind {
		case awBuys:
			s.k = r.Range(13, 97)
		case awLoses:
			s.k = r.Range(7, 60)
		case awBags:
			s.k, s.m = r.Range(4, 15), r.Range(3, 9)
		case awTimes:
			s.k = r.Range(2, 3)
		case awGives:
			s.k = r.Range(5, 50)
		case awShare:
			s.k = r.Range(2, 5)
		}
		if s.kind == awGives || s.kind == awShare || s.kind == awSameAs {
			s.b = (a + 1 + r.Intn(np-1)) % np
		}
		next, ok := awApply(cur, s)
		text := awSay(s, names, thing)
		if n := len(steps); !ok || !awFits(cur, next, s) || said[text] || n > 0 && steps[n-1].kind == s.kind && steps[n-1].a == s.a && steps[n-1].b == s.b {
			continue
		}
		cur, said[text] = next, true
		steps = append(steps, s)
	}
	if len(steps) < total {
		return awStory{}, false
	}
	who, mate := 0, 1
	if ask == 2 {
		who, mate = r.Intn(2), 0
	} else if cur[0] < cur[1] {
		who, mate = 1, 0
	}
	answer := func(c []int) int { return []int{c[0] + c[1], c[who] - c[mate], c[who]}[ask] }
	changes := func(steps []awStep) bool {
		c, ok := awRun(start, steps)
		return !ok || answer(c) != answer(cur)
	}
	needed, swaps := 0, 0
	for i := range steps {
		if changes(slices.Delete(slices.Clone(steps), i, i+1)) {
			needed++
		}
		if i > 0 {
			swapped := slices.Clone(steps)
			swapped[i-1], swapped[i] = swapped[i], swapped[i-1]
			if changes(swapped) {
				swaps++
			}
		}
	}
	if needed*3 < 2*total || swaps < 2 {
		return awStory{}, false
	}
	s := awStory{ordered: true, answer: answer(cur)}
	for i := range names {
		s.lines = append(s.lines, fmt.Sprintf("%s starts with %d %s.", names[i], start[i], thing))
	}
	for _, x := range steps {
		s.lines = append(s.lines, awSay(x, names, thing))
	}
	s.ask = []string{
		fmt.Sprintf("How many %s do %s and %s have in total at the end?", thing, names[0], names[1]),
		fmt.Sprintf("At the end, how many more %s does %s have than %s?", thing, names[who], names[mate]),
		fmt.Sprintf("How many %s does %s have at the end?", thing, names[who]),
	}[ask]
	return s, true
}

// ---------- difficulty 2 ----------

func say(format string, args ...any) string { return fmt.Sprintf(format, args...) }

func ceilDiv(a, b int) int { return (a + b - 1) / b }

// awPacks: how many packs must be bought. The division has a rest.
func awPacks(r *RNG, w awWords) (awStory, bool) {
	guests, each, spare, has, pack := r.Range(7, 19), r.Range(3, 6), r.Range(4, 15), r.Range(5, 30), pick(r, []int{8, 10, 12, 15, 16, 18})
	A, t := w.names[0], w.things[0]
	need := guests*each + spare - has
	return awStory{
		lines: []string{
			say("%s invites %d guests.", A, guests), say("Every guest gets %d %s.", each, t), say("%s also wants %d spare %s.", A, spare, t),
			say("%s already has %d %s.", A, has, t), say("The shop sells %s only in packs of %d.", t, pack)},
		ask:    say("How many packs must %s buy?", A),
		answer: ceilDiv(need, pack),
		wrong:  []int{need / pack, ceilDiv(need+has, pack), ceilDiv(need-spare, pack), guests},
	}, need%pack != 0 && need > 3*pack
}

// awPercent: the second part is a part of what is left.
func awPercent(r *RNG, w awWords) (awStory, bool) {
	stock, pct, k, more := 20*r.Range(10, 45), 5*r.Range(3, 12), r.Range(3, 5), r.Range(35, 140)
	rest := stock - stock*pct/100
	t := w.things[0]
	return awStory{ordered: true,
		lines: []string{
			say("A shop has %d %s.", stock, t), say("In the morning it sells %d%% of them.", pct),
			say("In the afternoon it sells one %s of the rest.", awParts[k]), say("In the evening %d new %s arrive.", more, t)},
		ask:    say("How many %s does the shop have now?", t),
		answer: rest - rest/k + more,
		wrong:  []int{rest - stock/k + more, rest/k + more, rest - rest/k},
	}, rest%k == 0
}

var awParts = map[int]string{2: "half", 3: "third", 4: "quarter", 5: "fifth"}

// awMachine: a rate, a time from clock to clock with a pause, and full boxes.
func awMachine(r *RNG, w awWords) (awStory, bool) {
	made, every, pause, box := r.Range(7, 19), r.Range(2, 6), r.Range(11, 39), pick(r, []int{12, 15, 18, 20, 24, 30})
	from, run := 60*r.Range(6, 9)+5*r.Range(1, 11), 5*r.Range(20, 50)
	t := w.things[0]
	n := (run - pause) / every * made
	return awStory{
		lines: []string{
			say("The machine makes %d %s every %d minutes.", made, t, every),
			say("The machine runs from %d:%02d to %d:%02d, with one pause of %d minutes.", from/60, from%60, (from+run)/60, (from+run)%60, pause),
			say("The %s are packed in boxes of %d.", t, box)},
		ask:    "How many boxes can be filled completely?",
		answer: n / box,
		wrong:  []int{ceilDiv(n, box), run / every * made / box},
	}, (run-pause)%every == 0 && n%box != 0
}

// awRest: what is left after sharing.
func awRest(r *RNG, w awWords) (awStory, bool) {
	boxes, each, loose, friends := r.Range(6, 14), r.Range(12, 38), r.Range(5, 40), r.Range(7, 17)
	A, t := w.names[0], w.things[0]
	n := boxes*each + loose
	return awStory{
		lines: []string{
			say("%s has %d boxes with %d %s in each box.", A, boxes, each, t), say("%s also has %d loose %s.", A, loose, t),
			say("%s shares all %s among %d friends, so that each of them gets the same number and as many as possible.", A, t, friends)},
		ask:    say("How many %s are left over?", t),
		answer: n % friends,
		wrong:  []int{n / friends, boxes * each % friends, loose % friends},
	}, true
}

// awChange: a discount on everything, and the change.
func awChange(r *RNG, w awWords) (awStory, bool) {
	n1, n2, p1, p2, pct, note := r.Range(3, 14), r.Range(3, 14), 5*r.Range(9, 45), 5*r.Range(9, 45), 5*r.Range(1, 6), pick(r, []int{20, 50})
	A := w.names[0]
	price := n1*p1 + n2*p2
	off := price * pct / 100
	return awStory{
		lines: []string{
			say("%s buys %d %s for %d cents each.", A, n1, w.things[0], p1), say("%s buys %d %s for %d cents each.", A, n2, w.things[1], p2),
			say("There is a discount of %d%% on everything today.", pct), say("%s pays with a note of %d euros.", A, note)},
		ask:    say("How many cents does %s get back?", A),
		answer: 100*note - price + off,
		wrong:  []int{100*note - price, 100*note - price - off},
	}, price*pct%100 == 0 && price > 40*note && price < 100*note
}

// ---------- difficulty 3 ----------

// awReverse: the end is given and the start is asked.
func awReverse(r *RNG, w awWords) (awStory, bool) {
	A, B, t := w.names[0], w.names[1], w.things[0]
	kinds := []int{awShare, awShare, awBuys, awLoses}
	if r.Chance(40) {
		kinds[1] = awTimes
	}
	shuffle(r, kinds)
	start := r.Range(20, 150)
	n, forwards, undone := start, 0, 0
	lines := []string{say("%s has some %s.", A, t)}
	var ks []int
	for _, kind := range kinds {
		k := r.Range(2, 4)
		switch kind {
		case awShare:
			if n%k != 0 || k == 2 && r.Chance(50) {
				return awStory{}, false
			}
			lines = append(lines, awSay(awStep{kind: awShare, a: 0, b: 1, k: k}, []string{A, B}, t))
			n -= n / k
		case awTimes:
			k = 2
			lines = append(lines, awSay(awStep{kind: awTimes, k: k}, []string{A}, t))
			n *= k
		case awBuys:
			k = r.Range(11, 60)
			lines = append(lines, awSay(awStep{kind: awBuys, k: k}, []string{A}, t))
			n += k
		default:
			k = r.Range(11, 60)
			lines = append(lines, awSay(awStep{kind: awLoses, k: k}, []string{A}, t))
			n -= k
		}
		if n < 6 {
			return awStory{}, false
		}
		ks = append(ks, k)
	}
	forwards, undone = n, n // the same steps again from the end; each one undone, but in the order of the text
	for i, kind := range kinds {
		switch k := ks[i]; kind {
		case awShare:
			forwards, undone = forwards-forwards/k, undone*k/(k-1)
		case awTimes:
			forwards, undone = forwards*k, undone/k
		case awBuys:
			forwards, undone = forwards+k, undone-k
		default:
			forwards, undone = forwards-k, undone+k
		}
	}
	end := say("After all of this, %s has %d %s.", A, n, t)
	if r.Chance(50) {
		end = say("At the end of this story, %s has %d %s.", A, n, t)
		lines = append([]string{end}, lines...)
		lines[1] = say("At the start, %s has an unknown number of %s.", A, t)
	} else {
		lines = append(lines, end)
	}
	return awStory{ordered: true, lines: lines, ask: say("How many %s does %s have at the start?", t, A), answer: start, wrong: []int{forwards, undone}}, true
}

// awRatio: one relation before a gift and one after it.
func awRatio(r *RNG, w awWords) (awStory, bool) {
	k, b, gift := r.Range(3, 5), r.Range(12, 60), r.Range(5, 40)
	a := k * b
	more := a - b - 2*gift
	A, B, t := w.names[0], w.names[1], w.things[0]
	s := awStory{ordered: true,
		lines: []string{
			say("%s has %s times as many %s as %s.", A, awCount[k], t, B), say("%s gives %d %s to %s.", A, gift, t, B),
			say("Now %s has %d more %s than %s.", A, more, t, B)},
		wrong: []int{more / (k - 1), (more + gift) / (k - 1), (more + gift) / (k - 1) * k, more / (k - 1) * k},
	}
	who := r.Intn(2)
	s.ask, s.answer = say("How many %s did %s have before the gift?", t, []string{A, B}[who]), []int{a, b}[who]
	return s, more > 5
}

var awCount = map[int]string{2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}

// awPriceBefore: a percentage of the unknown price.
func awPriceBefore(r *RNG, _ awWords) (awStory, bool) {
	price, pct, off := 20*r.Range(4, 45), 5*r.Range(2, 9), r.Range(7, 48)
	now := price*(100+pct)/100 - off
	return awStory{ordered: true,
		lines: []string{
			say("A shop raises the price of a %s by %d%%.", pick(r, []string{"bicycle", "jacket", "lamp", "table", "camera", "tent"}), pct),
			say("Later it takes %d euros off the new price.", off), say("The price is now %d euros.", now)},
		ask:    "What was the price in euros before the raise?",
		answer: price,
		wrong:  []int{(now + off) * (100 - pct) / 100, now*(100-pct)/100 + off, now * (100 - pct) / 100},
	}, price*pct%100 == 0
}

// awAverage: from averages back to one value.
func awAverage(r *RNG, w awWords) (awStory, bool) {
	n, before, up, first := r.Range(4, 9), r.Range(35, 70), r.Range(1, 5), r.Range(30, 95)
	if r.Chance(40) {
		up = -up
	}
	after, A := before+up, w.names[0]
	last := (n+2)*after - n*before - first
	return awStory{ordered: true,
		lines: []string{
			say("After %d games, %s has an average of %d points.", n, A, before), say("Then %s plays two more games and gets %d points in the first of them.", A, first),
			say("Now the average of all games is %d points.", after)},
		ask:    say("How many points did %s get in the last game?", A),
		answer: last,
		wrong:  []int{2*after - first, 3*after - before - first, after},
	}, last >= 5 && last <= 100
}

// awTank: two fractions of an unknown size.
func awTank(r *RNG, _ awWords) (awStory, bool) {
	parts := [][2]int{{1, 8}, {1, 6}, {1, 5}, {1, 4}, {1, 3}, {3, 8}, {2, 5}, {1, 2}, {3, 5}, {5, 8}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {7, 8}}
	size, i, j, out := 40*r.Range(3, 25), r.Intn(9), r.Range(5, 14), r.Range(11, 60)
	f, g := parts[i], parts[j]
	from, to := size*f[0]/f[1], size*g[0]/g[1]
	in := to - from + out
	if j <= i || size%f[1] != 0 || size%g[1] != 0 {
		return awStory{}, false
	}
	return awStory{ordered: true,
		lines: []string{
			say("A water tank is %d/%d full.", f[0], f[1]), say("Somebody pours in %d litres and later takes out %d litres.", in, out),
			say("Now the tank is exactly %d/%d full.", g[0], g[1])},
		ask:    "How many litres fit into the tank?",
		answer: size,
		wrong:  []int{in - out, (in - out) * g[1] / g[0], in * f[1] * g[1] / (g[0]*f[1] - f[0]*g[1])},
	}, true
}

// ---------- difficulty 4 ----------

// awPacking: the smallest number with three given rests.
func awPacking(r *RNG, w awWords) (awStory, bool) {
	mods := slices.Clone(pick(r, [][]int{{4, 5, 7}, {4, 7, 9}, {5, 7, 8}, {5, 6, 7}, {3, 7, 8}, {5, 7, 9}, {4, 5, 9}}))
	shuffle(r, mods)
	x, low := r.Range(60, 330), 10*r.Range(2, 20)
	A, t := w.names[0], w.things[0]
	fits := func(n int, mods []int) bool {
		return !slices.ContainsFunc(mods, func(m int) bool { return n%m != x%m })
	}
	smallest := func(mods []int) int {
		for n := low + 1; ; n++ {
			if fits(n, mods) {
				return n
			}
		}
	}
	s := awStory{
		lines:  []string{say("%s has more than %d %s.", A, low, t)},
		ask:    say("What is the smallest number of %s that %s can have?", t, A),
		answer: smallest(mods), wrong: []int{smallest(mods[:2]), smallest(mods[1:])},
	}
	for i, m := range mods {
		if x%m == 0 {
			return s, false
		}
		s.lines = append(s.lines, say("In %s of %d, %d of the %s are left over.", []string{"boxes", "bags", "rows"}[i], m, x%m, t))
	}
	return s, s.answer < 400
}

// awCheapest: two sizes of packs, where neither size alone nor the obvious mix is the cheapest way.
func awCheapest(r *RNG, w awWords) (awStory, bool) {
	small, large, c1, c2, need := r.Range(4, 8), r.Range(9, 17), r.Range(3, 9), r.Range(7, 19), r.Range(45, 110)
	A, t := w.names[0], w.things[0]
	best := c1 * ceilDiv(need, small)
	for n := 0; n <= ceilDiv(need, large); n++ {
		best = min(best, n*c2+c1*ceilDiv(max(0, need-n*large), small))
	}
	return awStory{
		lines: []string{
			say("%s needs at least %d %s.", A, need, t), say("A pack of %d %s costs %d euros.", small, t, c1), say("A pack of %d %s costs %d euros.", large, t, c2),
			say("The shop sells only full packs.")},
		ask:    say("What is the lowest price in euros for enough %s?", t),
		answer: best,
		wrong:  []int{c1 * ceilDiv(need, small), c2 * ceilDiv(need, large), need/large*c2 + c1*ceilDiv(need%large, small), need/small*c1 + c2},
	}, true
}

// awExchange: two gifts that did not happen give two equations.
func awExchange(r *RNG, w awWords) (awStory, bool) {
	k, x, y := r.Range(2, 5), r.Range(3, 25), r.Range(3, 25)
	A, B, t := w.names[0], w.names[1], w.things[0]
	b := (2*x + y + k*y) / (k - 1)
	a := b + 2*x
	who := r.Intn(3)
	return awStory{ordered: true,
		lines: []string{
			say("If %s gave %d %s to %s, both would have the same number of %s.", A, x, t, B, t),
			say("If instead %s gave %d %s to %s, %s would have %s times as many %s as %s.", B, y, t, A, A, awCount[k], t, B)},
		ask: []string{say("How many %s does %s have now?", t, A), say("How many %s does %s have now?", t, B),
			say("How many %s do %s and %s have together now?", t, A, B)}[who],
		answer: []int{a, b, a + b}[who],
		wrong:  []int{2 * x, x + y, (x + y) / (k - 1), (x + y + k*y) / (k - 1), (x+y+k*y)/(k-1) + x},
	}, (2*x+y+k*y)%(k-1) == 0 && x != y
}

// awTicketSale: three unknowns.
func awTicketSale(r *RNG, _ awWords) (awStory, bool) {
	adult, child, senior := r.Range(9, 18), r.Range(4, 8), r.Range(5, 12)
	k, seniors, adults := r.Range(2, 4), r.Range(6, 25), r.Range(15, 90)
	children := k * seniors
	who := r.Intn(3)
	return awStory{ordered: true,
		lines: []string{
			say("A theatre ticket costs %d euros for an adult, %d euros for a child and %d euros for a senior.", adult, child, senior),
			say("One evening %d tickets are sold for %d euros in total.", adults+children+seniors, adults*adult+children*child+seniors*senior),
			say("There are %s times as many children as seniors.", awCount[k])},
		ask:    say("How many %s are there?", []string{"adults", "children", "seniors"}[who]),
		answer: []int{adults, children, seniors}[who],
		wrong:  []int{(adults + children + seniors) / (k + 2)},
	}, senior != child && senior != adult && child*k+senior != adult*(k+1)
}

// awCatchUp: a start later on, two speeds and a break.
func awCatchUp(r *RNG, w awWords) (awStory, bool) {
	slow, fast, later, walk, rest := 5*r.Range(10, 18), 10*r.Range(10, 26), r.Range(8, 40), 5*r.Range(4, 12), r.Range(3, 15)
	A, B := w.names[0], w.names[1]
	left := slow * (later - rest) // the lead at the start of the second one, less the break
	t := left / (fast - slow)
	return awStory{ordered: true,
		lines: []string{
			say("%s leaves the village on foot and walks %d metres per minute.", A, slow),
			say("%s leaves the village %d minutes later on the same road and rides %d metres per minute.", B, later, fast),
			say("After walking for %d minutes, %s takes a break of %d minutes and then walks on at the same speed.", walk, A, rest)},
		ask:    say("How many minutes after leaving the village does %s catch up with %s?", B, A),
		answer: t,
		wrong:  []int{slow * later / (fast - slow), slow * (later + rest) / (fast - slow), t + later},
	}, later > rest && left%(fast-slow) == 0 && fast*(walk+rest-later) < slow*walk && t+later > walk+rest
}
