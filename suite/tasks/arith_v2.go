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
//	1  forwards with a percentage, a rate, a rest or a rounded division
//	2  backwards, or one unknown
//	3  two or three unknowns or conditions together
//	4  two ideas that depend on each other, so that no single formula gives the answer: cases or a search are needed
//
// Difficulty 1 to 3 were 2 to 4 until a 4B and a 35B model both had 40 of 40.
//
// arithTemplates is the place to turn: move a template to another line to change its difficulty, or change the numbers at
// the top of the template. Every answer is a whole number, the only one that fits the text, and not one of the values that
// a careless reading gives: the usual wrong ones of the template, and all numbers applied in the order of the text.
var arithTemplates = [4][]func(*RNG, awWords) (awStory, bool){
	{awPacks, awPercent, awMachine, awRest, awChange},
	{awReverse, awRatio, awPriceBefore, awAverage, awTank},
	{awPacking, awCheapest, awExchange, awTicketSale, awCatchUp},
	{awChase, awBudget, awTwoEvenings, awShares, awDigitSum},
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
	r, ts := NewRNG(seed), arithTemplates[DifficultyFor(index)-1]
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
		inOrder := awInOrder(strings.Join(s.lines, " ")) == s.answer
		if r.Chance(50) { // a number that does not matter
			s.lines = slices.Insert(s.lines, r.Range(0, len(s.lines)), fmt.Sprintf(pick(r, awAsides), w.names[0], r.Range(21, 68)))
		}
		text := strings.Join(s.lines, " ")
		if inOrder || awInOrder(text) == s.answer {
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

// ---------- difficulty 2 ----------

const (
	awBuys = iota
	awLoses
	awDoubles
	awShare // gives 1/k of the own count
)

func awSay(kind, k int, A, B, thing string) string {
	switch kind {
	case awBuys:
		return say("%s buys %d more %s.", A, k, thing)
	case awLoses:
		return say("%s loses %d %s.", A, k, thing)
	case awDoubles:
		return say("%s's number of %s doubles.", A, thing)
	}
	part := "one " + awParts[k]
	if k == 2 {
		part = "half"
	}
	return say("%s gives %s exactly %s of the %s that %s has at this moment.", A, B, part, thing, A)
}

// awReverse: the end is given and the start is asked.
func awReverse(r *RNG, w awWords) (awStory, bool) {
	A, B, t := w.names[0], w.names[1], w.things[0]
	kinds := []int{awShare, awShare, awBuys, awLoses}
	if r.Chance(40) {
		kinds[1] = awDoubles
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
			lines = append(lines, awSay(kind, k, A, B, t))
			n -= n / k
		case awDoubles:
			k = 2
			lines = append(lines, awSay(kind, k, A, B, t))
			n *= k
		case awBuys:
			k = r.Range(11, 60)
			lines = append(lines, awSay(kind, k, A, B, t))
			n += k
		default:
			k = r.Range(11, 60)
			lines = append(lines, awSay(kind, k, A, B, t))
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
		case awDoubles:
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

// ---------- difficulty 3 ----------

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
		ask:    say("How many minutes does %s ride before catching up with %s?", B, A),
		answer: t,
		wrong:  []int{slow * later / (fast - slow), slow * (later + rest) / (fast - slow), t + later},
	}, later > rest && left%(fast-slow) == 0 && fast*(walk+rest-later) < slow*walk && t+later > walk+rest
}

// ---------- difficulty 4 ----------

// awMeet follows a walker and a rider minute by minute: the first minute of the ride at which the rider is level with the
// walker or past. exact says that they are level just then.
func awMeet(walk, until, rest, later, behind, fast, first, slow int) (minute int, exact bool) {
	walker, rider := 0, -behind
	for now := 1; now < 1000; now++ {
		if now <= until || now > until+rest {
			walker += walk
		}
		switch ride := now - later; {
		case ride > first:
			rider += slow
		case ride > 0:
			rider += fast
		}
		if rider >= walker {
			return now - later, rider == walker
		}
	}
	return 0, false
}

// awChase: the walker rests and the rider starts from another place and becomes slower. Whether they meet before, during
// or after the rest has to be found out.
func awChase(r *RNG, w awWords) (awStory, bool) {
	walk, until, rest := 10*r.Range(4, 8), r.Range(10, 40), r.Range(6, 20)
	later, behind := r.Range(5, 30), 100*r.Range(2, 9)
	slow := walk + 10*r.Range(2, 8)
	fast, first := slow+10*r.Range(3, 10), r.Range(4, 12)
	A, B := w.names[0], w.names[1]
	t, exact := awMeet(walk, until, rest, later, behind, fast, first, slow)
	s := awStory{ordered: true,
		lines: []string{
			say("%s leaves a bridge on foot and walks %d metres per minute.", A, walk),
			say("After walking for %d minutes, %s rests for %d minutes and then walks on at the same speed.", until, A, rest),
			say("%s starts at a mill %d minutes after %s left the bridge.", B, later, A),
			say("From the mill it is %d metres to the bridge, and from there %s follows %s on the same road.", behind, B, A),
			say("%s rides %d metres per minute for the first %d minutes and %d metres per minute after that.", B, fast, first, slow)},
		ask:    say("How many minutes after starting at the mill does %s catch up with %s?", B, A),
		answer: t,
	}
	for _, x := range [][5]int{{0, later, behind, fast, slow}, {rest, 0, behind, fast, slow}, {rest, later, 0, fast, slow}, {rest, later, behind, fast, fast}, {rest, later, behind, slow, slow}} {
		m, _ := awMeet(walk, until, x[0], x[1], x[2], x[3], first, x[4])
		s.wrong = append(s.wrong, m)
	}
	return s, exact && t > first && t <= 60 && t+later > until && later < until+rest
}

// awBudget: three sizes of packs, a limit for the price and one pack of each size at least.
func awBudget(r *RNG, w awWords) (awStory, bool) {
	size := []int{r.Range(4, 7), r.Range(8, 12), r.Range(13, 19)}
	price := []int{r.Range(3, 7), r.Range(6, 12), r.Range(10, 18)}
	limit := r.Range(35, 75)
	free := limit - price[0] - price[1] - price[2] // what is left after one of each
	each := size[0] + size[1] + size[2]
	if price[0] >= price[1] || price[1] >= price[2] || free < price[2] {
		return awStory{}, false
	}
	ways := 0
	most := func(money int) (best int) {
		for a := 0; a*price[2] <= money; a++ {
			for b := 0; a*price[2]+b*price[1] <= money; b++ {
				ways++
				best = max(best, a*size[2]+b*size[1]+(money-a*price[2]-b*price[1])/price[0]*size[0])
			}
		}
		return best
	}
	greedy := func(order ...int) (n int) { // as many as possible of one size after the other
		money := free
		for _, i := range order {
			n, money = n+money/price[i]*size[i], money%price[i]
		}
		return n + each
	}
	best := each + most(free)
	n := ways
	A, t := w.names[0], w.things[0]
	return awStory{
		lines: []string{
			say("A pack of %d %s costs %d euros.", size[0], t, price[0]), say("A pack of %d %s costs %d euros.", size[1], t, price[1]),
			say("A pack of %d %s costs %d euros.", size[2], t, price[2]),
			say("%s buys at least one pack of each of the three sizes and spends at most %d euros in total.", A, limit)},
		ask:    say("What is the largest number of %s that %s can buy in this way?", t, A),
		answer: best,
		wrong:  []int{most(limit), greedy(2, 1, 0), greedy(1, 2, 0), greedy(1, 0), greedy(0), greedy(2, 0), limit * size[2] / price[2]},
	}, n >= 5 && n <= 12
}

// awTwoEvenings: one equation with many whole solutions, of which a condition on each evening leaves one.
func awTwoEvenings(r *RNG, _ awWords) (awStory, bool) {
	adult, child := r.Range(9, 16), r.Range(4, 8)
	adults, children, more, fewer := r.Range(5, 30), r.Range(6, 40), r.Range(2, 9), r.Range(2, 9)
	total := adults*adult + children*child
	ask := r.Intn(3)
	value := func(a, c int) int { return []int{a, c, a + c + more - fewer}[ask] }
	s := awStory{ordered: true,
		lines: []string{
			say("A theatre ticket costs %d euros for an adult and %d euros for a child.", adult, child),
			say("On Friday the adults and children in the theatre pay %d euros in total, and there are more children than adults.", total),
			say("On Saturday there are %d more adults and %d fewer children than on Friday, and now there are more adults than children.", more, fewer)},
		ask:    []string{"How many adults are there on Friday?", "How many children are there on Friday?", "How many adults and children are there together on Saturday?"}[ask],
		answer: value(adults, children),
	}
	all, friday, saturday, both := 0, 0, 0, 0
	for a := 0; a*adult <= total; a++ {
		if (total-a*adult)%child != 0 {
			continue
		}
		c := (total - a*adult) / child
		one, two := c > a, c >= fewer && a+more > c-fewer
		all++
		if one && two {
			both++
		} else {
			s.wrong = append(s.wrong, value(a, c))
			if one {
				friday++
			} else if two {
				saturday++
			}
		}
	}
	return s, children > adults && adults+more > children-fewer && children > fewer && both == 1 && friday > 0 && saturday > 0 && all >= 4 && all <= 9
}

// awShares: two people give each other shares, and the end is only known by comparison with the start. So the story can be
// told neither forwards nor backwards with numbers; the sum, which stays the same, is needed too.
func awShares(r *RNG, w awWords) (awStory, bool) {
	A, B, t := w.names[0], w.names[1], w.things[0]
	a, b, k, m := r.Range(15, 130), r.Range(15, 130), r.Range(2, 5), r.Range(2, 5)
	sum := a + b
	tell := func(a int) (end int, ok bool) { // what A has in the end
		if a%k != 0 || (sum-a+a/k)%m != 0 {
			return 0, false
		}
		return a - a/k + (sum-a+a/k)/m, true
	}
	end, ok := tell(a)
	more := end - b
	word := "more"
	if more < 0 {
		word = "fewer"
	}
	s := awStory{ordered: true,
		lines: []string{
			say("%s and %s have %d %s together.", A, B, sum, t), awSay(awShare, k, A, B, t), awSay(awShare, m, B, A, t),
			say("After these two gifts, %s has %d %s %s than %s had at the start.", A, max(more, -more), word, t, B)},
	}
	who := r.Intn(2)
	s.ask, s.answer = say("How many %s did %s have at the start?", t, w.names[who]), []int{a, b}[who]
	for x := 0; x <= sum; x++ { // other comparisons
		if e, ok := tell(x); ok && x != a && (e == sum-e+more || e == x+more || e == sum-x || e == sum-x-more) {
			s.wrong = append(s.wrong, []int{x, sum - x}[who])
		}
	}
	s.wrong = append(s.wrong, end, sum-end, []int{b, a}[who], (sum+more)/2, (sum-more)/2)
	return s, ok && max(more, -more) > 1 && a/k > 2 && (sum-end)/m > 2
}

// awDigitSum: two rests leave some ten candidates, and the sum of the digits one of them.
func awDigitSum(r *RNG, w awWords) (awStory, bool) {
	m := pick(r, [][2]int{{5, 9}, {6, 7}, {5, 11}, {7, 8}, {6, 11}, {7, 9}, {7, 10}, {8, 9}, {7, 11}})
	low, x := 100*r.Range(1, 3), 0
	high := low + 100*r.Range(4, 6)
	x = r.Range(low+1, high-1)
	sum := func(n int) int { return n/100 + n/10%10 + n%10 }
	A, t := w.names[0], w.things[0]
	s := awStory{
		lines: []string{
			say("In boxes of %d, %d of the %s are left over.", m[0], x%m[0], t), say("In bags of %d, %d of the %s are left over.", m[1], x%m[1], t),
			say("%s has more than %d and fewer than %d %s.", A, low, high, t), say("The three digits of the number of %s add up to %d.", t, sum(x))},
		ask:    say("How many %s does %s have?", t, A),
		answer: x,
	}
	found := 0
	for n := high - 1; n > low; n-- {
		one, two, digits := n%m[0] == x%m[0], n%m[1] == x%m[1], sum(n) == sum(x)
		if one && two && digits {
			found++
		}
		if n != x && one && two { // each candidate
			s.wrong = append(s.wrong, n)
		}
	}
	first := func(ok func(n int) bool) int {
		for n := low + 1; ; n++ {
			if ok(n) {
				return n
			}
		}
	}
	s.wrong = append(s.wrong, first(func(n int) bool { return n%m[0] == x%m[0] && sum(n) == sum(x) }), first(func(n int) bool { return n%m[1] == x%m[1] && sum(n) == sum(x) }))
	return s, found == 1 && x%m[0] != 0 && x%m[1] != 0 && len(s.wrong) >= 6
}
