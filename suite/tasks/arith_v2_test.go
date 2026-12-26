package tasks

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// The solvers below read only the text of an arith_word item and try every possible answer, so they also show that there
// is just one. They know nothing about how the item was made.

var arithNumbers = map[string]int{"half": 2, "third": 3, "quarter": 4, "fifth": 5, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "doubles": 2, "triples": 3}

// arithRead finds a sentence and returns its groups, numbers in digits or words as ints.
type arithRead func(re string) (nums []int, words []string)

func arithReader(t *testing.T, text string) arithRead {
	return func(re string) (nums []int, words []string) {
		m := regexp.MustCompile(re).FindStringSubmatch(text)
		must(t, m != nil, "nothing fits %q in\n%s", re, text)
		for _, w := range m[1:] {
			n, err := strconv.Atoi(w)
			if err != nil {
				n = arithNumbers[w]
			}
			nums, words = append(nums, n), append(words, w)
		}
		return nums, words
	}
}

func upTo(n int, ok func(x int) bool) (xs []int) {
	for x := 0; x <= n; x++ {
		if ok(x) {
			xs = append(xs, x)
		}
	}
	return xs
}

// arithTell runs a story of steps in its order. cur are the counts by name; ok is false when a part is no whole number.
func arithTell(story []string, cur map[string]int) (ok bool) {
	for _, s := range story {
		for _, r := range arithRules {
			if m := r.re.FindStringSubmatch(strings.TrimSuffix(s, ".")); m != nil && !r.f(m, cur) {
				return false
			}
		}
	}
	return true
}

var arithRules = []struct {
	re *regexp.Regexp
	f  func(m []string, own map[string]int) bool
}{
	{regexp.MustCompile(`^(\w+) starts with (\d+) \w+$`), func(m []string, o map[string]int) bool { o[m[1]] = atoi(m[2]); return true }},
	{regexp.MustCompile(`^(\w+) buys (\d+) more \w+$`), func(m []string, o map[string]int) bool { o[m[1]] += atoi(m[2]); return true }},
	{regexp.MustCompile(`^(\w+) loses (\d+) \w+$`), func(m []string, o map[string]int) bool { o[m[1]] -= atoi(m[2]); return o[m[1]] >= 0 }},
	{regexp.MustCompile(`^(\w+) receives (\d+) bags with (\d+) \w+ in each bag$`), func(m []string, o map[string]int) bool { o[m[1]] += atoi(m[2]) * atoi(m[3]); return true }},
	{regexp.MustCompile(`^(\w+)'s number of \w+ (doubles|triples)$`), func(m []string, o map[string]int) bool { o[m[1]] *= arithNumbers[m[2]]; return true }},
	{regexp.MustCompile(`^(\w+) gives (\d+) \w+ to (\w+)$`), func(m []string, o map[string]int) bool {
		o[m[1]] -= atoi(m[2])
		o[m[3]] += atoi(m[2])
		return o[m[1]] >= 0
	}},
	{regexp.MustCompile(`^(\w+) gives (\w+) exactly (?:one )?(half|third|quarter|fifth) of the \w+ that (\w+) has at this moment$`), func(m []string, o map[string]int) bool {
		k, g := o[m[1]], arithNumbers[m[3]]
		o[m[1]] -= k / g
		o[m[2]] += k / g
		return k%g == 0 && m[4] == m[1]
	}},
	{regexp.MustCompile(`^(\w+) buys as many \w+ as (\w+) has at this moment$`), func(m []string, o map[string]int) bool { o[m[1]] += o[m[2]]; return true }},
	{regexp.MustCompile(`^(\w+) sells exactly half of the \w+ that (\w+) has at this moment$`), func(m []string, o map[string]int) bool {
		k := o[m[1]]
		o[m[1]] /= 2
		return k%2 == 0 && m[2] == m[1]
	}},
}

// arithSolvers are found by the start of the question. Each returns all answers that fit the text.
var arithSolvers = []struct {
	ask   string
	level int
	solve func(g arithRead, story []string, ask string) []int
}{
	{`^(How many \w+ do \w+ and \w+ have in total at the end|At the end, how many more|How many \w+ does \w+ have at the end\?)`, 1, func(_ arithRead, story []string, ask string) []int {
		own := map[string]int{}
		if !arithTell(story, own) {
			return nil
		}
		if m := regexp.MustCompile(`does (\w+) have(?: than (\w+))?`).FindStringSubmatch(ask); m != nil {
			return []int{own[m[1]] - own[m[2]]}
		}
		n := 0
		for _, v := range own {
			n += v
		}
		return []int{n}
	}},
	{`^How many packs`, 2, func(g arithRead, _ []string, _ string) []int {
		guests, _ := g(`invites (\d+) guests`)
		each, _ := g(`Every guest gets (\d+) `)
		spare, _ := g(`wants (\d+) spare`)
		has, _ := g(`already has (\d+) `)
		pack, _ := g(`in packs of (\d+)\.`)
		enough := func(x int) bool { return has[0]+x*pack[0] >= guests[0]*each[0]+spare[0] }
		return upTo(200, func(x int) bool { return enough(x) && !enough(x-1) })
	}},
	{`^How many \w+ does the shop have now`, 2, func(g arithRead, _ []string, _ string) []int {
		a, _ := g(`A shop has (\d+) \w+\. .*sells (\d+)% of them\. .*sells one (\w+) of the rest\. .*evening (\d+) new`)
		return upTo(3000, func(x int) bool { // 100 and the part as common denominators
			return (x-a[3])*100*a[2] == a[0]*(100-a[1])*(a[2]-1)
		})
	}},
	{`^How many boxes`, 2, func(g arithRead, _ []string, _ string) []int {
		m, _ := g(`makes (\d+) \w+ every (\d+) minutes`)
		c, _ := g(`from (\d+):0?(\d+) to (\d+):0?(\d+), with one pause of (\d+) minutes`)
		box, _ := g(`boxes of (\d+)\.`)
		made := 0
		for left := c[2]*60 + c[3] - c[0]*60 - c[1] - c[4]; left >= m[1]; left -= m[1] {
			made += m[0]
		}
		return upTo(2000, func(x int) bool { return x*box[0] <= made && made < (x+1)*box[0] })
	}},
	{`^How many \w+ are left over`, 2, func(g arithRead, _ []string, _ string) []int {
		b, _ := g(`has (\d+) boxes with (\d+) \w+ in each box`)
		l, _ := g(`also has (\d+) loose`)
		f, _ := g(`among (\d+) friends`)
		return upTo(f[0]-1, func(x int) bool { return (b[0]*b[1]+l[0]-x)%f[0] == 0 })
	}},
	{`^How many cents`, 2, func(g arithRead, story []string, _ string) []int {
		p, _ := g(`discount of (\d+)%`)
		n, _ := g(`a note of (\d+) euros`)
		sum := 0
		for _, m := range regexp.MustCompile(`buys (\d+) \w+ for (\d+) cents each`).FindAllStringSubmatch(strings.Join(story, " "), -1) {
			sum += atoi(m[1]) * atoi(m[2])
		}
		return upTo(5000, func(x int) bool { return (n[0]*100-x)*100 == sum*(100-p[0]) })
	}},
	{`^How many \w+ does \w+ have at the start`, 3, func(g arithRead, story []string, ask string) []int {
		_, who := g(`(?:After all of this|At the end of this story), (\w+) has `)
		end, _ := g(`(?:After all of this|At the end of this story), \w+ has (\d+) `)
		must0 := strings.Contains(ask, who[0])
		return upTo(3000, func(x int) bool {
			own := map[string]int{who[0]: x}
			return must0 && arithTell(story, own) && own[who[0]] == end[0]
		})
	}},
	{`^How many \w+ did \w+ have before the gift`, 3, func(g arithRead, _ []string, ask string) []int {
		k, who := g(`^(?:\w+ (?:is|lives)[^.]*\. )?(\w+) has (\w+) times as many \w+ as (\w+)\.`)
		gift, _ := g(`gives (\d+) `)
		more, _ := g(`has (\d+) more`)
		return upTo(2000, func(x int) bool {
			for b := 0; b <= 500; b++ {
				a := k[1] * b
				if a-gift[0] == b+gift[0]+more[0] && (strings.Contains(ask, who[0]) && x == a || strings.Contains(ask, who[2]) && x == b) {
					return true
				}
			}
			return false
		})
	}},
	{`^What was the price in euros before the raise`, 3, func(g arithRead, _ []string, _ string) []int {
		a, _ := g(`by (\d+)%\. .*takes (\d+) euros off the new price\. .*now (\d+) euros`)
		return upTo(5000, func(x int) bool { return x*(100+a[0]) == 100*(a[1]+a[2]) })
	}},
	{`^How many points`, 3, func(g arithRead, _ []string, _ string) []int {
		a, _ := g(`After (\d+) games, \w+ has an average of (\d+) points\. .*gets (\d+) points in the first of them\. .*all games is (\d+) points`)
		return upTo(1000, func(x int) bool { return a[0]*a[1]+a[2]+x == a[3]*(a[0]+2) })
	}},
	{`^How many litres`, 3, func(g arithRead, _ []string, _ string) []int {
		a, _ := g(`is (\d+)/(\d+) full\. .*pours in (\d+) litres and later takes out (\d+) litres\. .*exactly (\d+)/(\d+) full`)
		return upTo(5000, func(x int) bool { return x > 0 && x*a[0]*a[5]+(a[2]-a[3])*a[1]*a[5] == x*a[4]*a[1] })
	}},
	{`^What is the smallest number`, 4, func(g arithRead, story []string, _ string) []int {
		low, _ := g(`has more than (\d+) `)
		rests := regexp.MustCompile(`In (?:boxes|bags|rows) of (\d+), (\d+) of the`).FindAllStringSubmatch(strings.Join(story, " "), -1)
		if len(rests) != 3 {
			return nil
		}
		all := upTo(2000, func(x int) bool {
			for _, m := range rests {
				if x%atoi(m[1]) != atoi(m[2]) {
					return false
				}
			}
			return x > low[0]
		})
		return all[:1]
	}},
	{`^What is the lowest price`, 4, func(g arithRead, story []string, _ string) []int {
		need, _ := g(`needs at least (\d+) `)
		packs := regexp.MustCompile(`A pack of (\d+) \w+ costs (\d+) euros`).FindAllStringSubmatch(strings.Join(story, " "), -1)
		best := 1 << 30
		for a := 0; a <= 60; a++ {
			for b := 0; b <= 60; b++ {
				if a*atoi(packs[0][1])+b*atoi(packs[1][1]) >= need[0] {
					best = min(best, a*atoi(packs[0][2])+b*atoi(packs[1][2]))
				}
			}
		}
		return []int{best}
	}},
	{`^How many \w+ (does \w+ have now|do \w+ and \w+ have together now)`, 4, func(g arithRead, _ []string, ask string) []int {
		x, who := g(`If (\w+) gave (\d+) \w+ to (\w+), both would have the same`)
		y, _ := g(`If instead \w+ gave (\d+) \w+ to \w+, \w+ would have (\w+) times as many`)
		var out []int
		for a := 0; a <= 400; a++ {
			for b := y[0]; b <= 400; b++ {
				if a-x[1] != b+x[1] || a+y[0] != y[1]*(b-y[0]) {
					continue
				}
				n := 0
				if strings.Contains(ask, who[0]) {
					n += a
				}
				if strings.Contains(ask, who[2]) {
					n += b
				}
				out = append(out, n)
			}
		}
		return out
	}},
	{`^How many (adults|children|seniors)`, 4, func(g arithRead, _ []string, ask string) []int {
		p, _ := g(`costs (\d+) euros for an adult, (\d+) euros for a child and (\d+) euros for a senior`)
		s, _ := g(`evening (\d+) tickets are sold for (\d+) euros`)
		k, _ := g(`are (\w+) times as many children as seniors`)
		var out []int
		for c := 0; c <= s[0]; c++ {
			for e := 0; c+e <= s[0]; e++ {
				if a := s[0] - c - e; c == k[0]*e && a*p[0]+c*p[1]+e*p[2] == s[1] {
					out = append(out, map[string]int{"adults": a, "children": c, "seniors": e}[strings.Fields(ask)[2]])
				}
			}
		}
		return out
	}},
	{`^How many minutes after leaving the village`, 4, func(g arithRead, _ []string, _ string) []int {
		v, _ := g(`walks (\d+) metres per minute`)
		u, _ := g(`leaves the village (\d+) minutes later on the same road and rides (\d+) metres`)
		p, _ := g(`After walking for (\d+) minutes, \w+ takes a break of (\d+) minutes`)
		walker, rider := 0, 0
		for minute := 1; minute < 20000; minute++ { // minute by minute
			if minute <= p[0] || minute > p[0]+p[1] {
				walker += v[0]
			}
			if minute > u[0] {
				rider += u[1]
			}
			if rider == walker {
				return []int{minute - u[0]}
			} else if rider > walker {
				return nil // they met between two minutes
			}
		}
		return nil
	}},
}

func TestArithV2IndependentSolver(t *testing.T) {
	aside := regexp.MustCompile(`^\w+ (?:is \d+ years old|lives at number \d+ of the street)\.$`)
	kinds, asides := map[string]int{}, 0
	for i := 0; i < seedsFor(t, 10000); i++ {
		it, _ := ItemAt(2, "arith_word", i)
		parts := strings.Split(it.Prompt, "\n\n")
		var story []string
		for _, s := range regexp.MustCompile(`[^.]+\.`).FindAllString(parts[0], -1) {
			if s = strings.TrimSpace(s); aside.MatchString(s) {
				asides++
			} else {
				story = append(story, s)
			}
		}
		hits := 0
		for k, s := range arithSolvers {
			if !regexp.MustCompile(s.ask).MatchString(parts[1]) {
				continue
			}
			hits++
			got := s.solve(arithReader(t, strings.Join(story, " ")), story, parts[1])
			must(t, len(got) == 1 && strconv.Itoa(got[0]) == it.Answer, "index %d: solver %v, key %s\n%s", i, got, it.Answer, it.Prompt)
			must(t, s.level == it.Difficulty, "index %d: a story of difficulty %d at %d", i, s.level, it.Difficulty)
			if i < FixedPerFamily {
				kinds[fmt.Sprint(s.level, "-", k)]++
			}
		}
		must(t, hits == 1, "index %d: %d solvers fit\n%s", i, hits, it.Prompt)
		must(t, atoi(it.Answer) > 0 && atoi(it.Answer) <= 5000, "index %d: answer %s", i, it.Answer)
		// Applying the numbers in the order of the text must not be enough, whatever the reader does with an aside.
		if it.Difficulty > 1 {
			must(t, awInOrder(parts[0]) != atoi(it.Answer) && awInOrder(strings.Join(story, " ")) != atoi(it.Answer), "index %d: solved by reading on\n%s", i, it.Prompt)
		}
	}
	must(t, asides > 100, "%d irrelevant numbers", asides)
	for k, n := range kinds {
		must(t, n == 2 || strings.HasPrefix(k, "1-") && n == 10, "%d fixed items of kind %s", n, k)
	}
	must(t, len(kinds) == 16, "kinds %v", kinds)
}

// What awInOrder means: the numbers of a text one after the other.
func TestArithInOrder(t *testing.T) {
	for text, want := range map[string]int{
		"Mia has 20 beads. Mia buys 5 more beads. Mia loses 3 beads.":     22,
		"A shop has 200 cards. It sells 25% of them. Then 10 new arrive.": 160,
		"Mia has 60 beads. The shop sells beads only in packs of 12.":     5,
		"Mia invites 9 guests. Every guest gets 4 beads.":                 36,
	} {
		if got := awInOrder(text); got != want {
			t.Errorf("%q = %d, want %d", text, got, want)
		}
	}
}
