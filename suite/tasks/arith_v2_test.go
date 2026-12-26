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

var arithNumbers = map[string]int{"half": 2, "third": 3, "quarter": 4, "fifth": 5, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "doubles": 2}

// arithRead finds a sentence and returns its groups, numbers in digits or words as ints.
type arithRead func(re string) (nums []int, words []string)

func arithReader(t *testing.T, text string) arithRead {
	return func(re string) (nums []int, words []string) {
		m := cachedRE(re).FindStringSubmatch(text)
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

var arithREs = map[string]*regexp.Regexp{}

func cachedRE(re string) *regexp.Regexp {
	if arithREs[re] == nil {
		arithREs[re] = regexp.MustCompile(re)
	}
	return arithREs[re]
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
	{regexp.MustCompile(`^(\w+) buys (\d+) more \w+$`), func(m []string, o map[string]int) bool { o[m[1]] += atoi(m[2]); return true }},
	{regexp.MustCompile(`^(\w+) loses (\d+) \w+$`), func(m []string, o map[string]int) bool { o[m[1]] -= atoi(m[2]); return o[m[1]] >= 0 }},
	{regexp.MustCompile(`^(\w+)'s number of \w+ (doubles)$`), func(m []string, o map[string]int) bool { o[m[1]] *= arithNumbers[m[2]]; return true }},
	{regexp.MustCompile(`^(\w+) gives (\w+) exactly (?:one )?(half|third|quarter|fifth) of the \w+ that (\w+) has at this moment$`), func(m []string, o map[string]int) bool {
		k, g := o[m[1]], arithNumbers[m[3]]
		o[m[1]] -= k / g
		o[m[2]] += k / g
		return k%g == 0 && m[4] == m[1]
	}},
}

// arithSolvers are found by the start of the question. Each returns all answers that fit the text.
var arithSolvers = []struct {
	ask   string
	level int
	solve func(g arithRead, story []string, ask string) []int
}{
	{`^How many packs`, 1, func(g arithRead, _ []string, _ string) []int {
		guests, _ := g(`invites (\d+) guests`)
		each, _ := g(`Every guest gets (\d+) `)
		spare, _ := g(`wants (\d+) spare`)
		has, _ := g(`already has (\d+) `)
		pack, _ := g(`in packs of (\d+)\.`)
		enough := func(x int) bool { return has[0]+x*pack[0] >= guests[0]*each[0]+spare[0] }
		return upTo(200, func(x int) bool { return enough(x) && !enough(x-1) })
	}},
	{`^How many \w+ does the shop have now`, 1, func(g arithRead, _ []string, _ string) []int {
		a, _ := g(`A shop has (\d+) \w+\. .*sells (\d+)% of them\. .*sells one (\w+) of the rest\. .*evening (\d+) new`)
		return upTo(3000, func(x int) bool { // 100 and the part as common denominators
			return (x-a[3])*100*a[2] == a[0]*(100-a[1])*(a[2]-1)
		})
	}},
	{`^How many boxes`, 1, func(g arithRead, _ []string, _ string) []int {
		m, _ := g(`makes (\d+) \w+ every (\d+) minutes`)
		c, _ := g(`from (\d+):0?(\d+) to (\d+):0?(\d+), with one pause of (\d+) minutes`)
		box, _ := g(`boxes of (\d+)\.`)
		made := 0
		for left := c[2]*60 + c[3] - c[0]*60 - c[1] - c[4]; left >= m[1]; left -= m[1] {
			made += m[0]
		}
		return upTo(2000, func(x int) bool { return x*box[0] <= made && made < (x+1)*box[0] })
	}},
	{`^How many \w+ are left over`, 1, func(g arithRead, _ []string, _ string) []int {
		b, _ := g(`has (\d+) boxes with (\d+) \w+ in each box`)
		l, _ := g(`also has (\d+) loose`)
		f, _ := g(`among (\d+) friends`)
		return upTo(f[0]-1, func(x int) bool { return (b[0]*b[1]+l[0]-x)%f[0] == 0 })
	}},
	{`^How many cents`, 1, func(g arithRead, story []string, _ string) []int {
		p, _ := g(`discount of (\d+)%`)
		n, _ := g(`a note of (\d+) euros`)
		sum := 0
		for _, m := range regexp.MustCompile(`buys (\d+) \w+ for (\d+) cents each`).FindAllStringSubmatch(strings.Join(story, " "), -1) {
			sum += atoi(m[1]) * atoi(m[2])
		}
		return upTo(5000, func(x int) bool { return (n[0]*100-x)*100 == sum*(100-p[0]) })
	}},
	{`^How many \w+ does \w+ have at the start`, 2, func(g arithRead, story []string, ask string) []int {
		_, who := g(`(?:After all of this|At the end of this story), (\w+) has `)
		end, _ := g(`(?:After all of this|At the end of this story), \w+ has (\d+) `)
		must0 := strings.Contains(ask, who[0])
		return upTo(3000, func(x int) bool {
			own := map[string]int{who[0]: x}
			return must0 && arithTell(story, own) && own[who[0]] == end[0]
		})
	}},
	{`^How many \w+ did \w+ have before the gift`, 2, func(g arithRead, _ []string, ask string) []int {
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
	{`^What was the price in euros before the raise`, 2, func(g arithRead, _ []string, _ string) []int {
		a, _ := g(`by (\d+)%\. .*takes (\d+) euros off the new price\. .*now (\d+) euros`)
		return upTo(5000, func(x int) bool { return x*(100+a[0]) == 100*(a[1]+a[2]) })
	}},
	{`^How many points`, 2, func(g arithRead, _ []string, _ string) []int {
		a, _ := g(`After (\d+) games, \w+ has an average of (\d+) points\. .*gets (\d+) points in the first of them\. .*all games is (\d+) points`)
		return upTo(1000, func(x int) bool { return a[0]*a[1]+a[2]+x == a[3]*(a[0]+2) })
	}},
	{`^How many litres`, 2, func(g arithRead, _ []string, _ string) []int {
		a, _ := g(`is (\d+)/(\d+) full\. .*pours in (\d+) litres and later takes out (\d+) litres\. .*exactly (\d+)/(\d+) full`)
		return upTo(5000, func(x int) bool { return x > 0 && x*a[0]*a[5]+(a[2]-a[3])*a[1]*a[5] == x*a[4]*a[1] })
	}},
	{`^What is the smallest number`, 3, func(g arithRead, story []string, _ string) []int {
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
	{`^What is the lowest price`, 3, func(g arithRead, story []string, _ string) []int {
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
	{`^How many \w+ (does \w+ have now|do \w+ and \w+ have together now)`, 3, func(g arithRead, _ []string, ask string) []int {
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
	{`^How many (adults|children|seniors)`, 3, func(g arithRead, _ []string, ask string) []int {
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
	{`^How many minutes does \w+ ride`, 3, func(g arithRead, _ []string, _ string) []int {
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

// arithHard are the solvers of difficulty 4. With skip = 1, 2, ... a solver makes the mistake of that name.
var arithHard = []struct {
	ask   string
	skips []string
	solve func(g arithRead, ask string, skip int) []int
}{
	{`^How many minutes after starting at the mill`, []string{"no rest", "no way from the mill", "the first speed all the time", "the last speed all the time", "both start together"}, func(g arithRead, _ string, skip int) []int {
		v, _ := g(`walks (\d+) metres per minute`)
		p, _ := g(`After walking for (\d+) minutes, \w+ rests for (\d+) minutes`)
		late, _ := g(`starts at a mill (\d+) minutes after`)
		far, _ := g(`it is (\d+) metres to the bridge`)
		u, _ := g(`rides (\d+) metres per minute for the first (\d+) minutes and (\d+) metres per minute after that`)
		switch skip {
		case 1:
			p[1] = 0
		case 2:
			far[0] = 0
		case 3:
			u[2] = u[0]
		case 4:
			u[0] = u[2]
		case 5:
			late[0] = 0
		}
		walker := func(t int) int { return v[0] * (min(t, p[0]) + max(0, t-p[0]-p[1])) }
		rider := func(t int) int { return u[0]*min(t, u[1]) + u[2]*max(0, t-u[1]) - far[0] }
		var met []int
		for t := 0; t <= 500; t++ { // the first minute at which the rider is not behind; must be level then
			if rider(t) < walker(t+late[0]) {
				continue
			}
			if rider(t) == walker(t+late[0]) || skip > 0 {
				met = append(met, t)
			}
			break
		}
		return met
	}},
	{`^What is the largest number of \w+ that`, []string{"no minimum", "the best pack first"}, func(g arithRead, _ string, skip int) []int {
		_, all := g(`(?s)^(.*)$`)
		var size, price []int
		for _, m := range cachedRE(`A pack of (\d+) \w+ costs (\d+) euros`).FindAllStringSubmatch(all[0], -1) {
			size, price = append(size, atoi(m[1])), append(price, atoi(m[2]))
		}
		limit, _ := g(`at least one pack of each of the three sizes and spends at most (\d+) euros`)
		if len(size) != 3 {
			return nil
		}
		least := 1
		if skip == 1 {
			least = 0
		}
		best := 0
		if skip == 2 { // one of each, then as many as possible of the pack with the lowest price for one thing
			i := 0
			for k := range size {
				if price[k]*size[i] < price[i]*size[k] {
					i = k
				}
			}
			return []int{size[0] + size[1] + size[2] + (limit[0]-price[0]-price[1]-price[2])/price[i]*size[i]}
		}
		for a := least; a <= 40; a++ {
			for b := least; b <= 40; b++ {
				for c := least; c <= 40; c++ {
					if a*price[0]+b*price[1]+c*price[2] <= limit[0] {
						best = max(best, a*size[0]+b*size[1]+c*size[2])
					}
				}
			}
		}
		return []int{best}
	}},
	{`^How many (adults|children|adults and children) are there (together )?on`, []string{"Friday only", "Saturday only", "the money only"}, func(g arithRead, ask string, skip int) []int {
		p, _ := g(`costs (\d+) euros for an adult and (\d+) euros for a child`)
		v, _ := g(`pay (\d+) euros in total, and there are more children than adults`)
		d, _ := g(`there are (\d+) more adults and (\d+) fewer children than on Friday, and now there are more adults than children`)
		var out []int
		for a := 0; a <= 200; a++ {
			for c := 0; c <= 300; c++ {
				friday, saturday := c > a, c >= d[1] && a+d[0] > c-d[1]
				if a*p[0]+c*p[1] != v[0] || !friday && skip != 2 && skip != 3 || !saturday && skip != 1 && skip != 3 {
					continue
				}
				switch {
				case strings.HasSuffix(ask, "Saturday?"):
					out = append(out, a+d[0]+c-d[1])
				case strings.Contains(ask, "adults"):
					out = append(out, a)
				default:
					out = append(out, c)
				}
			}
		}
		return out
	}},
	{`^How many \w+ did \w+ have at the start`, []string{"as many as the other had", "compared with the other at the end", "more and fewer mixed up"}, func(g arithRead, ask string, skip int) []int {
		sum, who := g(`(\w+) and (\w+) have (\d+) \w+ together`)
		more, words := g(`After these two gifts, (\w+) has (\d+) (more|fewer) \w+ than (\w+) had at the start\.`)
		by := more[1]
		if words[2] == "fewer" {
			by = -by
		}
		_, all := g(`(?s)^(.*)$`)
		switch skip {
		case 1:
			by = 0
		case 3:
			by = -by
		}
		story := cachedRE(`[^.]+\.`).FindAllString(all[0], -1)
		for i := range story {
			story[i] = strings.TrimSpace(story[i])
		}
		var out []int
		for a := 0; a <= sum[2]; a++ {
			own := map[string]int{who[0]: a, who[1]: sum[2] - a}
			start := map[string]int{who[0]: a, who[1]: sum[2] - a}
			if !arithTell(story, own) {
				continue
			}
			other := start[words[3]]
			if skip == 2 {
				other = own[words[3]]
			}
			if own[words[0]] == other+by {
				for _, name := range who[:2] {
					if strings.Contains(ask, " did "+name+" have") {
						out = append(out, start[name])
					}
				}
			}
		}
		return out
	}},
	{`^How many \w+ does \w+ have\?$`, []string{"no digit sum", "only the boxes", "only the bags"}, func(g arithRead, _ string, skip int) []int {
		a, _ := g(`In boxes of (\d+), (\d+) of the`)
		b, _ := g(`In bags of (\d+), (\d+) of the`)
		in, _ := g(`has more than (\d+) and fewer than (\d+) `)
		sum, _ := g(`The three digits of the number of \w+ add up to (\d+)`)
		all := upTo(999, func(x int) bool {
			digits := 0
			for _, c := range strconv.Itoa(x) {
				digits += int(c - '0')
			}
			return x > in[0] && x < in[1] && (x%a[0] == a[1] || skip == 3) && (x%b[0] == b[1] || skip == 2) && (digits == sum[0] || skip == 1)
		})
		if skip > 0 { // the first that fits
			return all[:1]
		}
		return all
	}},
}

var arithAside = regexp.MustCompile(`^\w+ (?:is \d+ years old|lives at number \d+ of the street)\.$`)

// arithParts splits a prompt into its story, without the numbers that do not matter, and its question.
func arithParts(prompt string) (all string, story []string, ask string, asides int) {
	parts := strings.Split(prompt, "\n\n")
	for _, s := range cachedRE(`[^.]+\.`).FindAllString(parts[0], -1) {
		if s = strings.TrimSpace(s); arithAside.MatchString(s) {
			asides++
		} else {
			story = append(story, s)
		}
	}
	return parts[0], story, parts[1], asides
}

// arithInOrder checks that applying the numbers in the order of the text is not enough, whatever the reader does with an
// aside.
func arithInOrder(t *testing.T, it Item, all string, story []string) {
	must(t, awInOrder(all) != atoi(it.Answer) && awInOrder(strings.Join(story, " ")) != atoi(it.Answer), "index %d: solved by reading on\n%s", it.Index, it.Prompt)
}

func TestArithV2IndependentSolver(t *testing.T) {
	kinds, asides := map[string]int{}, 0
	for i := 0; i < seedsFor(t, 20000); i++ {
		it, _ := ItemAt(2, "arith_word", i)
		if it.Difficulty == 4 {
			continue // TestArithHardIndependentSolver
		}
		all, story, ask, n := arithParts(it.Prompt)
		asides += n
		must(t, n <= 1, "index %d: %d irrelevant numbers", i, n)
		hits := 0
		for k, s := range arithSolvers {
			if !cachedRE(s.ask).MatchString(ask) {
				continue
			}
			hits++
			got := s.solve(arithReader(t, strings.Join(story, " ")), story, ask)
			must(t, len(got) == 1 && strconv.Itoa(got[0]) == it.Answer, "index %d: solver %v, key %s\n%s", i, got, it.Answer, it.Prompt)
			must(t, s.level == it.Difficulty, "index %d: a story of difficulty %d at %d", i, s.level, it.Difficulty)
			if i < FixedPerFamily {
				kinds[fmt.Sprint(s.level, "-", k)]++
			}
		}
		must(t, hits == 1, "index %d: %d solvers fit\n%s", i, hits, it.Prompt)
		must(t, atoi(it.Answer) > 0 && atoi(it.Answer) <= 5000, "index %d: answer %s", i, it.Answer)
		arithInOrder(t, it, all, story)
	}
	must(t, asides > 100, "%d irrelevant numbers", asides)
	for k, n := range kinds {
		must(t, n == 2, "%d fixed items of kind %s", n, k)
	}
	must(t, len(kinds) == 15, "kinds %v", kinds)
}

// 5,000 stories of each kind of difficulty 4: one answer, and another one for a reader who leaves out a condition.
func TestArithHardIndependentSolver(t *testing.T) {
	fixed, answers := map[int]int{}, map[string]int{}
	for n := 0; n < seedsFor(t, 5000*len(arithHard)); n++ {
		it, _ := ItemAt(2, "arith_word", 4*n+3)
		all, story, ask, asides := arithParts(it.Prompt)
		must(t, it.Difficulty == 4 && asides <= 1, "index %d: difficulty %d, %d irrelevant numbers", it.Index, it.Difficulty, asides)
		text, hits := strings.Join(story, " "), 0
		for k, s := range arithHard {
			if !cachedRE(s.ask).MatchString(ask) {
				continue
			}
			hits++
			got := s.solve(arithReader(t, text), ask, 0)
			must(t, len(got) == 1 && strconv.Itoa(got[0]) == it.Answer, "index %d: solver %v, key %s\n%s", it.Index, got, it.Answer, it.Prompt)
			for i, name := range s.skips {
				got := s.solve(arithReader(t, text), ask, i+1)
				must(t, len(got) != 1 || strconv.Itoa(got[0]) != it.Answer, "index %d: %q gives the right answer\n%s\n%s", it.Index, name, it.Prompt, it.Answer)
			}
			if it.Index < FixedPerFamily {
				fixed[k]++
			}
			answers[fmt.Sprint(k, " ", it.Answer)]++
		}
		must(t, hits == 1, "index %d: %d solvers fit\n%s", it.Index, hits, it.Prompt)
		must(t, len(it.Prompt) < 760, "index %d: %d characters", it.Index, len(it.Prompt))
		arithInOrder(t, it, all, story)
	}
	for k := range arithHard {
		must(t, fixed[k] == 2, "%d fixed items of kind %d", fixed[k], k)
	}
	for a, n := range answers {
		must(t, n <= seedsFor(t, 5000)/8, "answer %s comes %d times", a, n)
	}
}

// A model that always says the same number must not be right often.
func TestArithAnswersDoNotCluster(t *testing.T) {
	n := map[string]int{}
	for _, it := range Items(2, "arith_word", FixedPerFamily) {
		n[it.Answer]++
		must(t, n[it.Answer] <= 3, "%s is the answer of more than 3 fixed items", it.Answer)
	}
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
