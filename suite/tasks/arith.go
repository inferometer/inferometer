package tasks

import (
	"fmt"
	"strconv"
	"strings"
)

type arithWord struct{}

func init() { Register(arithWord{}) }

func (arithWord) Name() string                   { return "arith_word" }
func (arithWord) Grade(it Item, out string) bool { return gradeFinal(it, out) }

var (
	awNames = []string{"Mia", "Noah", "Priya", "Kenji", "Lena", "Omar", "Sofia", "Tariq", "Hana", "Lucas", "Amara", "Dmitri"}
	awItems = []string{"marbles", "stickers", "apples", "pencils", "coins", "books", "cards", "shells", "stamps", "buttons", "beads", "tickets"}
)

func (arithWord) Generate(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	name, thing := pick(r, awNames), pick(r, awItems)
	steps := 1 + d
	cur := r.Range(12, 60)
	var sb strings.Builder
	switch r.Intn(3) {
	case 0:
		fmt.Fprintf(&sb, "%s starts with %d %s.", name, cur, thing)
	case 1:
		fmt.Fprintf(&sb, "%s has a collection of %d %s.", name, cur, thing)
	default:
		fmt.Fprintf(&sb, "At the start of the week, %s owns %d %s.", name, cur, thing)
	}
	for s := 0; s < steps; s++ {
		for {
			switch r.Intn(6) {
			case 0:
				k := r.Range(3, 40)
				cur += k
				sb.WriteString(" " + pick(r, []string{
					fmt.Sprintf("Then %s buys %d more %s.", name, k, thing),
					fmt.Sprintf("A neighbour gives %s another %d %s.", name, k, thing),
				}))
			case 1:
				k := r.Range(2, 30)
				if k >= cur {
					continue
				}
				cur -= k
				sb.WriteString(" " + pick(r, []string{
					fmt.Sprintf("After that, %s gives away %d %s.", name, k, thing),
					fmt.Sprintf("Later, %d of the %s get lost.", k, thing),
				}))
			case 2:
				m, c := r.Range(2, 6), r.Range(2, 9)
				cur += m * c
				fmt.Fprintf(&sb, " %s then receives %d bags with %d %s in each bag and adds them all to the pile.", name, m, c, thing)
			case 3:
				if cur > 400 {
					continue
				}
				m := r.Range(2, 3)
				cur *= m
				if m == 2 {
					fmt.Fprintf(&sb, " The number of %s doubles.", thing)
				} else {
					fmt.Fprintf(&sb, " The number of %s triples.", thing)
				}
			case 4:
				var divs []int
				for g := 2; g <= 8; g++ {
					if cur%g == 0 && cur/g >= 2 {
						divs = append(divs, g)
					}
				}
				if len(divs) == 0 {
					continue
				}
				g := pick(r, divs)
				cur /= g
				fmt.Fprintf(&sb, " %s splits the %s equally into %d boxes and keeps just one box.", name, thing, g)
			default:
				if cur%2 != 0 || cur < 8 {
					continue
				}
				cur /= 2
				fmt.Fprintf(&sb, " %s sells exactly half of the %s.", name, thing)
			}
			break
		}
	}
	prompt := sb.String() + fmt.Sprintf("\n\nHow many %s does %s have now?\n\nThink step by step, then finish with `Final answer: <number>` (an integer, digits only).", thing, name)
	return Item{Family: "arith_word", Difficulty: d, Prompt: prompt, Answer: strconv.Itoa(cur), MaxTokens: 256}
}
