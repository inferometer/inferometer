package longtasks

import (
	"fmt"
	"math"
	"regexp"
	"strings"
)

// "cheaper": the same result as a slow program, at the lowest cost.

type cheaperProgram struct {
	Ask  string `json:"ask"`
	Slow string `json:"slow"`
	Best string `json:"best"` // the best known program
	tests
	slowCost, bestCost int
}

const (
	cheaperSteps = 5000
	maxOpenRows  = 500 // lines read from a reply without a code block
)

var (
	// codeLineRE is a line that looks like an instruction or a label. It is matched against lower-case text.
	codeLineRE = regexp.MustCompile(`^(?:(?:set|mul|ld|st|jmp|jlt|jge|jeq|jne|add|sub|and|or|xor|min|max|shl|shr)[ \t].{3,60}|end|[a-z_][a-z0-9_]{0,30}:)$`)
	languageRE = regexp.MustCompile(`^[a-zA-Z]*\n`)
)

// lower turns only ASCII letters into small ones.
func lower(s string) string {
	b := []byte(s)
	for i, c := range b {
		if c >= 'A' && c <= 'Z' {
			b[i] = c + 32
		}
	}
	return string(b)
}

// codeBlock is the last code block of a reply (its closing marks may be missing), or all lines that look like code when it
// has none.
func codeBlock(text string) (string, bool) {
	q := strings.Split(text, "```")
	if len(q) < 2 {
		var rows []string
		for _, l := range strings.Split(text, "\n") {
			if l = trim(l); codeLineRE.MatchString(lower(l)) && len(rows) < maxOpenRows {
				rows = append(rows, l)
			}
		}
		s := strings.Join(rows, "\n")
		return s, s != ""
	}
	b := q[len(q)-1]
	if len(q)%2 == 1 {
		b = q[len(q)-2]
	}
	return b[len(languageRE.FindString(b)):], true
}

// judge returns the cost of the program in a reply (0 = not right) and what the model is told about it.
func (p *cheaperProgram) judge(text string) (cost int, say string) {
	src, ok := codeBlock(text)
	if !ok {
		return 0, "There was no complete program in a code block."
	}
	broken := func(err error) (int, string) { return 0, "The program does not work: " + err.Error() + "." }
	prog, err := parse(src)
	if err != nil {
		return broken(err)
	}
	for i := range p.Memories {
		m, c, err := run(prog, &p.Memories[i], cheaperSteps)
		if err != nil {
			return broken(err)
		}
		cost = max(cost, c)
		if at := p.firstWrong(i, &m); at >= 0 {
			head := strings.ReplaceAll(fmt.Sprint(p.Memories[i][:9]), " ", ", ")
			return 0, fmt.Sprintf("Wrong result in a test: M[%d] is %d, but should be %d. In this test, M[0..8] was %s.", at, m[at], p.want[i][at], head)
		}
	}
	return cost, fmt.Sprintf("The result is right in all tests. The cost is %d.", cost)
}

// secondTry is what the conversation holds after the first reply: the program of that reply, and the verdict on it.
func secondTry(k int, reply string) (shown, next string) {
	cost, say := load().Cheaper.Programs[k].judge(reply)
	src, _ := codeBlock(reply)
	if src == "" {
		src = "(no complete program)"
	}
	if cost > 0 {
		say += " Make it cheaper still: which loads, jumps, counters or multiplications can go?"
	} else {
		say += " Correct it."
	}
	return "```\n" + trim(first(src, 3000)) + "\n```", say + " At most 8 short lines of thought, then give the whole program in one code block, without comments."
}

// cheaperPoints is 0 for the slow program and 1 for the best known: half for the way there on a log scale, half for being
// close to the best.
func cheaperPoints(k int, reply string) float64 {
	p := &load().Cheaper.Programs[k]
	c, _ := p.judge(reply)
	switch cost, slow, best := float64(c), float64(p.slowCost), float64(p.bestCost); {
	case c == 0 || cost >= slow:
		return 0
	case cost <= best:
		return 1
	default:
		return .5*math.Log(slow/cost)/math.Log(slow/best) + .5*math.Exp(-5*(cost/best-1))
	}
}
