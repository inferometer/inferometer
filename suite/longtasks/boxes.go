package longtasks

import (
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"
)

// "boxes": four boxes with counters and a lamp. Cards change them by rules, and the rules change on the way.

// state is the content of the boxes a to d, and 1 when the lamp is on.
type state [5]int

type rules struct {
	Limit int `json:"limit"`
	Div   int `json:"div"`
	Plus  int `json:"plus"`
	Odd   int `json:"odd"`
	Every int `json:"every"`
	Dir   int `json:"dir"`
}

type card struct {
	Box    string `json:"box"`
	Number int    `json:"number"`
	place  int    // its place in the whole game, from 1
	after  state
}

type turn struct {
	Ask    string `json:"ask"`
	Right  string `json:"right"`
	Rules  rules  `json:"rules"`
	Cards  []card `json:"cards"`
	before state
}

// play is the state after one card.
func play(s state, c card, r rules) state {
	i := int(c.Box[0] - 'a')
	if s[4] == 1 {
		s[i] = max(0, s[i]-c.Number)
	} else {
		s[i] += c.Number
	}
	if s[i] > r.Limit {
		half := s[i] / 2
		s[i] -= half
		s[(i+r.Dir+4)%4] += half
	}
	if s[i]%r.Div == 0 {
		s[4] = 1 - s[4]
	}
	smallest := func() (at int) {
		for k := range 4 {
			if s[k] < s[at] {
				at = k
			}
		}
		return at
	}
	if r.Odd > 0 && (s[0]+s[1]+s[2]+s[3])%2 == 1 {
		s[smallest()] += r.Odd
	}
	if r.Plus > 0 {
		s = addToTwin(s, r.Plus)
	}
	if r.Every > 0 && c.place%r.Every == 0 {
		lo, hi := smallest(), 0
		for k := range 4 {
			if s[k] > s[hi] {
				hi = k
			}
		}
		s[lo], s[hi] = s[hi], s[lo]
	}
	return s
}

// addToTwin adds n to the later box of the first pair with the same number.
func addToTwin(s state, n int) state {
	for p := range 4 {
		for q := p + 1; q < 4; q++ {
			if s[p] == s[q] {
				s[q] += n
				return s
			}
		}
	}
	return s
}

// A line of a reply is "12: <working> => a=44 b=166 c=33 d=89 lamp=off". Both patterns are matched against lower-case text;
// [^a-z0-9_] is anything but a word, also a line break.
var (
	cardRE  = regexp.MustCompile(`^[^a-z0-9_]{0,6}([0-9]{1,3})[^a-z0-9_]{0,4}:`)
	stateRE = regexp.MustCompile(`^=>[^a-z0-9_]{0,6}a` + isNumber + `b` + isNumber + `c` + isNumber + `d` + isNumber + `lamp[^a-z0-9_]{0,3}=[^a-z0-9_]{0,3}(on|off)`)
)

const (
	isNumber     = `[^a-z0-9_]{0,3}=[^a-z0-9_]{0,3}([0-9]{1,5})[^a-z0-9_]{1,6}`
	maxWorking   = 1200 // characters between the colon and the arrow
	maxStateSize = 512  // bytes; the longest text that stateRE matches is shorter
)

// readStates returns the states that a reply gives, by card. A later line about the same card replaces an earlier one.
func readStates(text string) map[int]state {
	text = lower(text)
	out := map[int]state{}
	for at := 0; at < len(text); {
		if n, s, end := readLine(text[at:]); end > 0 {
			out[n] = s
			at += end
		}
		nl := strings.IndexByte(text[at:], '\n')
		if nl < 0 {
			break
		}
		at += nl + 1
	}
	return out
}

// readLine reads one card at the start of s. end is where the state ends, 0 when there is none.
func readLine(s string) (n int, st state, end int) {
	m := cardRE.FindStringSubmatchIndex(s)
	if m == nil {
		return 0, st, 0
	}
	n, _ = strconv.Atoi(s[m[2]:m[3]])
	// Up to four signs may stand between the number and the colon, and a colon is such a sign too: the last one goes first.
	for colon := m[1] - 1; colon >= m[3]; colon-- {
		if s[colon] != ':' {
			continue
		}
		rest := s[colon+1:]
		if nl := strings.IndexByte(rest, '\n'); nl >= 0 {
			rest = rest[:nl]
		}
		for i, seen := 0, 0; i < len(rest) && seen <= maxWorking; seen++ {
			if strings.HasPrefix(rest[i:], "=>") {
				from := s[colon+1+i:]
				if f := stateRE.FindStringSubmatchIndex(from[:min(len(from), maxStateSize)]); f != nil {
					for k := range 4 {
						st[k], _ = strconv.Atoi(from[f[2+2*k]:f[3+2*k]])
					}
					if from[f[10]:f[11]] == "on" {
						st[4] = 1
					}
					return n, st, colon + 1 + i + f[1]
				}
			}
			_, size := utf8.DecodeRuneInString(rest[i:])
			i += size
		}
	}
	return 0, st, 0
}

// gradeBoxes is the mean over the cards of a round. A card is played from the state that the reply itself gave for the card
// before, so a slip costs one card: 1 when all is right, else up to half for the changes that are right.
func gradeBoxes(round int, text string) float64 {
	t := &load().Boxes.Turns[round+1]
	got := readStates(text)
	sum, prev := 0.0, t.before
	for _, c := range t.Cards {
		g, ok := got[c.place]
		if !ok {
			prev = c.after
			continue
		}
		want := play(prev, c, t.Rules)
		changed, right := 0, 0
		for i := range want {
			if want[i] != prev[i] || g[i] != prev[i] {
				changed++
				if g[i] == want[i] {
					right++
				}
			}
		}
		if g == want {
			sum++
		} else {
			sum += .5 * float64(right) / float64(changed)
		}
		prev = g
	}
	return sum / float64(len(t.Cards))
}
