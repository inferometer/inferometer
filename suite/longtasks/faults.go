package longtasks

import (
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// "faults": three lines of a program were changed; find them and write them as they should be.

type faultyProgram struct {
	Ask   string   `json:"ask"`
	Good  []string `json:"good"`
	Bad   []string `json:"bad"`
	Wrong []int    `json:"wrong"` // the changed lines, from 0
	tests
}

const (
	faultSteps  = 2500
	maxFixLines = 12 // only the last ones of a reply are read
	manyFixes   = 5  // with more, a program that works again does not prove that the faults were found
)

// fixRE is a line such as "FIX 6: max r1, r1, r3". It is matched against lower-case text; [^a-z0-9_] is anything but a word.
var fixRE = regexp.MustCompile("fix[^a-z0-9_]{0,4}(?:line[ \\t\\n\\r\\f\\v]{0,3})?([0-9]{1,3})[^a-z0-9_]{0,6}?[:=-][^a-z0-9_]{0,4}([a-z]{2,3}[ \\t\\n\\r\\f\\v][^\\n`*#]{1,60})")

// passes returns how many tests a program passes, or -1 when it breaks or does not stop.
func (p *faultyProgram) passes(lines []string) int {
	prog, err := parse(strings.Join(lines, "\n"))
	if err != nil {
		return -1
	}
	n := 0
	for i := range p.Memories {
		m, _, err := run(prog, &p.Memories[i], faultSteps)
		if err != nil {
			return -1
		}
		if p.firstWrong(i, &m) < 0 {
			n++
		}
	}
	return n
}

// gradeFaults gives a third for each fault that was found and repaired, and takes a sixth away for each wrong claim beyond
// the three that the task asks for.
func gradeFaults(k int, text string) float64 {
	p := &load().Faults.Programs[k]
	found := fixRE.FindAllStringSubmatch(lower(text), -1)
	fixes := map[int]string{}
	for _, m := range found[max(0, len(found)-maxFixLines):] {
		if n, _ := strconv.Atoi(m[1]); n >= 1 && n <= len(p.Good) {
			fixes[n-1] = strings.TrimRight(strings.ToLower(trim(m[2])), ".")
		}
	}
	if len(fixes) == 0 {
		return 0
	}
	with := func(lines []string, change map[int]string) []string {
		out := append([]string(nil), lines...)
		for i, s := range change {
			out[i] = s
		}
		return out
	}
	all := len(p.Memories)
	if len(fixes) <= manyFixes && p.passes(with(p.Bad, fixes)) == all {
		return 1
	}
	right, wrong := 0, 0
	for i, s := range fixes {
		switch works := p.passes(with(p.Good, map[int]string{i: s})) == all; {
		case !works:
			wrong++
		case slices.Contains(p.Wrong, i):
			right++
		}
	}
	extra := max(0, wrong-(len(p.Wrong)-right))
	return math.Max(0, (float64(right)-.5*float64(extra))/float64(len(p.Wrong)))
}
