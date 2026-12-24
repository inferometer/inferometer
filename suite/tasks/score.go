package tasks

import (
	"errors"
	"fmt"
	"math"
)

// The published task score and the paired comparison (BENCHMARK_SPEC §8.3b). API, jobs and web share these
// definitions; testdata/score_vectors.json holds input/output pairs for implementations in other languages.

const (
	// FixedPerFamily is the complete fixed set of one family (indexes 0..39). Only fixed items count in the score.
	FixedPerFamily = 40
	// MaxErrorsPerFamily and MaxErrorsTotal are the harness errors a suite 2 run may have and still be complete.
	// If every missing item was really wrong, the score is at most 4/40/8 = 1.25 points too high.
	MaxErrorsPerFamily = 2
	MaxErrorsTotal     = 4
	// minPerFamilyV1 is the suite 1.8 coverage rule, kept for suite major 1 runs.
	minPerFamilyV1 = 8

	z95 = 1.959964
	// scorePseudo is added to the right and to the wrong answers of each family, pairPseudo to each of the four
	// cells of a family's paired table, for the interval only. Without them a family with no wrong answer, or two
	// runs that never differ, would get a zero-width interval. Simulated coverage is 95-100% (spec §8.3b).
	scorePseudo = 0.25
	pairPseudo  = 0.125
)

// CoverageGap returns "" when the per-family tallies are a complete task suite whose score may be published and
// compared, else the reason. Result.Total is the number of scored fixed items (harness errors excluded). For suite
// major 1 it is the rule of suite 1.8: every family with at least 8 items.
func CoverageGap(suiteMajor int, rs []Result) string {
	byFam := map[string]int{}
	for _, r := range rs {
		if _, dup := byFam[r.Family]; dup {
			return "family " + r.Family + " is listed twice"
		}
		byFam[r.Family] = r.Total
	}
	missing := 0
	for _, f := range order {
		n, ok := byFam[f]
		switch {
		case !ok:
			return "family " + f + " has no score"
		case suiteMajor < 2 && n < minPerFamilyV1:
			return fmt.Sprintf("family %s has %d items, needs %d", f, n, minPerFamilyV1)
		case suiteMajor >= 2 && (n < FixedPerFamily-MaxErrorsPerFamily || n > FixedPerFamily):
			return fmt.Sprintf("family %s has %d of %d items", f, n, FixedPerFamily)
		}
		missing += FixedPerFamily - n
	}
	if len(byFam) != len(order) {
		return "unknown family"
	}
	if suiteMajor >= 2 && missing > MaxErrorsTotal {
		return fmt.Sprintf("%d items are missing, at most %d are allowed", missing, MaxErrorsTotal)
	}
	return ""
}

// MacroAverage is the task score: the unweighted mean of per-family accuracies (families with no items are
// skipped), with its 95% interval. Families are strata, so the variances of the family means add up:
//
//	halfwidth = 1.96 * sqrt(sum_f p_f*(1-p_f)/n_f) / F, with p_f = (correct+1/4)/(total+1/2), n_f = total+1/2
//
// centred on the mean of the p_f. The interval says how much the score depends on which items are in the suite. It
// is not the interval for the difference between two runs of the same suite: that is ComparePaired.
func MacroAverage(rs []Result) (mean, lo, hi float64) {
	n, centre, v := 0, 0.0, 0.0
	for _, r := range rs {
		if r.Total == 0 {
			continue
		}
		mean += r.Accuracy()
		nn := float64(r.Total) + 2*scorePseudo
		p := (float64(r.Correct) + scorePseudo) / nn
		centre += p
		v += p * (1 - p) / nn
		n++
	}
	if n == 0 {
		return 0, 0, 1
	}
	f := float64(n)
	mean /= f
	lo, hi = interval(mean, centre/f, z95*math.Sqrt(v)/f, 0, 1)
	return mean, lo, hi
}

// interval is centre±half, widened to include the point estimate and clipped to [min, max].
func interval(point, centre, half, min, max float64) (lo, hi float64) {
	lo, hi = math.Min(centre-half, point), math.Max(centre+half, point)
	return math.Max(lo, min), math.Min(hi, max)
}

// Outcome is one item of one run. Scored is false for a harness error or an unavailable item.
type Outcome struct {
	Family  string `json:"family"`
	Index   int    `json:"index"`
	Scored  bool   `json:"scored"`
	Correct bool   `json:"correct"`
}

// RunOutcomes are the graded items of one run and the suite major that generated them.
type RunOutcomes struct {
	SuiteMajor int       `json:"suite_major"`
	Items      []Outcome `json:"items"`
}

// Verdicts of ComparePaired.
const (
	VerdictAHigher       = "a_higher"
	VerdictBHigher       = "b_higher"
	VerdictNoDifference  = "no_difference_shown" // the interval contains 0; it does not prove equality
	VerdictNotEnoughData = "not_enough_items"
)

// Paired is the item-by-item comparison of two runs on the items both scored.
type Paired struct {
	Shared      int     `json:"shared"`
	BothCorrect int     `json:"both_correct"`
	OnlyA       int     `json:"only_a"`
	OnlyB       int     `json:"only_b"`
	BothWrong   int     `json:"both_wrong"`
	Diff        float64 `json:"diff"` // a minus b, mean over families of the mean item difference
	Lo          float64 `json:"lo"`
	Hi          float64 `json:"hi"`
	Verdict     string  `json:"verdict"`
}

// ErrSuiteMajor is returned for runs of different suite majors: they answered different items.
var ErrSuiteMajor = errors.New("task runs of different suite majors cannot be compared")

// MinSharedPerFamily is how many shared scored items every family needs for a verdict.
func MinSharedPerFamily(suiteMajor int) int {
	if suiteMajor >= 2 {
		return FixedPerFamily - 2*MaxErrorsPerFamily // two complete runs always reach it
	}
	return minPerFamilyV1
}

// ComparePaired compares two runs of the same model and quant on the same items. Because both runs answered the same
// items, item difficulty cancels out and the interval depends only on the items whose result differs. For family f with
// n shared items, b items only A solved and c items only B solved, with 1/8 added to b, c and the two other cells:
//
//	d_f = (b-c)/n,  v_f = ((b+c)/n - d_f^2)/n,  interval = mean(d_f) ± 1.96*sqrt(sum_f v_f)/F
//
// Diff itself uses the unadjusted counts. Challenge-seeded items (index >= SeededBase) are ignored: they differ
// between runs. The caller must match model, quant and answer channel; this function only enforces the suite major.
func ComparePaired(a, b RunOutcomes) (Paired, error) {
	if a.SuiteMajor != b.SuiteMajor {
		return Paired{}, ErrSuiteMajor
	}
	other := map[Ref]Outcome{}
	for _, o := range b.Items {
		if o.Index < SeededBase {
			other[Ref{o.Family, o.Index}] = o
		}
	}
	type cell struct{ n, onlyA, onlyB int }
	cells := map[string]*cell{}
	seen := map[Ref]bool{}
	var p Paired
	for _, x := range a.Items {
		ref := Ref{x.Family, x.Index}
		y, ok := other[ref]
		if !ok || seen[ref] || !x.Scored || !y.Scored {
			continue
		}
		seen[ref] = true
		c := cells[x.Family]
		if c == nil {
			c = &cell{}
			cells[x.Family] = c
		}
		c.n++
		p.Shared++
		switch {
		case x.Correct && y.Correct:
			p.BothCorrect++
		case x.Correct:
			p.OnlyA++
			c.onlyA++
		case y.Correct:
			p.OnlyB++
			c.onlyB++
		default:
			p.BothWrong++
		}
	}
	f, centre, v := 0.0, 0.0, 0.0
	enough := true
	for _, fam := range order { // fixed order: floating point sums must not depend on map order
		c := cells[fam]
		if c == nil {
			enough = false
			continue
		}
		enough = enough && c.n >= MinSharedPerFamily(a.SuiteMajor)
		f++
		p.Diff += float64(c.onlyA-c.onlyB) / float64(c.n)
		n := float64(c.n) + 4*pairPseudo
		ba, bb := float64(c.onlyA)+pairPseudo, float64(c.onlyB)+pairPseudo
		d := (ba - bb) / n
		centre += d
		v += ((ba+bb)/n - d*d) / n
	}
	if f == 0 {
		p.Lo, p.Hi, p.Verdict = -1, 1, VerdictNotEnoughData
		return p, nil
	}
	p.Diff /= f
	p.Lo, p.Hi = interval(p.Diff, centre/f, z95*math.Sqrt(v)/f, -1, 1)
	switch {
	case !enough:
		p.Verdict = VerdictNotEnoughData
	case p.Lo > 0:
		p.Verdict = VerdictAHigher
	case p.Hi < 0:
		p.Verdict = VerdictBHigher
	default:
		p.Verdict = VerdictNoDifference
	}
	return p, nil
}
