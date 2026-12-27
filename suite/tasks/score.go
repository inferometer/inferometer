package tasks

import (
	"errors"
	"fmt"
	"math"
)

// The scores and the paired comparison of suite 1 (BENCHMARK_SPEC §8.3, §8.3c). API, jobs and web share these
// definitions; testdata/score_vectors.json holds input/output pairs for implementations in other languages.

const (
	// FixedPerFamily is the complete fixed set of one family of suite major 1 (indexes 0..39).
	FixedPerFamily = 40
	z95            = 1.959964
	// scorePseudo is added to the right and to the wrong answers of each family, pairPseudo to each of the four
	// cells of a family's paired table, for the interval only. Without them a family with no wrong answer, or two
	// runs that never differ, would get a zero-width interval. Simulated coverage is 95-100% (spec §8.3c).
	scorePseudo = 0.25
	pairPseudo  = 0.125
)

// Completeness says how many scored fixed items a complete task suite has. It is the only place for these numbers.
type Completeness struct {
	MinItems   int // smallest scored item count of any family
	MaxMissing int // largest number of unscored items over all families; negative = no limit
}

// FixedCount is the number of fixed items of a family. Only fixed items count in the score.
func FixedCount(suiteMajor int) int {
	if suiteMajor >= 2 {
		return 2 * quickPerKind
	}
	return FixedPerFamily
}

// CompletenessFor is the rule of a suite major. Suite 1 keeps its rule from 1.8: at least 8 items in every family. Suite 2 has a
// score when at most 2% of all answers are missing, wherever they are.
func CompletenessFor(suiteMajor int) Completeness {
	if suiteMajor >= 2 {
		return Completeness{MinItems: FixedCount(suiteMajor) - MaxQuickErrors, MaxMissing: MaxQuickErrors}
	}
	return Completeness{MinItems: 8, MaxMissing: -1}
}

// CoverageGap returns "" when the per-family tallies are a complete task suite whose score may be published and
// compared, else the reason. Result.Total is the number of scored fixed items (harness errors excluded).
func CoverageGap(suiteMajor int, rs []Result) string {
	rule := CompletenessFor(suiteMajor)
	byFam := map[string]int{}
	for _, r := range rs {
		byFam[r.Family] = r.Total
	}
	missing := 0
	for _, f := range families(suiteMajor) {
		n, ok := byFam[f]
		if !ok {
			return "family " + f + " has no score"
		}
		if n < rule.MinItems {
			return fmt.Sprintf("family %s has %d scored items, needs %d", f, n, rule.MinItems)
		}
		missing += FixedCount(suiteMajor) - n
	}
	if rule.MaxMissing >= 0 && missing > rule.MaxMissing {
		return fmt.Sprintf("%d items are missing, at most %d are allowed", missing, rule.MaxMissing)
	}
	return ""
}

// QuickScore is the score of suite major 2: right answers of all scored ones, 0 to 100. ok is false when it is not a complete run
// (CoverageGap says why). It has no interval: the two forms of a question are not independent, and runs are compared answer by
// answer (QuickAnswer), not by their scores alone.
func QuickScore(rs []Result) (score float64, ok bool) {
	right, scored := 0, 0
	for _, r := range rs {
		right, scored = right+r.Correct, scored+r.Total
	}
	if CoverageGap(2, rs) != "" {
		return 0, false
	}
	return 100 * float64(right) / float64(scored), true
}

// MacroAverage is the task score of suite major 1: the unweighted mean of per-family accuracies (families with no items are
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

// Grades of the fixed items of one family are a string with one byte per item index.
const (
	ItemPass     = '1'
	ItemFail     = '0'
	ItemUnscored = '-' // harness error, or an item that did not fit the served context
)

// RunGrades are the graded fixed items of one run (family -> grade string) and the suite major that generated them.
// Challenge-seeded items differ between runs and must not be included.
type RunGrades struct {
	SuiteMajor int               `json:"suite_major"`
	Items      map[string]string `json:"items"`
}

// Verdicts of ComparePaired.
const (
	VerdictAHigher       = "a_higher"
	VerdictBHigher       = "b_higher"
	VerdictNoDifference  = "no_difference_shown" // the interval contains 0; it does not prove equality
	VerdictNotEnoughData = "not_enough_items"
)

// Paired is the item-by-item comparison of two groups of runs on the items both scored.
type Paired struct {
	Items   int     `json:"items"`    // items scored on both sides
	ABetter int     `json:"a_better"` // of these, items that A solves more often
	BBetter int     `json:"b_better"`
	Diff    float64 `json:"diff"` // A minus B, mean over families of the mean item difference
	Lo      float64 `json:"lo"`
	Hi      float64 `json:"hi"`
	Verdict string  `json:"verdict"`
}

// ErrSuiteMajor is returned for runs that are not all of suite major 1: the majors have different items, and runs of major 2 are
// compared answer by answer, without a verdict.
var ErrSuiteMajor = errors.New("only task runs of suite 1 can be compared item by item with a verdict")

// ComparePaired compares two runs, or two groups of runs, of suite major 1 with the same model and quant on the same items. Because both
// sides answered the same items, item difficulty cancels out and the interval depends only on the items whose result
// differs. An item's value is the mean over the runs of its group, so repeated runs do not add items. For family f with
// n shared items and item differences d_i, and with two half-discordant pseudo-items (1/8 in each of the four cells):
//
//	m_f = sum(d_i)/(n+1/2),  v_f = ((sum(d_i^2)+1/4)/(n+1/2) - m_f^2)/(n+1/2)
//	interval = mean(m_f) ± 1.96*sqrt(sum_f v_f)/F
//
// Diff is the mean over families of sum(d_i)/n, without pseudo-items. The caller must match model, quant and answer
// channel; this function only enforces the suite major.
func ComparePaired(a, b []RunGrades) (Paired, error) {
	none := Paired{Lo: -1, Hi: 1, Verdict: VerdictNotEnoughData}
	if len(a) == 0 || len(b) == 0 {
		return none, nil
	}
	const major = 1
	for _, side := range [][]RunGrades{a, b} {
		for _, r := range side {
			if r.SuiteMajor != major {
				return Paired{}, ErrSuiteMajor
			}
		}
	}
	var p Paired
	f, centre, v := 0.0, 0.0, 0.0
	enough := true
	for _, fam := range families(major) { // fixed order: floating point sums must not depend on map order
		pa, pb := itemMeans(a, fam), itemMeans(b, fam)
		n, sum, sq := 0, 0.0, 0.0
		for i := 0; i < len(pa) && i < len(pb); i++ {
			if pa[i] < 0 || pb[i] < 0 {
				continue
			}
			d := pa[i] - pb[i]
			n, sum, sq = n+1, sum+d, sq+d*d
			if d > 0 {
				p.ABetter++
			} else if d < 0 {
				p.BBetter++
			}
		}
		enough = enough && n >= CompletenessFor(major).MinItems // how many shared scored items every family needs for a verdict
		if n == 0 {
			continue
		}
		f++
		p.Items += n
		p.Diff += sum / float64(n)
		m := float64(n) + 4*pairPseudo
		d := sum / m
		centre += d
		v += ((sq+2*pairPseudo)/m - d*d) / m
	}
	if f == 0 {
		return none, nil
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

// itemMeans is the mean pass rate per item index of one family over a group's runs, -1 where no run scored the item.
func itemMeans(runs []RunGrades, family string) []float64 {
	var sum, n []float64
	for _, r := range runs {
		for i, c := range []byte(r.Items[family]) {
			if i >= len(n) {
				sum, n = append(sum, 0), append(n, 0)
			}
			switch c {
			case ItemPass:
				sum[i]++
				n[i]++
			case ItemFail:
				n[i]++
			}
		}
	}
	for i := range n {
		if n[i] == 0 {
			sum[i] = -1
		} else {
			sum[i] /= n[i]
		}
	}
	return sum
}
