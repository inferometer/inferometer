// Package tasks implements the P7 task suite (docs/BENCHMARK_SPEC.md §8): seeded,
// deterministic generators and graders. The same code runs on the client (to build
// prompts) and the server (to regenerate answer keys and re-grade), so everything
// here must be bit-for-bit reproducible across OS/arch: a local PRNG, no map
// iteration order dependence, no floating point in answers, no math/rand.
//
// Suite major 1 items come from each family's Generate, major 2 items from generatorsV2 (v2.go).
//
// Any change to a generator, template, vocabulary or seed salt changes
// items and therefore requires a suite MAJOR bump (SPEC §12). A grader change that
// applies only to new suite versions (GradeAt) can be MINOR; changing how an old
// version grades requires a MAJOR bump.
package tasks

import (
	"fmt"
	"math"
	"strings"
	"sync"
)

// Item is one generated task instance.
type Item struct {
	Family     string `json:"family"`
	Index      int    `json:"index"`
	Difficulty int    `json:"difficulty"`
	Prompt     string `json:"prompt"`
	// Answer is the reference answer. For most families it is the expected final
	// answer text. For "constraints" and "minutes" it is the encoded rule list the grader checks.
	Answer    string `json:"answer"`
	MaxTokens int    `json:"max_tokens"`
	// Forbidden are strings that must not appear in the output (two-sided grading, SPEC §8.3). No generator sets
	// any today; the client adds the model's chat-template control tokens at grading time.
	Forbidden []string `json:"forbidden,omitempty"`
}

// Family is a seeded generator of suite major 1 plus its grader. Both are frozen: the server regrades stored runs with them.
type Family interface {
	Name() string
	// Generate must be a pure function of (seed, difficulty). difficulty is 1..4.
	Generate(seed uint64, difficulty int) Item
	// Grade reports whether the raw model output answers item correctly.
	Grade(item Item, output string) bool
}

// familiesV1 and familiesV2 are the families of each suite major in canonical (SPEC §8.1) order. The score, the
// completeness rule, the uploads and the client all follow these lists, so taking a family out (or adding one) before a
// release is a change of one entry here.
var (
	familiesV1 = []string{"trace", "arith_word", "kv_retrieve", "constraints", "json_fill", "strings", "calendar", "logic_grid"}
	familiesV2 = []string{"trace", "arith_word", "doc_qa", "constraints", "json_fill", "strings", "calendar", "logic_grid", "minutes"}
)

func families(suiteMajor int) []string {
	if suiteMajor >= 2 {
		return familiesV2
	}
	return familiesV1
}

var registry = map[string]Family{}

// Register adds a family of suite major 1 (called from init in each family file).
func Register(f Family) { registry[f.Name()] = f }

// Names returns the family names of a suite major in canonical order.
func Names(suiteMajor int) []string { return append([]string(nil), families(suiteMajor)...) }

// Get looks up a suite major 1 family by name.
func Get(name string) (Family, bool) { f, ok := registry[name]; return f, ok }

// SeedFor is the stable item seed: FNV-1a 64 over "inferbench-suite-v<major>|<family>|<index>".
func SeedFor(suiteMajor int, family string, index int) uint64 {
	// Pre-rename salt kept on purpose: changing it regenerates every task item (suite MAJOR bump).
	s := fmt.Sprintf("inferbench-suite-v%d|%s|%d", suiteMajor, family, index)
	h := uint64(14695981039346656037)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return h
}

// DifficultyFor is the difficulty (1..4) used for item index i, in every family but doc_qa (docLevels).
func DifficultyFor(index int) int { return 1 + index%4 }

// Items generates n items (indexes 0..n-1) of a family for a suite major version.
// It returns nil for a family the suite major does not have.
func Items(suiteMajor int, family string, n int) []Item {
	var out []Item
	for i := 0; i < n; i++ {
		it, ok := ItemAt(suiteMajor, family, i)
		if !ok {
			return nil
		}
		out = append(out, it)
	}
	return out
}

// versionedFamily is implemented by a family whose grader changed in a suite MINOR. Callers that replay
// or regrade a stored run must use GradeAt so the version it was measured under is honoured.
type versionedFamily interface {
	GradeAt(suiteMajor, suiteMinor int, item Item, output string) bool
}

// Grade dispatches to the item's family grader with the original (strict) behaviour. It is kept for
// callers that have no suite version; new code should use GradeAt.
func Grade(item Item, output string) bool {
	f, ok := registry[item.Family]
	if !ok {
		return false
	}
	return f.Grade(item, output)
}

// Reference is a reply to the item that passes, for tests, examples and demo data.
func Reference(it Item) string {
	switch it.Family {
	case "constraints":
		return ConstraintsReference(it)
	case "minutes":
		return minutesReference(it)
	}
	return "Final answer: " + it.Answer
}

// GradeAt grades for a specific suite version. Whitespace-insensitive trace grading starts at suite 1.9;
// earlier versions keep their original strict comparison so regrading an old submission cannot rewrite
// its history. Suite major 2 has its own answer matching (gradeV2). Families without a version-dependent
// grader ignore the minor.
func GradeAt(suiteMajor, suiteMinor int, item Item, output string) bool {
	if suiteMajor >= 2 {
		_, ok := generatorsV2[item.Family]
		return ok && gradeV2(item, output)
	}
	f, ok := registry[item.Family]
	if !ok {
		return false
	}
	if v, ok := f.(versionedFamily); ok {
		return v.GradeAt(suiteMajor, suiteMinor, item, output)
	}
	return f.Grade(item, output)
}

// ---------- PRNG (splitmix64) ----------

// RNG is a splitmix64 generator. Its algorithm is frozen.
type RNG struct{ s uint64 }

func NewRNG(seed uint64) *RNG { return &RNG{s: seed} }

func (r *RNG) Next() uint64 {
	r.s += 0x9e3779b97f4a7c15
	z := r.s
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

// Intn returns a value in [0,n). n<=0 yields 0.
func (r *RNG) Intn(n int) int {
	if n <= 0 {
		return 0
	}
	return int(r.Next() % uint64(n))
}

// Range returns a value in [lo,hi] inclusive.
func (r *RNG) Range(lo, hi int) int { return lo + r.Intn(hi-lo+1) }

// Chance is true with probability pct/100.
func (r *RNG) Chance(pct int) bool { return r.Intn(100) < pct }

func pick[T any](r *RNG, xs []T) T { return xs[r.Intn(len(xs))] }

func shuffle[T any](r *RNG, xs []T) {
	for i := len(xs) - 1; i > 0; i-- {
		j := r.Intn(i + 1)
		xs[i], xs[j] = xs[j], xs[i]
	}
}

func clampDiff(d int) int {
	if d < 1 {
		return 1
	}
	if d > 4 {
		return 4
	}
	return d
}

// ---------- Answer extraction & normalization ----------

func asciiLower(s string) string {
	b := []byte(s)
	for i, c := range b {
		if c >= 'A' && c <= 'Z' {
			b[i] = c + 32
		}
	}
	return string(b)
}

// ExtractFinal returns the text after the last valid "Final answer:" marker
// (markdown decoration around the marker is tolerated), cleaned of markdown.
func ExtractFinal(output string) (string, bool) {
	low := asciiLower(output)
	const marker = "final answer"
	end := len(low)
	for {
		i := strings.LastIndex(low[:end], marker)
		if i < 0 {
			return "", false
		}
		j := i + len(marker)
		for j < len(output) && strings.IndexByte(" *_`\t", output[j]) >= 0 {
			j++
		}
		if j < len(output) && output[j] == ':' {
			rest := output[j+1:]
			lines := strings.Split(rest, "\n")
			for k, ln := range lines {
				c := cleanAnswer(ln)
				if c != "" {
					return c, true
				}
				if k == 0 && strings.TrimSpace(ln) != "" {
					// only decoration on the marker line: look at following lines
					continue
				}
			}
			return "", true
		}
		end = i
	}
}

// cleanAnswer trims whitespace, markdown emphasis/backticks, quotes and trailing periods.
func cleanAnswer(s string) string {
	for {
		t := strings.TrimSpace(s)
		t = strings.Trim(t, "*`_\"'")
		t = strings.TrimRight(t, ". ")
		t = strings.TrimSpace(t)
		if t == s {
			return t
		}
		s = t
	}
}

// NormalizeText: clean, case-fold, collapse whitespace.
func NormalizeText(s string) string {
	return strings.Join(strings.Fields(strings.ToLower(cleanAnswer(s))), " ")
}

// Normalize additionally canonicalizes numbers: "1,234", "1234.0", "$1234" -> "1234".
func Normalize(s string) string {
	t := NormalizeText(s)
	if n, ok := normNumber(t); ok {
		return n
	}
	return t
}

// normalizeTrace compares the trace answer's numbers/lists with whitespace treated as insignificant
// (suite 1.9): "5 | [1, 2, 3]" and "5|[1,2, 3]" are the same output, while "5 | [1, 23]" and
// "5 | [12, 3]" stay distinct because the separators are preserved. Earlier suite versions use the
// strict Normalize comparison (see traceFamily.GradeAt).
func normalizeTrace(s string) string {
	return strings.ReplaceAll(Normalize(s), " ", "")
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

func normNumber(t string) (string, bool) {
	neg := false
	if strings.HasPrefix(t, "-") {
		neg, t = true, t[1:]
	} else if strings.HasPrefix(t, "+") {
		t = t[1:]
	}
	t = strings.TrimPrefix(t, "$")
	ip, fp, hasFrac := strings.Cut(t, ".")
	if strings.Contains(ip, ",") {
		parts := strings.Split(ip, ",")
		if len(parts[0]) < 1 || len(parts[0]) > 3 {
			return "", false
		}
		for _, p := range parts[1:] {
			if len(p) != 3 {
				return "", false
			}
		}
		ip = strings.Join(parts, "")
	}
	if !isDigits(ip) || (hasFrac && fp != "" && !isDigits(fp)) {
		return "", false
	}
	ip = strings.TrimLeft(ip, "0")
	if ip == "" {
		ip = "0"
	}
	fp = strings.TrimRight(fp, "0")
	out := ip
	if fp != "" {
		out += "." + fp
	}
	if neg && out != "0" {
		out = "-" + out
	}
	return out, true
}

// gradeFinal is the standard grader: last "Final answer:" equals the reference after Normalize.
func gradeFinal(item Item, output string) bool {
	got, ok := ExtractFinal(output)
	return ok && got != "" && Normalize(got) == Normalize(item.Answer)
}

// ---------- Statistics ----------

// Wilson returns the 95% Wilson score interval for k successes out of n.
func Wilson(k, n int) (lo, hi float64) {
	if n <= 0 {
		return 0, 1
	}
	const z = 1.959964
	p := float64(k) / float64(n)
	nn := float64(n)
	den := 1 + z*z/nn
	centre := (p + z*z/(2*nn)) / den
	half := z * math.Sqrt(p*(1-p)/nn+z*z/(4*nn*nn)) / den
	lo, hi = centre-half, centre+half
	if lo < 0 {
		lo = 0
	}
	if hi > 1 {
		hi = 1
	}
	return lo, hi
}

// Result is a per-family tally.
type Result struct {
	Family  string `json:"family"`
	Correct int    `json:"correct"`
	Total   int    `json:"total"`
}

// Accuracy is Correct/Total (0 if empty).
func (r Result) Accuracy() float64 {
	if r.Total == 0 {
		return 0
	}
	return float64(r.Correct) / float64(r.Total)
}

// ---------- Challenge-seeded items ----------

// Seeded item indexes live at or above SeededBase, beyond the fixed per-family range (0..maxPerFamily-1),
// so a run's seeded items never collide with the fixed set.
const (
	SeededBase  = 1 << 20
	SeededSpan  = 1 << 20
	SeededCount = 8
)

// Ref names one item without generating it.
type Ref struct {
	Family string
	Index  int
}

// SeededRefs picks n distinct (family, index) pairs of a suite major as a pure function of the challenge seed.
// Client and server both call it, so the server can check and regrade exactly the items the
// client was asked to answer.
func SeededRefs(suiteMajor int, seed uint64, n int) []Ref {
	order := families(suiteMajor)
	r := NewRNG(seed ^ 0x1bf0c4a3d5e7f921)
	seen := map[Ref]bool{}
	var out []Ref
	for len(out) < n {
		ref := Ref{Family: order[r.Intn(len(order))], Index: SeededBase + r.Intn(SeededSpan)}
		if seen[ref] {
			continue
		}
		seen[ref] = true
		out = append(out, ref)
	}
	return out
}

// fixedV2 keeps the fixed major 2 items: puzzles and documents take a while to make, and client and server ask for them
// many times.
var fixedV2 sync.Map // Ref -> Item

// ItemAt generates the single item at index (pure; same result as Items(...)[index]).
func ItemAt(suiteMajor int, family string, index int) (Item, bool) {
	if index < 0 {
		return Item{}, false
	}
	d := DifficultyFor(index)
	var it Item
	if suiteMajor >= 2 {
		gen, ok := generatorsV2[family]
		if !ok {
			return Item{}, false
		}
		ref := Ref{family, index}
		if v, ok := fixedV2.Load(ref); ok && suiteMajor == 2 {
			return v.(Item), true
		}
		it = gen(SeedFor(suiteMajor, family, index), index)
		if family == "doc_qa" {
			d = docLevels[index%docQuestions]
		}
		it.Family, it.Index, it.Difficulty, it.MaxTokens = family, index, d, maxTokensV2[family]
		if index < FixedPerFamily && suiteMajor == 2 {
			fixedV2.Store(ref, it)
		}
		return it, true
	}
	f, ok := registry[family]
	if !ok {
		return Item{}, false
	}
	it = f.Generate(SeedFor(suiteMajor, family, index), d)
	it.Family, it.Index, it.Difficulty = family, index, d
	return it, true
}

// SeededItems generates the n items selected by seed.
func SeededItems(suiteMajor int, seed uint64, n int) []Item {
	var out []Item
	for _, ref := range SeededRefs(suiteMajor, seed, n) {
		if it, ok := ItemAt(suiteMajor, ref.Family, ref.Index); ok {
			out = append(out, it)
		}
	}
	return out
}
