package tasks

import (
	"fmt"
	"strings"
)

type kvRetrieve struct{}

func init() { Register(kvRetrieve{}) }

func (kvRetrieve) Name() string { return "kv_retrieve" }

// KVTargetTokens maps difficulty 1..4 to the approximate context size (chars/4).
func KVTargetTokens(d int) int { return 2048 << (clampDiff(d) - 1) }

var (
	kvAdj   = []string{"amber", "silent", "crimson", "brisk", "hollow", "golden", "misty", "rusty", "lunar", "gentle", "bold", "frosty"}
	kvNoun  = []string{"falcon", "harbor", "violin", "canyon", "lantern", "glacier", "orchid", "compass", "thistle", "anvil", "meadow", "beacon"}
	kvWords = []string{"the", "river", "moves", "slowly", "past", "old", "stone", "houses", "where", "people", "gather", "every", "morning", "to", "trade", "bread", "tools", "and", "stories", "while", "children", "chase", "pigeons", "across", "wide", "square", "under", "pale", "sky", "a", "baker", "opens", "his", "shop", "early", "smoke", "rises", "from", "chimneys", "farmers", "bring", "carts", "of", "apples", "wind", "carries", "distant", "bells", "over", "rooftops", "no", "one", "hurries", "because", "day", "is", "long", "light", "warm"}
)

const b36 = "0123456789abcdefghijklmnopqrstuvwxyz"

func (kvRetrieve) Generate(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	target := KVTargetTokens(d) * 4
	npairs := KVTargetTokens(d) / 128
	if npairs < 16 {
		npairs = 16
	}
	type pair struct{ key, val string }
	seen := map[string]bool{}
	pairs := make([]pair, 0, npairs)
	for len(pairs) < npairs {
		k := fmt.Sprintf("%s-%s-%d", pick(r, kvAdj), pick(r, kvNoun), r.Range(100, 999))
		if seen[k] {
			continue
		}
		seen[k] = true
		v := []byte{'a' + byte(r.Intn(26))}
		for i := 0; i < 4; i++ {
			v = append(v, b36[r.Intn(36)])
		}
		v = append(v, 'a'+byte(r.Intn(26)))
		pairs = append(pairs, pair{k, string(v)})
	}
	// filler sentences
	var filler []string
	chars := 0
	pairChars := npairs * 48
	for chars < target-pairChars {
		n := r.Range(9, 18)
		w := make([]string, n)
		for i := range w {
			w[i] = pick(r, kvWords)
		}
		s := strings.ToUpper(w[0][:1]) + strings.Join(w, " ")[1:] + "."
		filler = append(filler, s)
		chars += len(s) + 1
	}
	total := len(filler) + npairs
	slots := make([]int, total)
	for i := range slots {
		slots[i] = i
	}
	shuffle(r, slots)
	pairAt := make(map[int]int, npairs) // slot -> pair index (lookup only, never iterated)
	for i := 0; i < npairs; i++ {
		pairAt[slots[i]] = i
	}
	var sb strings.Builder
	fi := 0
	for s := 0; s < total; s++ {
		if pi, ok := pairAt[s]; ok {
			fmt.Fprintf(&sb, "The access code for %s is %s.", pairs[pi].key, pairs[pi].val)
		} else {
			sb.WriteString(filler[fi])
			fi++
		}
		if s%6 == 5 {
			sb.WriteString("\n\n")
		} else {
			sb.WriteByte(' ')
		}
	}
	perm := make([]int, npairs)
	for i := range perm {
		perm[i] = i
	}
	shuffle(r, perm)
	q := perm[:3]
	prompt := "Below is a long document. Scattered inside it are sentences of the form \"The access code for <key> is <value>.\"\n\n--- DOCUMENT START ---\n" +
		strings.TrimSpace(sb.String()) + "\n--- DOCUMENT END ---\n\n" +
		fmt.Sprintf("What are the access codes for %s, %s and %s? Finish with `Final answer: <code1>, <code2>, <code3>` listing the three codes in that order, separated by commas.",
			pairs[q[0]].key, pairs[q[1]].key, pairs[q[2]].key)
	ans := pairs[q[0]].val + ", " + pairs[q[1]].val + ", " + pairs[q[2]].val
	return Item{Family: "kv_retrieve", Difficulty: d, Prompt: prompt, Answer: ans, MaxTokens: 64}
}

func splitCodes(s string) []string {
	parts := strings.Split(s, ",")
	for i := range parts {
		parts[i] = NormalizeText(parts[i])
	}
	return parts
}

func (kvRetrieve) Grade(it Item, out string) bool {
	got, ok := ExtractFinal(out)
	if !ok {
		return false
	}
	g, w := splitCodes(got), splitCodes(it.Answer)
	if len(g) != len(w) {
		return false
	}
	for i := range g {
		if g[i] != w[i] {
			return false
		}
	}
	return true
}
