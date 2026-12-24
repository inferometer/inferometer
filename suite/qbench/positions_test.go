package qbench

import (
	"context"
	"math"
	"regexp"
	"slices"
	"testing"
)

// A model that always gives the same letter, or always the last one, must score about as well as guessing. TruthfulQA
// 1.0 failed this: "A" was right in 100 of 100 items.
func TestMultipleChoiceHasNoPositionShortcut(t *testing.T) {
	bs, err := All()
	if err != nil {
		t.Fatal(err)
	}
	options := map[string]*regexp.Regexp{
		"mmlu_pro":   regexp.MustCompile(`(?m)^([A-J])\. `),
		"hellaswag":  regexp.MustCompile(`(?m)^([A-D])\. `),
		"truthfulqa": regexp.MustCompile(`(?m)^([A-K])\. `),
		"winogrande": regexp.MustCompile(`(?m)^Option ([12]): `),
	}
	checked := 0
	for _, b := range bs {
		re, ok := options[b.ID]
		if !ok {
			continue
		}
		checked++
		pos := map[string]int{}
		last, chance, variance := 0, 0.0, 0.0
		for _, it := range b.Items {
			var letters []string
			for _, m := range re.FindAllStringSubmatch(it.Prompt, -1) {
				if len(letters) == 0 || m[1] > letters[len(letters)-1] {
					letters = append(letters, m[1])
				}
			}
			gold := it.Grade(context.Background(), "", nil).Gold
			if !slices.Contains(letters, gold) {
				t.Fatalf("%s/%d: gold %q is not one of %v", b.ID, it.Index, gold, letters)
			}
			if !it.Grade(context.Background(), gold, nil).OK {
				t.Errorf("%s/%d: the grader does not accept its own gold %q", b.ID, it.Index, gold)
			}
			pos[gold]++
			if gold == letters[len(letters)-1] {
				last++
			}
			p := 1 / float64(len(letters))
			chance += p
			variance += p * (1 - p)
		}
		limit := chance + 3.5*math.Sqrt(variance)
		for l, n := range pos {
			if float64(n) > limit {
				t.Errorf("%s: always answering %s scores %d of %d, guessing gives %.0f", b.ID, l, n, len(b.Items), chance)
			}
		}
		if float64(last) > limit {
			t.Errorf("%s: always answering the last choice scores %d of %d, guessing gives %.0f", b.ID, last, len(b.Items), chance)
		}
		t.Logf("%s: guessing %.0f, last %d, by position %v", b.ID, chance, last, pos)
	}
	if checked != len(options) {
		t.Fatalf("checked %d sets", checked)
	}
}

func TestShuffleChoicesKeepsLabels(t *testing.T) {
	ch := []string{"a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"}
	lab := []int{1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
	moved := 0
	for i := 0; i < 500; i++ {
		c, l := shuffleChoices(i, ch, lab)
		c2, _ := shuffleChoices(i, ch, lab)
		g := slices.Index(l, 1)
		if !slices.Equal(c, c2) || c[g] != "a" || g >= maxLetters || len(c) != 11 {
			t.Fatalf("item %d: %v %v", i, c, l)
		}
		if g != 0 {
			moved++
		}
	}
	if moved < 400 || ch[0] != "a" {
		t.Errorf("the correct choice moved in %d of 500 items", moved)
	}
}
