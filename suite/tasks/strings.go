package tasks

import (
	"fmt"
	"strings"
)

type stringsFamily struct{}

func init() { Register(stringsFamily{}) }

func (stringsFamily) Name() string                   { return "strings" }
func (stringsFamily) Grade(it Item, out string) bool { return gradeFinal(it, out) }

var strWords = []string{"orchard", "lantern", "harvest", "compass", "meadow", "signal", "bridge", "marble", "winter", "pocket", "silver", "garden", "thunder", "whisper", "candle", "pepper", "violet", "anchor", "basket", "copper", "dragon", "engine", "forest", "island", "jungle", "kitten", "ladder", "mirror", "needle", "planet"}

const (
	cons  = "bcdfghjklmnprstvz"
	vowel = "aeiou"
)

func pseudoWord(r *RNG, syl int) string {
	var b []byte
	for i := 0; i < syl; i++ {
		b = append(b, cons[r.Intn(len(cons))], vowel[r.Intn(len(vowel))])
	}
	if r.Chance(50) {
		b = append(b, cons[r.Intn(len(cons))])
	}
	return string(b)
}

func reverseString(s string) string {
	b := []byte(s)
	for i, j := 0, len(b)-1; i < j; i, j = i+1, j-1 {
		b[i], b[j] = b[j], b[i]
	}
	return string(b)
}

func caesar(s string, shift int) string {
	b := []byte(s)
	for i, c := range b {
		if c >= 'a' && c <= 'z' {
			b[i] = byte('a' + ((int(c-'a')+shift)%26+26)%26)
		}
	}
	return string(b)
}

func sentenceOf(r *RNG, n int) []string {
	w := make([]string, n)
	for i := range w {
		w[i] = pick(r, strWords)
	}
	return w
}

func (stringsFamily) Generate(seed uint64, difficulty int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	var prompt, ans string
	switch r.Intn(5) {
	case 0:
		w := pseudoWord(r, 2+d*2)
		prompt = fmt.Sprintf("Reverse the string \"%s\" character by character (the last character becomes the first).", w)
		ans = reverseString(w)
	case 1:
		w := pseudoWord(r, 1+d)
		k := r.Range(1, 25)
		if r.Chance(50) {
			prompt = fmt.Sprintf("Apply a Caesar cipher to \"%s\", shifting every letter forward by %d positions in the alphabet (wrapping z to a).", w, k)
			ans = caesar(w, k)
		} else {
			prompt = fmt.Sprintf("Apply a Caesar cipher to \"%s\", shifting every letter backward by %d positions in the alphabet (wrapping a to z).", w, k)
			ans = caesar(w, -k)
		}
	case 2:
		words := sentenceOf(r, 6+3*d)
		letter := string(rune('a' + r.Intn(26)))
		if r.Chance(70) {
			letter = string("aeiortn"[r.Intn(7)])
		}
		text := strings.Join(words, " ")
		prompt = fmt.Sprintf("How many times does the letter \"%s\" appear in the following text (count lowercase occurrences only)?\n\n%s", letter, text)
		ans = fmt.Sprint(strings.Count(text, letter))
	case 3:
		n := 3 + d
		seen := map[string]bool{}
		var words []string
		for len(words) < n {
			w := pick(r, strWords)
			if !seen[w] {
				seen[w] = true
				words = append(words, w)
			}
		}
		sorted := append([]string(nil), words...)
		for i := 1; i < len(sorted); i++ { // insertion sort, no dependence on sort stability
			for j := i; j > 0 && sorted[j] < sorted[j-1]; j-- {
				sorted[j], sorted[j-1] = sorted[j-1], sorted[j]
			}
		}
		prompt = fmt.Sprintf("Sort these words in alphabetical order: %s.\nGive them separated by single spaces.", strings.Join(words, ", "))
		ans = strings.Join(sorted, " ")
	default:
		words := sentenceOf(r, 6+2*d)
		n := r.Range(2, len(words))
		prompt = fmt.Sprintf("What is word number %d (counting from 1) in this sentence?\n\n%s", n, strings.Join(words, " "))
		ans = words[n-1]
	}
	prompt += "\n\nFinish with `Final answer: <answer>`."
	return Item{Family: "strings", Difficulty: d, Prompt: prompt, Answer: ans, MaxTokens: 128}
}
