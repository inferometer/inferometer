package passages

import (
	"strings"
	"testing"
)

func TestPassages(t *testing.T) {
	if Count() != 16 {
		t.Fatalf("%d passages", Count())
	}
	seen := map[string]bool{}
	for i := range Count() {
		s := Text(i)
		if len(s) < 1900 || len(s) > 2300 {
			t.Errorf("passage %d has %d bytes: they should all be about as long", i, len(s))
		}
		if seen[s[:40]] {
			t.Errorf("passage %d appears twice", i)
		}
		seen[s[:40]] = true
		if s != strings.TrimSpace(s) || strings.ContainsAny(s[len(s)-1:], ".!?\"") {
			t.Errorf("passage %d does not end inside a sentence: %q", i, s[len(s)-20:])
		}
	}
	if Text(Count()) != Text(0) {
		t.Error("the passages do not start over")
	}
}
