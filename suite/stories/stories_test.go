package stories

import (
	"strings"
	"testing"
)

func TestStories(t *testing.T) {
	seen := map[string]bool{}
	for i := range Count() {
		if n := len(strings.Fields(subjects[i])); n < 12 || n > 30 {
			t.Errorf("subject %d has %d words: they should all be about as long", i, n)
		}
		if seen[subjects[i]] || strings.HasSuffix(subjects[i], ".") {
			t.Errorf("subject %d: %q", i, subjects[i])
		}
		seen[subjects[i]] = true
		if !strings.HasSuffix(After(i), Request(i)) {
			t.Errorf("request %d is not the last thing the model reads", i)
		}
	}
	if Request(Count()) != Request(0) {
		t.Error("the stories do not start over")
	}
}
