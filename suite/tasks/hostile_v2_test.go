package tasks

import (
	"strings"
	"testing"
	"time"
)

// Uploads come from anybody: no reply of the largest size may keep the grader busy. Normal replies take well under 1 ms.
func TestHostileRepliesAreCheap(t *testing.T) {
	const size = 16384
	fill := func(start, part, end string) string {
		return start + strings.Repeat(part, (size-len(start)-len(end))/len(part)) + end
	}
	replies := map[string]string{
		"tags":            fill("Final answer: ", "<a>", "1"),
		"boxes":           fill("Final answer: ", `\boxed{`, "1") + strings.Repeat("}", 2000),
		"dollars":         fill("Final answer: ", "$", "1") + strings.Repeat("$", 8000),
		"decoration":      fill("Final answer: 1", `".`, ""),
		"denied":          fill("", "not final answer:", ""),
		"denied, long":    fill("", "not the my our final answer: ", ""),
		"nested objects":  fill("Final answer: ", `{"":`, ""),
		"open braces":     fill("", "{", ""),
		"nested lists":    fill(`{"a":`, "[", ""),
		"grouped digits":  fill("", "111 ", "1111"),
		"digits":          fill("", "1", ""),
		"number words":    fill("", "one hundred ", ""),
		"dates":           fill("", "1 may 2 ", ""),
		"empty lines":     fill("Final answer:", "\n", "1"),
		"fences":          fill("Final answer:\n", "```\n", "1"),
		"answers":         fill("", "Final answer: 1\n", ""),
		"brackets":        fill("Final answer: 1 ", "(", ""),
		"spaces":          fill("Final answer: not", " ", "1"),
		"separators":      fill("Final answer: 1", " | ", ""),
		"bullets":         fill("", "- a\n", ""),
		"paragraphs":      fill("", "a\n\n", ""),
		"words":           fill("", "echo's ", ""),
		"commas":          fill("Final answer: ", "a, ", ""),
		"broken UTF-8":    fill("Final answer: ", "\xf0\x9f", ""),
		"combining marks": fill("Final answer: e", "\u0301", ""),
	}
	for _, fam := range Names(2) {
		for name, r := range replies {
			start := time.Now()
			for i := range 4 {
				it, _ := ItemAt(2, fam, i)
				GradeReply(2, 0, it, r, nil)
				AnswerFinished(fam, r)
			}
			if d := time.Since(start) / 4; d > 100*time.Millisecond {
				t.Errorf("%s, %s: %v per reply", fam, name, d)
			}
		}
	}
}
