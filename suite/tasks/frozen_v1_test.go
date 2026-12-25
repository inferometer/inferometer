package tasks

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
	"testing"
)

// suite1Families is written out here on purpose: the list of suite 1 is history.
var suite1Families = []string{"trace", "arith_word", "kv_retrieve", "constraints", "json_fill", "strings", "calendar", "logic_grid"}

// TestMajor1GradingIsFrozen pins what the suite 1 grader says about right, wrong and odd replies. The server regrades
// stored suite 1 runs with it, so none of these verdicts may ever change.
func TestMajor1GradingIsFrozen(t *testing.T) {
	h := sha256.New()
	passed, total := 0, 0
	for _, fam := range suite1Families {
		for _, it := range Items(1, fam, 12) {
			body := it.Answer
			if fam == "constraints" {
				body = ConstraintsReference(it)
			}
			for _, reply := range []string{
				body, body + "\n", "Final answer: " + body, "**Final answer:** `" + body + "`.", "No final answer: " + body,
				"Final answer: " + body + "\nWait, it is 44.", "Final answer: " + body + " or 7", "Final answer: " + body + " (note)",
				"Final answer: " + body + " units", "Final answer:\n" + strings.ReplaceAll(body, " | ", "\n"), "Final answer: <" + body + ">",
				"Final answer: " + strings.ReplaceAll(body, "-", "−"), "Final answer: " + strings.ToUpper(body), "Final answer: " + strings.ReplaceAll(body, ", ", ","),
				"Final answer: " + strings.ReplaceAll(body, " | ", ", "), "Final answer: " + body + " " + body, "```\n" + body + "\n```", body + "…", body + " 😊",
				strings.ReplaceAll(body, "\n\n", "\n\n---\n\n"), strings.ReplaceAll(body, "echo", "echo's"), "", "Final answer:", "{", "Final answer: 0",
			} {
				for _, minor := range []int{2, 8, 9, 10} {
					ok := GradeAt(1, minor, it, reply)
					total++
					if ok {
						passed++
					}
					fmt.Fprintf(h, "%v", ok)
				}
				two, _ := GradeReply(1, 10, it, reply, []string{"<custom>"})
				fmt.Fprintf(h, "%v", two)
			}
		}
	}
	for seed := uint64(1); seed < 200; seed++ {
		fmt.Fprint(h, SeededRefs(1, seed, SeededCount))
	}
	if got := fmt.Sprintf("%d of %d %s", passed, total, hex.EncodeToString(h.Sum(nil)[:16])); got != frozenV1Grading {
		t.Errorf("suite 1 grading changed: %s", got)
	}
}

// Computed from the code before the families of suite 2 changed (commit f0b865a).
const frozenV1Grading = "3992 of 9600 4fc5a12efc1c7f0418ba25245e9aa9f1"
