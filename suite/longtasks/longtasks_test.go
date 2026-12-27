package longtasks

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// stored is one task of one run, with the points that the prototype gave.
type stored struct {
	Run     string    `json:"run"`
	Task    string    `json:"task"`
	Replies []*string `json:"replies"` // null = the request failed
	Points  []float64 `json:"points"`
	Score   *float64  `json:"score"`
	Prompts string    `json:"prompts"` // hash of all conversations, with these replies in them
}

func hashPrompts(id string, replies []Reply) string {
	var parts []string
	for i := range Rounds(id) {
		prev := ""
		if i > 0 && i <= len(replies) {
			prev = replies[i-1].Text
		}
		for _, m := range Messages(id, i, prev) {
			parts = append(parts, m.Role, m.Content)
		}
	}
	sum := sha256.Sum256([]byte(strings.Join(parts, "\x00")))
	return hex.EncodeToString(sum[:])
}

// TestSameAsPrototype compares prompts and points with the prototype's, on real replies of three models. Every file in testdata
// is read: export_go.py writes one from any stored results.
func TestSameAsPrototype(t *testing.T) {
	files, _ := filepath.Glob("testdata/*.json")
	checked, replies := 0, 0
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		var all []stored
		if err := json.Unmarshal(b, &all); err != nil {
			t.Fatal(err)
		}
		for _, s := range all {
			rs := make([]Reply, len(s.Replies))
			for i, r := range s.Replies {
				if rs[i].Missing = r == nil; r != nil {
					rs[i].Text = *r
				}
			}
			if got := hashPrompts(s.Task, rs); got != s.Prompts {
				t.Errorf("%s %s: other prompts than the prototype", s.Run, s.Task)
			}
			got := Points(s.Task, rs)
			for i := range s.Points {
				if len(got) != len(s.Points) || math.Abs(got[i]-s.Points[i]) > 1e-9 {
					t.Errorf("%s %s round %d: %v points, the prototype gave %v\n%q", s.Run, s.Task, i+1, got[i], s.Points[i], rs[i].Text)
				}
				replies++
			}
			if score, ok := Score(got); ok && (s.Score == nil || math.Abs(score-*s.Score) > 1e-9) {
				t.Errorf("%s %s: score %v", s.Run, s.Task, score)
			}
			checked++
		}
	}
	t.Logf("%d tasks with %d replies", checked, replies)
	if checked < 9 {
		t.Errorf("only %d stored tasks", checked)
	}
}

// The prompts as a whole: a change needs a suite MAJOR bump.
func TestPromptsArePinned(t *testing.T) {
	for id, want := range map[string]string{
		Faults:  "dd5162828222b393c79e8236d1c689cc25606aea81f89d9e0d4858cfdbd20e91",
		Boxes:   "881bba28182269279a15c0e5499b55d5f0fa0f76a8ab3211da265df6b88f7c63",
		Cheaper: "cd34fd05a57f2c92a9f9917917b79d1bee6759bcd2912cd52ad08ad741c67d01",
	} {
		if got := hashPrompts(id, nil); got != want {
			t.Errorf("%s: %s", id, got)
		}
	}
}

func TestReferenceRepliesGetAllPoints(t *testing.T) {
	scores := map[string]float64{}
	for _, id := range IDs {
		rs := make([]Reply, Rounds(id))
		for i := range rs {
			rs[i].Text = Reference(id, i)
		}
		s, ok := Score(Points(id, rs))
		if scores[id] = s; !ok || s != 100 {
			t.Errorf("%s: %v %v %v", id, s, ok, Points(id, rs))
		}
	}
	if total, ok := Total(scores); !ok || math.Abs(total-100) > 1e-9 {
		t.Errorf("total %v %v", total, ok)
	}
}

func TestMissingRounds(t *testing.T) {
	right := func(id string) []Reply {
		rs := make([]Reply, Rounds(id))
		for i := range rs {
			rs[i].Text = Reference(id, i)
		}
		return rs
	}
	one := right(Boxes)
	one[3].Missing = true
	if s, ok := Score(Points(Boxes, one)); !ok || s != 100 {
		t.Errorf("one missing round: %v %v", s, ok)
	}
	one[4].Missing = true
	if _, ok := Score(Points(Boxes, one)); ok {
		t.Error("a score with two missing rounds")
	}
	if _, ok := Score(Points(Faults, right(Faults)[:9])); ok {
		t.Error("a score for a task that was stopped")
	}
	if _, ok := Score(Points(Cheaper, nil)); ok {
		t.Error("a score without replies")
	}
	first := right(Cheaper)
	first[2].Missing = true // the second try at that program does not count without the first
	if p := Points(Cheaper, first); p[2] != NotCounted || p[3] != NotCounted || p[4] != 1 {
		t.Errorf("%v", p)
	}
	if _, ok := Total(map[string]float64{Faults: 50, Boxes: 50}); ok {
		t.Error("a total of two tasks")
	}
}

// Replies are untrusted: no reply may take long, panic, or earn points by its form.
func TestHostileReplies(t *testing.T) {
	rep := strings.Repeat
	hostile := []string{"", "```", "```\n```", "```\n" + rep("a:\njmp a\n", 150) + "```", "```\nset r9, 1\n```", "```\n" + rep("x", 50000) + "\n```", rep("```", 20000),
		rep("FIX ", 15000), "FIX 1: " + rep("add ", 9000), "FIX 99999999999999: add r1, r1, 1", "FIX ٣: add r1, r1, ١", "FIX 1" + rep(" ", 50000),
		rep("FIX 7: jmp loop\n", 1000), rep("9: => a=1 b=1 c=1 d=1 lamp=on\n", 1500), rep("9", 60000), "9: " + rep("=>", 20000), "9::::" + rep("=>", 600), rep("\n\n\n\n\n9::::"+rep("=>", 300), 40),
		rep("\n\n\n\n\n\n9::::"+rep("=>a=1 b=1 c=1 d=1 lamp", 50), 20), "9: " + rep("a = ", 12000), rep("=> a=1", 9000), rep("\n", 60000), "\x00\xed\xa0\x80\xff" + rep("\xf0\x9f", 9000),
		"```\nset r0, 1\nshl r0, r0, 31\nl:\nmul r0, r0, r0\njmp l\n```", "```\nld r0, 0, 99\nend\n```", "```\nend\n```", rep("(", 50000),
		"```\n" + rep("add r0, r0, 1\n", 399) + "jmp a\na:\n```", rep("l:\n", 20000), "```\nld r0, 999999999, 999999999\n```",
		"FIX 1: jmp next\nFIX 2: jmp next\nFIX 3: jmp loop\nFIX 4: jmp loop\nFIX 5: jmp loop\nFIX 6: jmp loop\nFIX 7: jmp loop\nFIX 8: jmp loop\nFIX 9: jmp loop\nFIX 10: jmp loop\nFIX 11: jmp loop\nFIX 12: jmp loop"}
	for _, id := range IDs {
		slowest, top := time.Duration(0), 0.0
		for n, h := range hostile {
			rs := make([]Reply, Rounds(id))
			for i := range rs {
				rs[i].Text = h
			}
			start := time.Now()
			s, ok := Score(Points(id, rs))
			for i := range rs {
				for _, m := range Messages(id, i, h) {
					if len(m.Content) > 20000 {
						t.Errorf("%s: reply %d gives a message of %d bytes", id, n, len(m.Content))
					}
				}
			}
			slowest, top = max(slowest, time.Since(start)), max(top, s)
			if !ok {
				t.Errorf("%s: reply %d has no score", id, n)
			}
		}
		t.Logf("%s: slowest %v for all rounds, highest score %.1f", id, slowest, top)
		if slowest > 2*time.Second || top > 5 {
			t.Errorf("%s: %v, %.1f points", id, slowest, top)
		}
	}
}
