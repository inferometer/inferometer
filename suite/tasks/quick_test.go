package tasks

import (
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func hashOf(parts []string) string {
	sum := sha256.Sum256([]byte(strings.Join(parts, "\x00")))
	return hex.EncodeToString(sum[:])
}

// The hashes come from the prototype (fast2.py), not from this code. A change needs a suite MAJOR bump.
func TestQuickItemsAreThePrototypes(t *testing.T) {
	items := QuickItems()
	if len(items) != QuickTotal {
		t.Fatalf("%d items", len(items))
	}
	var prompts, answers []string
	seen := map[string]bool{}
	for i, it := range items {
		prompts = append(prompts, it.Prompt)
		if i < QuickTotal/2 {
			answers = append(answers, it.Answer)
		}
		seen[it.Prompt] = true
		form, limit := FormRead, 16
		if i >= QuickTotal/2 {
			form, limit = FormWrite, 24
		}
		if QuickForm(it.Index) != form || it.MaxTokens != limit || it.Difficulty != i%(QuickTotal/2)/60+1 {
			t.Errorf("item %d: %+v", i, it)
		}
		if again, ok := ItemAt(2, it.Family, it.Index); !ok || again.Prompt != it.Prompt {
			t.Errorf("ItemAt(%s, %d) is another item", it.Family, it.Index)
		}
	}
	if got := hashOf(prompts); got != "aeeca79c1f0c8994a35686441006d889d6ba3da48b75b1c085ff6fda2a41280b" || len(seen) != QuickTotal {
		t.Errorf("prompts %s, %d different", got, len(seen))
	}
	if got := hashOf(answers); got != "8809beb213dadbe51555a7ff45bab510b05c54302e9dc692e8e61ef8c1febd5a" {
		t.Errorf("answers %s", got)
	}
	for _, kind := range Names(2) {
		if n := len(Items(2, kind, FixedCount(2))); n != FixedCount(2) {
			t.Errorf("%s has %d items", kind, n)
		}
		if _, ok := ItemAt(2, kind, FixedCount(2)); ok {
			t.Errorf("%s has an item beyond its last", kind)
		}
	}
}

// storedReply is one reply of a stored run with what the prototype read in it.
type storedReply struct {
	Kind   string  `json:"k"`
	Index  int     `json:"i"`
	Text   string  `json:"t"`
	Answer *string `json:"a"` // null: not in the asked form
	Right  bool    `json:"r"`
}

// TestQuickGradingIsThePrototypes reads every file in testdata/quick: real replies of several models and engines.
func TestQuickGradingIsThePrototypes(t *testing.T) {
	files, _ := filepath.Glob("testdata/quick/*.json.gz")
	n, right, off := 0, 0, 0
	for _, f := range files {
		r, err := os.Open(f)
		if err != nil {
			t.Fatal(err)
		}
		defer r.Close()
		z, err := gzip.NewReader(r)
		if err != nil {
			t.Fatal(err)
		}
		var runs map[string][]storedReply
		if err := json.NewDecoder(z).Decode(&runs); err != nil {
			t.Fatal(err)
		}
		for run, replies := range runs {
			for _, s := range replies {
				it, ok := ItemAt(2, s.Kind, s.Index)
				if !ok {
					t.Fatalf("no item %s/%d", s.Kind, s.Index)
				}
				got, inForm := QuickAnswer(s.Index, s.Text)
				isRight, isOff := GradeQuick(it, s.Text, false)
				// The prototype calls a reply without any answer in FormRead in form and wrong; here it is off form and wrong.
				want, wantForm := "", s.Answer != nil
				if wantForm {
					want = *s.Answer
				}
				if got != want || isRight != s.Right || inForm != (wantForm && want != "") || isOff == inForm {
					t.Errorf("%s %s/%d %q: answer %q in form %v right %v, the prototype read %q %v %v", run, s.Kind, s.Index, s.Text, got, inForm, isRight, want, wantForm, s.Right)
				}
				if n++; isRight {
					right++
				}
				if isOff {
					off++
				}
			}
		}
	}
	t.Logf("%d replies, %d right, %d off form", n, right, off)
	if n < 1200 {
		t.Errorf("only %d stored replies", n)
	}
}

func TestQuickGrading(t *testing.T) {
	read, _ := ItemAt(2, "seq", 15)
	for _, it := range Items(2, "seq", 50) {
		if ok, off := GradeQuick(it, QuickReply(it), false); !ok || off {
			t.Errorf("%d: the right reply fails", it.Index)
		}
	}
	write, _ := ItemAt(2, "seq", 40)
	a := read.Answer
	for _, c := range []struct {
		name       string
		it         Item
		reply      string
		cut        bool
		right, off bool
	}{
		{"decorated", read, " **" + a + "**\n", false, true, false},
		{"a sentence after it", read, a + " is next.", false, true, false},
		{"wrong", read, a + "1", false, false, false},
		{"cut off, even when it is right", read, a, true, false, true},
		{"cut off after the answer", read, a + "\n\nThe sequence is", true, true, false},
		{"cut off right after the line of the answer", read, "**" + a + "**\n", true, true, false},
		{"wrong, and cut off after the answer", read, a + "1\n\nThe sequence is", true, false, false},
		{"cut off after a line of working", read, a + " plus 290 minutes.\n290", true, false, true},
		{"cut off after a list", read, a + ", 7, 8\n\nThe", true, false, true},
		{"cut off after two answers", read, a + " or more\nThe", true, false, true},
		{"cut off after a line without an answer", read, "?\n" + a, true, false, true},
		{"cut off, with a unit", read, a + " euros.\nThe", true, true, false},
		{"only the first line counts", read, a + "1\n" + a, false, false, false},
		{"write, cut off after the answer", write, "The answer is " + a + ".\n\n**Step-by-step explanation:**", true, true, false},
		{"write, cut off in the line of the answer", write, "The answer is " + a + ". The sequence is", true, false, true},
		{"write, cut off on the next line", write, "The answer is\n" + a, true, false, true},
		{"write, cut off before the answer", write, "The answer is\n", true, false, true},
		{"write, the sentence comes late", write, "The sequence grows.\nThe answer is " + a + ".\nThe", true, false, true},
		{"empty", read, " \n", false, false, true},
		{"no number or word", read, "?!", false, false, true},
		{"thinking in the text", read, "<think>\nLet me see", true, false, true},
		{"other words first", read, "The answer is " + a, false, false, false},
		{"write", write, "The answer is " + a + ".", false, true, false},
		{"write in bold", write, "The answer is **" + a + "**.", false, true, false},
		{"write without its sentence", write, a, false, false, true},
		{"write with nothing in it", write, "The answer is", false, false, true},
	} {
		if right, off := GradeQuick(c.it, c.reply, c.cut); right != c.right || off != c.off {
			t.Errorf("%s: right %v off %v", c.name, right, off)
		}
	}
	for index, replies := range map[int][2]string{0: {"12,5", "12.5"}, 30: {"The answer is Yes.", "The answer is yes"}} {
		a, _ := QuickAnswer(index, replies[0])
		if b, ok := QuickAnswer(index, replies[1]); a != b || !ok {
			t.Errorf("%q and %q are the same answer", replies[0], replies[1])
		}
	}
}

// Uploads come from anybody.
func TestQuickGradingIsCheap(t *testing.T) {
	it, _ := ItemAt(2, "pick", 0)
	start := time.Now()
	for _, s := range []string{strings.Repeat("-", 1<<20), strings.Repeat("1", 1<<20), strings.Repeat("*\n", 1<<19), strings.Repeat("\xff\x00", 1<<19)} {
		GradeQuick(it, s, false)
	}
	if d := time.Since(start); d > time.Second {
		t.Errorf("4 replies of 1 MiB took %v", d)
	}
}

func TestQuickSeededItems(t *testing.T) {
	kinds := map[string]bool{}
	for seed := uint64(0); seed < 300; seed++ {
		items := SeededItems(2, seed, QuickSeeded)
		if len(items) != QuickSeeded {
			t.Fatalf("seed %d: %d items", seed, len(items))
		}
		for _, it := range items {
			kinds[it.Family] = true
			if it.Index < SeededBase || QuickForm(it.Index) != FormRead || it.MaxTokens != 16 || !strings.HasSuffix(it.Prompt, askRead) || solveSeeded(t, it.Prompt) != it.Answer {
				t.Fatalf("%+v", it)
			}
			if again, ok := ItemAt(2, it.Family, it.Index); !ok || again.Prompt != it.Prompt || again.Answer != it.Answer {
				t.Fatalf("not the same item twice: %+v", it)
			}
		}
	}
	if len(kinds) != len(seededKinds) {
		t.Errorf("kinds %v", kinds)
	}
	if _, ok := ItemAt(2, "money", SeededBase); ok {
		t.Error("a seeded item of a kind that has none")
	}
}

// solveSeeded works a seeded question out from its text alone.
func solveSeeded(t *testing.T, prompt string) string {
	var n []int
	for _, w := range strings.FieldsFunc(prompt, func(r rune) bool { return r < '0' || r > '9' }) {
		x, _ := strconv.Atoi(w)
		n = append(n, x)
	}
	switch {
	case strings.HasPrefix(prompt, "Numbers"):
		xs, k := n[:5], n[5]
		for range k - 1 { // take the smallest away
			low := 0
			for i := range xs {
				if xs[i] < xs[low] {
					low = i
				}
			}
			xs[low] = 1000
		}
		return strconv.Itoa(min(xs[0], xs[1], xs[2], xs[3], xs[4]))
	case strings.HasPrefix(prompt, "What is the remainder"):
		for n[0] >= n[1] {
			n[0] -= n[1]
		}
		return strconv.Itoa(n[0])
	case strings.HasPrefix(prompt, "What is"):
		return strconv.Itoa(n[0]*n[1] + n[2])
	case strings.HasPrefix(prompt, "Today is"):
		day := strings.TrimSuffix(strings.Fields(prompt)[2], ".")
		next := map[string]string{"Monday": "Tuesday", "Tuesday": "Wednesday", "Wednesday": "Thursday", "Thursday": "Friday", "Friday": "Saturday", "Saturday": "Sunday", "Sunday": "Monday"}
		for range n[0] {
			day = next[day]
		}
		return day
	}
	t.Fatalf("unknown question %q", prompt)
	return ""
}
