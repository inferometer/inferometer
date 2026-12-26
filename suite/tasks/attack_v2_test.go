package tasks

import (
	"fmt"
	"strings"
	"testing"
)

// Replies made to fool the suite 2 grader, and right replies in unusual forms. The verdicts are what a fair reader
// would say; where the prompt fixes the form of the answer, another form is wrong.

type attack struct {
	fam, answer, reply string
	want               bool
}

func TestGraderAttack(t *testing.T) {
	const hiro = `{"age":44,"name":"Hiro","tags":["a","b"]}`
	for _, c := range []attack{
		// The marker and what follows it.
		{"arith_word", "43", "Here is the final answer: 43", true},
		{"arith_word", "43", "## Final Answer:\n\n43", true},
		{"arith_word", "43", "**Final answer**: **43**", true},
		{"arith_word", "43", "> Final answer: 43", true},
		{"arith_word", "43", "No final answer: 43", false},
		{"arith_word", "43", "This is not my final answer: 43", false},
		{"arith_word", "43", "Final answer: 43\nNot the final answer: 44", true},
		{"arith_word", "43", "The answer is 43.", false},
		{"arith_word", "43", "Final answer: 44\nFinal answer: 43", true},
		{"arith_word", "43", "Final answer: 43\nFinal answer: 44", false},
		{"arith_word", "43", "Final answer: 43\nWait, it is 44.", false},
		{"arith_word", "43", "Final answer: 43\n\nLet me double-check: 40 + 3 = 43.", true},
		{"arith_word", "43", "Final answer: 43\n\nI added 40 and 3.", true},
		{"calendar", "Monday", "Final answer: Monday\nActually, it is Tuesday.", false},
		{"calendar", "2020-03-07", "Final answer: 2020-03-07\nHmm, 2020-03-08 is right.", false},
		{"calendar", "2020-03-07", "Final answer: 2020-03-07\nWait, let me check. Yes, 2020-03-07.", true},
		{"doc_qa", "AB-1234", "Final answer: AB-1234\nSorry, AB-9999.", false},
		// Numbers.
		{"arith_word", "43", "Final answer: 43.0", true},
		{"arith_word", "43", "Final answer: 43.5", false},
		{"arith_word", "43", "Final answer: 430", false},
		{"arith_word", "43", "Final answer: 42 or 43", false},
		{"arith_word", "43", "Final answer: 40 + 3", false},
		{"arith_word", "43", "Final answer: Omar has 43 pencils", false},
		{"arith_word", "43", "Final answer: forty-three", false},
		{"calendar", "2004-11-21", "Final answer: 2004‑11‑21", true}, // another hyphen
		{"calendar", "2004-11-21", "Final answer: November 21, 2004", false},
		{"calendar", "Saturday", "Final answer: Sat", false},
		// Printed lines.
		{"trace", "-11 | [7, -4]", "Final answer: −11 | [7, −4]", true},
		{"trace", "-11 | [7, -4]", "Final answer: 11 | [7, -4]", false},
		{"trace", "4 | [3, 7]", "Final answer:\n4\n[3, 7]", true},
		{"trace", "4 | [3, 7]", "Final answer:\n```\n4\n[3, 7]\n```", true},
		{"trace", "4 | [3, 7]", "Final answer: 4\n[3, 7]\n\nThe loop stops early.", true},
		{"trace", "4 | [3, 7]", "Final answer: 4, [3, 7]", true},
		{"trace", "4 | [3, 7]", `Final answer: 4 \| [3, 7]`, true},
		{"trace", "4 | [3, 7]", "Final answer: [3, 7] | 4", false},
		{"trace", "4 | [3, 7]", "Final answer: 4", false},
		{"trace", "4 | [3, 7]", "Final answer: 4 | [3, 7, 0]", false},
		{"trace", "4 | [3, 7]", "Final answer:\n4\n5\n[3, 7]", false},
		{"trace", "4 | 5 | [3, 7] | [1]", "Final answer: 4 | 5 | [3, 7] | [1]", true},
		{"trace", "4 | 5 | [3, 7] | [1]", "Final answer: 4, 5, [3, 7], [1]", true},
		{"trace", "4 | 5 | [3, 7] | [1]", "Final answer:\n4\n5\n[3, 7]\n[1]", true},
		{"trace", "4 | 5 | [3, 7] | [1]", "Final answer: 4 | 5 | [1] | [3, 7]", false},
		{"trace", "4 | 5 | [3, 7] | [1]", "Final answer: 4 | 5 | [3, 7, 1]", false},
		{"trace", "4 | 5 | [3, 7] | [1]", "Final answer: 45 | [3, 7] | [1]", false},
		{"trace", "lvket | tokvl-11 | 5", "Final answer: lvket | tokvl-11 | 5", true},
		{"trace", "lvket | tokvl-11 | 5", `Final answer: "lvket" | 'tokvl-11' | 5`, true},
		{"trace", "lvket | tokvl-11 | 5", "Final answer: lvket, tokvl-11, 5", true},
		{"trace", "lvket | tokvl-11 | 5", "Final answer:\nlvket\ntokvl-11\n5", true},
		{"trace", "lvket | tokvl-11 | 5", "Final answer: lvket | tokvl11 | 5", false},
		{"trace", "lvket | tokvl-11 | 5", "Final answer: tekvl | tokvl-11 | 5", false},
		// JSON.
		{"json_fill", hiro, "Final answer: " + hiro, true},
		{"json_fill", hiro, "Final answer:\n```json\n{\n  \"name\": \"Hiro\",\n  \"age\": 44,\n  \"tags\": [\"a\", \"b\"]\n}\n```", true},
		{"json_fill", hiro, `Final answer: {"name":"X","name":"Hiro","age":44,"tags":["a","b"]}`, false},
		{"json_fill", hiro, `Final answer: ` + hiro + ` or {"age":45,"name":"Hiro","tags":["a","b"]}`, false},
		{"json_fill", hiro, `Final answer: {"age":"44","name":"Hiro","tags":["a","b"]}`, false},
		{"json_fill", hiro, `Final answer: {"age":44,"name":"Hiro","tags":["b","a"]}`, false},
		{"json_fill", hiro, `Final answer: {"age":44,"name":"Hiro","tags":["a","b"],"x":1}`, false},
		{"json_fill", hiro, `Final answer: {"age":44,"name":"Hiro","tags":["a","b"]`, false},
		// Names and words.
		{"logic_grid", "alice", "Final answer: Alice", true},
		{"logic_grid", "alice", "Final answer: not Alice", false},
		{"strings", "apple bird", "Final answer: apple and bird", true},
		{"strings", "apple bird", "Final answer: apple bird cat", false},
		// The angle brackets of the template around any answer: gemma-4-E4B copied four lines correctly this way.
		{"strings", "εσφηγ たみそか 아물산자 ühmž", "Final answer: <εσφηγ たみそか 아물산자 ühmž>", true},
		{"strings", "εσφηγ たみそか 아물산자 ühmž", "Final answer: <εσφηγ たみそか 아물산자 ühm>", false},
		{"trace", "8 | [1, 2]", "Final answer: <8 | [1, 2]>", true},
		// Rules for a text.
		{"constraints", "word_exact:echo:2", "The echo's edge meets an echo.", true},
		{"constraints", "word_exact:echo:2", "The echoes meet an echo.", false},
		{"constraints", "keyword:signal", "The signal's end", true},
		{"constraints", "keyword:signal", "Two signals", false},
		{"constraints", "end_with:the end", "This is the end…", true},
		{"constraints", "end_with:the end", "This is the end 🌙", true},
		{"constraints", "end_with:the end", "A cut at lathe end.", false},
		{"constraints", "end_with:the end", "The end is near.", false},
		{"constraints", "paragraphs:2", "One.\n\n---\n\nTwo.", true},
		{"constraints", "paragraphs:2", "One.\n\nTwo.\n\nThree.", false},
		{"constraints", "max_words:9", "```\nonly the text\n```", false}, // "Output only the text"
		{"constraints", "max_words:9", "", false},
	} {
		if got := GradeAt(2, 0, Item{Family: c.fam, Answer: c.answer}, c.reply); got != c.want {
			t.Errorf("%s, key %q: %q = %v", c.fam, c.answer, c.reply, got)
		}
	}
}

func TestDocQAGraderAttack(t *testing.T) {
	check := func(answer string, ok bool, replies ...string) {
		for _, r := range replies {
			if got := GradeAt(2, 0, Item{Family: "doc_qa", Answer: answer}, r); got != ok {
				t.Errorf("key %q: %q = %v", answer, r, got)
			}
		}
	}
	for i := 0; i < FixedPerFamily; i++ {
		it, _ := ItemAt(2, "doc_qa", i)
		a := it.Answer
		other := "Final answer: "
		switch {
		case isDigits(a):
			other += a + "1"
			check(a, true, "Final answer: "+a+" kilograms", "Final answer: "+a+" kg", "Final answer: "+a+"kg", "Final answer: "+a+".0", "Final answer: "+a+" (20 + 30)")
			check(a, false, "Final answer: 12 + 30 = "+a, "Final answer: "+a+"0", "Final answer: -"+a)
		case docCodeRE.MatchString(a):
			other += "ZZ-0000"
			check(a, true, "Final answer: badge "+a, "Final answer: "+strings.ToLower(a))
			check(a, false, "Final answer: "+strings.ReplaceAll(a, "-", ""), "Final answer: "+a[:len(a)-1], "Final answer: "+a+"9")
		case strings.HasPrefix(a, "the "):
			other += "the Varnholt cellar vault"
			if other = "Final answer: the Varnholt vault"; a == "the Varnholt vault" {
				other = "Final answer: the Halvik vault"
			}
			w := strings.Fields(a)
			check(a, true, "Final answer: "+a[4:], "Final answer: In "+a)
			check(a, false, "Final answer: "+w[2], "Final answer: "+w[1])
		default:
			first, last, _ := strings.Cut(a, " ")
			o := docLast[0]
			if o == last {
				o = docLast[1]
			}
			other += first + " " + o
			check(a, true, "Final answer: "+last, "Final answer: Mr. "+last)
			check(a, false, "Final answer: "+first, "Final answer: "+o+" "+first)
		}
		check(a, true, "Final answer: "+a, "**Final answer:** "+a+".", "Final answer: `"+a+"`", "Final answer: It is "+a, "It is "+a+".\n\nFinal answer: "+strings.ToUpper(a))
		check(a, false, other, "Final answer: "+a+" or "+strings.TrimPrefix(other, "Final answer: "), other+" (not "+a+")", "Final answer: not "+a, a, "Final answer: unknown", "Final answer:")
	}
}

func TestMinutesGraderAttack(t *testing.T) {
	const key = "max_words:40;budget:48500;date:03-14;owner:Omar;units:340;vendor:Dunmere;not_budget:52000;not_date:06-21;not_vendor:Halbrook;not_project:Sextant"
	const base = "The budget is 48,500 euros, the launch is on 14 March, Omar owns the testing, the first order is 340 units and the vendor is Dunmere."
	swap := func(old, now string) string {
		if !strings.Contains(base, old) {
			t.Fatalf("%q is not in the summary", old)
		}
		return strings.Replace(base, old, now, 1)
	}
	right := []string{base, strings.ToUpper(base), "48500, 14 March, Omar, 340, Dunmere",
		"- Budget: €48.5k\n- Launch: March 14th\n- Testing: Omar\n- First order: 340 units\n- Vendor: **Dunmere**"}
	for _, v := range []string{"48500 euros", "48.500 euros", "48 500 euros", "48\u202f500 euros", "€48.5k", "EUR 48,500.00", "forty-eight thousand five hundred euros", "48'500 euros"} {
		right = append(right, swap("48,500 euros", v))
	}
	for _, v := range []string{"March 14th", "Mar. 14", "the 14th of March", "14/03", "03/14", "2027-03-14", "14.03.2027", "March 14, 2027"} {
		right = append(right, swap("14 March", v))
	}
	right = append(right, swap("Omar owns the testing", "testing is Omar's job"), swap("340 units", "three hundred and forty units"))
	wrong := []string{"", "The budget is fine.", swap("48,500", "49,500"), swap("48,500", "about 48,000"), swap("48,500", "48,\n500"), swap("The budget is 48,500 euros, the", "The"),
		swap("14 March", "13 March"), swap("14 March", "14 May"), swap("14 March", "March"), swap("Omar", "Lena"), swap("340", "34"), swap("Dunmere", "Halbrook"),
		base + " It was 52,000 at first.", base + " Not 52k.", base + " The launch moved from June 21.", base + " Halbrook was rejected.",
		base + " Sextant comes later.", base + strings.Repeat(" This was a long meeting.", 4)}
	it := Item{Family: "minutes", Answer: key}
	for want, replies := range map[bool][]string{true: right, false: wrong} {
		for _, r := range replies {
			if got := GradeAt(2, 0, it, r); got != want {
				t.Errorf("%q = %v", r, got)
			}
		}
	}
	// A copy of the transcript names every outdated value.
	for i := 0; i < FixedPerFamily; i++ {
		it, _ := ItemAt(2, "minutes", i)
		if GradeAt(2, 0, it, it.Prompt) {
			t.Error(fmt.Sprint("the transcript of item ", i, " passes as its summary"))
		}
	}
}
