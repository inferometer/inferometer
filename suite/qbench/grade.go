package qbench

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// ---------- Generic graders (port of qbench.py) ----------

var (
	numberRE      = regexp.MustCompile(`-?[0-9][0-9,]*(?:\.[0-9]+)?`)
	gsmFinalRE    = regexp.MustCompile(`####\s*\$?\s*(-?[0-9,]+(?:\.[0-9]+)?)`)
	answerLetter  = regexp.MustCompile(`ANSWER\s*(IS|:)?\s*[\(\[]?\s*([A-J])\b`)
	plainLetter   = regexp.MustCompile(`\b([A-J])\b`)
	codeBlockRE   = regexp.MustCompile("(?s)```(python)?\\s*\\n(.*?)```")
	aimeAnswerRE  = regexp.MustCompile(`Answer:\s*\$?([0-9]+)`)
	aimeNumberRE  = regexp.MustCompile(`\b([0-9]{1,3})\b`)
	winograndeRE  = regexp.MustCompile(`\b([12])\b`)
	jsonObjRE     = regexp.MustCompile(`(?s)\{.*\}`)
	jsonArrayRE   = regexp.MustCompile(`(?s)\[.*\]`)
	csvJSONRE     = regexp.MustCompile(`(?s)\[.*\]|\{.*\}`)
	qwordsRE      = regexp.MustCompile(`[A-Za-z]+`)
	raceARE       = regexp.MustCompile(`\bA\b`)
	threeWordList = []litValue{
		{kind: litList, list: []litValue{litInteger(2), litInteger(4), litInteger(6), litInteger(8), litInteger(10)}},
		{kind: litList, list: []litValue{litInteger(0), litInteger(2), litInteger(4), litInteger(6), litInteger(8)}},
	}
)

// lastNumber mirrors qbench's last_number: strip $, take the last -?\d[\d,]*(?:\.\d+)?, parse it.
func lastNumber(s string) (float64, bool) {
	s = strings.ReplaceAll(s, "$", "")
	m := numberRE.FindAllString(s, -1)
	if len(m) == 0 {
		return 0, false
	}
	v, err := strconv.ParseFloat(strings.ReplaceAll(m[len(m)-1], ",", ""), 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

func gsm8kGrade(ans string, gold float64) bool {
	var v float64
	var ok bool
	if m := gsmFinalRE.FindStringSubmatch(ans); m != nil {
		parsed, err := strconv.ParseFloat(strings.ReplaceAll(m[1], ",", ""), 64)
		if err != nil {
			v, ok = lastNumber(ans)
		} else {
			v, ok = parsed, true
		}
	} else {
		v, ok = lastNumber(ans)
	}
	return ok && absFloat(v-gold) < 1e-4
}

func absFloat(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}

// extractLetter mirrors qbench's letter(): first explicit ANSWER [IS|:] token, else the first A-J word.
func extractLetter(ans string) string {
	up := strings.ToUpper(ans)
	if m := answerLetter.FindStringSubmatch(up); m != nil {
		return m[2]
	}
	if m := plainLetter.FindStringSubmatch(up); m != nil {
		return m[1]
	}
	return ""
}

// extractCode mirrors qbench's extract_code(): contents of the first markdown code block, else ans.
func extractCode(ans string) string {
	if m := codeBlockRE.FindStringSubmatch(ans); m != nil {
		return m[2]
	}
	return ans
}

func aimeGrade(ans string) (int, bool) {
	if m := aimeAnswerRE.FindStringSubmatch(ans); m != nil {
		v, err := strconv.Atoi(m[1])
		if err != nil {
			return 0, false
		}
		return v, true
	}
	nums := aimeNumberRE.FindAllStringSubmatch(ans, -1)
	if len(nums) == 0 {
		return 0, false
	}
	v, err := strconv.Atoi(nums[len(nums)-1][1])
	if err != nil {
		return 0, false
	}
	return v, true
}

func cruxExtract(ans string) string {
	a := strings.TrimSpace(ans)
	a = strings.Trim(a, "`")
	a = strings.TrimSpace(a)
	if strings.HasPrefix(a, "```") {
		a = strings.TrimSpace(extractCode(ans))
	}
	return a
}

func cruxevalGrade(a, gold string) (bool, string) {
	if av, okA := ParseLiteral(a); okA {
		if gv, okG := ParseLiteral(gold); okG {
			return LiteralEqual(av, gv), gold
		}
	}
	return strings.ReplaceAll(a, " ", "") == strings.ReplaceAll(gold, " ", ""), gold
}

func headRunes(s string, n int) string {
	if n < 0 {
		return ""
	}
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n])
}

func tailRunes(s string, n int) string {
	if n < 0 {
		return ""
	}
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[len(r)-n:])
}

// ---------- JSON and Python-string helpers ----------

func jsonDecode(s string) (any, bool) {
	dec := json.NewDecoder(strings.NewReader(s))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, false
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return nil, false
	}
	return v, true
}

func mustJSON(s string) any {
	v, ok := jsonDecode(s)
	if !ok {
		panic("qbench: bad constant JSON: " + s)
	}
	return v
}

func numberEqual(a, b json.Number) bool {
	af, aerr := a.Float64()
	bf, berr := b.Float64()
	if aerr == nil && berr == nil {
		return af == bf
	}
	return string(a) == string(b)
}

func jsonEqual(a, b any) bool {
	switch x := a.(type) {
	case nil:
		return b == nil
	case bool:
		y, ok := b.(bool)
		return ok && x == y
	case string:
		y, ok := b.(string)
		return ok && x == y
	case json.Number:
		y, ok := b.(json.Number)
		return ok && numberEqual(x, y)
	case []any:
		y, ok := b.([]any)
		if !ok || len(x) != len(y) {
			return false
		}
		for i := range x {
			if !jsonEqual(x[i], y[i]) {
				return false
			}
		}
		return true
	case map[string]any:
		y, ok := b.(map[string]any)
		if !ok || len(x) != len(y) {
			return false
		}
		for k, xv := range x {
			yv, ok := y[k]
			if !ok || !jsonEqual(xv, yv) {
				return false
			}
		}
		return true
	}
	return false
}

// pyStr approximates Python str() for the JSON-decoded values used by custom checks.
func pyStr(v any) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case string:
		return x
	case bool:
		if x {
			return "True"
		}
		return "False"
	case json.Number:
		return string(x)
	}
	return fmt.Sprint(v)
}

func isPyInt(v any) bool {
	switch x := v.(type) {
	case json.Number:
		return !strings.ContainsAny(string(x), ".eE")
	case bool: // isinstance(True, int) is True in Python
		return true
	}
	return false
}

func jsonField(v any, k string) any {
	if m, ok := v.(map[string]any); ok {
		return m[k]
	}
	return nil
}

func jsonChk(a string, want any) bool {
	code := strings.TrimSpace(extractCode(a))
	if obj, ok := jsonDecode(code); ok {
		return jsonEqual(obj, want)
	}
	m := jsonObjRE.FindString(a)
	if m == "" {
		return false
	}
	obj, ok := jsonDecode(m)
	return ok && jsonEqual(obj, want)
}

// ---------- Custom suite (56 tasks, mirrors qbench.py CUSTOM) ----------

type customCheck func(ctx context.Context, a string, py Python) (bool, error)

func plainCheck(f func(string) bool) customCheck {
	return func(_ context.Context, a string, _ Python) (bool, error) { return f(a), nil }
}

func pythonCheck(prog func(a string) string) customCheck {
	return func(ctx context.Context, a string, py Python) (bool, error) {
		ok, _, err := runPython(ctx, py, prog(a), PythonTimeout)
		if err != nil {
			return false, err
		}
		return ok, nil
	}
}

func numCheck(x float64) customCheck {
	return plainCheck(func(a string) bool {
		v, ok := lastNumber(a)
		return ok && absFloat(v-x) < 1e-6
	})
}

func customItems() []Item {
	items := make([]Item, 0, 56)
	add := func(name, prompt string, maxTokens int, needsPython bool, check customCheck) {
		idx := len(items)
		items = append(items, Item{
			Bench: "custom", Index: idx, Name: name, Prompt: prompt, MaxTokens: maxTokens,
			Timeout: RequestTimeout, NeedsPython: needsPython,
			grade: func(ctx context.Context, ans string, py Python) Graded {
				ok, err := check(ctx, ans, py)
				if err != nil {
					return Graded{GraderErr: err}
				}
				return Graded{OK: ok, Answer: headRunes(ans, 200)}
			},
		})
	}
	text := func(name, prompt string, check func(string) bool) {
		add(name, prompt, 200, false, plainCheck(check))
	}

	// arithmetic
	add("arith/ball", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost, in cents? Reply with only the number.", 200, false, numCheck(5))
	add("arith/snail", "A snail climbs 3 m each day and slips 2 m each night. How many days does it take to reach the top of a 10 m wall? Reply with only the number.", 200, false, numCheck(8))
	add("arith/expr", "Compute (17 * 23) - (19 * 21). Reply with only the number.", 200, false, numCheck(-8))
	add("arith/div", "How many integers from 1 to 100 inclusive are divisible by 3 but not by 5? Reply with only the number.", 200, false, numCheck(27))
	add("arith/cube", "A cube has surface area 150 cm^2. What is its volume in cm^3? Reply with only the number.", 200, false, numCheck(125))
	add("arith/widgets", "If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 machines take to make 100 widgets? Reply with only the number.", 200, false, numCheck(5))
	add("arith/seq", "What is the next number in the sequence 2, 6, 12, 20, 30, ? Reply with only the number.", 200, false, numCheck(42))
	add("arith/train", "A train travels 120 km at 60 km/h and then 120 km at 40 km/h. What is its average speed in km/h? Reply with only the number.", 200, false, numCheck(48))
	add("arith/frac", "What is one third of three quarters of 80? Reply with only the number.", 200, false, numCheck(20))
	add("arith/clock", "What is the angle in degrees between the hour and minute hands of a clock at 3:15? Reply with only the number.", 200, false, numCheck(7.5))

	// text
	text("text/email", "Extract all email addresses from this text and output them one per line, nothing else:\nContact alice@example.com or bob.smith@test.org for details.", func(a string) bool {
		return strings.Contains(a, "alice@example.com") && strings.Contains(a, "bob.smith@test.org")
	})
	wantTextJSON := mustJSON(`{"name":"John Smith","age":34,"roles":["admin","dev"]}`)
	text("text/json", "Convert this to JSON with keys name (string), age (integer), roles (array of strings): name John Smith; age 34; roles admin, dev. Reply with only the JSON object.", func(a string) bool {
		return jsonChk(a, wantTextJSON)
	})
	text("text/qwords", "List three English words that each start with the letter q and contain the letter u. Reply with only the three words separated by spaces.", func(a string) bool {
		w := qwordsRE.FindAllString(a, -1)
		if len(w) > 3 {
			w = w[:3]
		}
		if len(w) != 3 {
			return false
		}
		for _, x := range w {
			l := strings.ToLower(x)
			if !strings.HasPrefix(l, "q") || !strings.Contains(l, "u") {
				return false
			}
		}
		return true
	})
	text("text/reverse", "Reverse the word 'opencode'. Reply with only the reversed word.", func(a string) bool {
		return strings.Contains(strings.ToLower(a), "edocnepo")
	})
	add("text/wordcount", "Count the words in this sentence: 'The quick brown fox jumps over the lazy dog.' Reply with only the number.", 200, false, numCheck(9))
	csvWant1 := mustJSON(`[{"a":"1","b":"2"},{"a":"3","b":"4"}]`)
	csvWant2 := mustJSON(`[["1","2"],["3","4"]]`)
	text("text/csv", "Convert this CSV to a JSON array of objects with keys a and b:\na,b\n1,2\n3,4\nReply with only the JSON.", func(a string) bool {
		m := csvJSONRE.FindString(a)
		if m == "" {
			return false
		}
		o, ok := jsonDecode(m)
		return ok && (jsonEqual(o, csvWant1) || jsonEqual(o, csvWant2))
	})
	text("text/french", "Translate the sentence 'The cat sits on the mat' into French. Reply with only the translation.", func(a string) bool {
		l := strings.ToLower(a)
		return strings.Contains(l, "chat") && (strings.Contains(l, "tapis") || strings.Contains(l, "natte"))
	})
	text("text/sort", "Sort these numbers in ascending order and reply with them comma-separated: 5, -2, 11, 0, 7, -9", func(a string) bool {
		if !strings.Contains(a, "-9") {
			return false
		}
		noWS := strings.Map(func(r rune) rune {
			if unicode.IsSpace(r) {
				return -1
			}
			return r
		}, a)
		return strings.Trim(noWS, ".") == "-9,-2,0,5,7,11"
	})
	text("text/word5", "What is the 5th word in this sequence: alpha beta gamma delta epsilon zeta eta? Reply with only the word.", func(a string) bool {
		return strings.Contains(strings.ToLower(a), "epsilon")
	})
	text("text/dedupe", "Remove duplicates from this list while preserving order, and reply with the result comma-separated: b, a, c, a, b, d", func(a string) bool {
		noWS := strings.Map(func(r rune) rune {
			if unicode.IsSpace(r) {
				return -1
			}
			return r
		}, a)
		return strings.ToLower(strings.Trim(noWS, ".")) == "b,a,c,d"
	})

	// code (executed with Python)
	add("code/isprime", "Write a Python function is_prime(n) that returns True if n is prime and False otherwise. Reply with only the Python code.", 300, true,
		pythonCheck(func(a string) string {
			return extractCode(a) + "\nassert is_prime(2) and is_prime(17) and is_prime(97)\nassert not is_prime(1) and not is_prime(0) and not is_prime(25) and not is_prime(91)\n"
		}))
	add("code/wordfreq", "Write a Python function word_freq(s) that returns a dict mapping each lowercase word in s (split on whitespace) to its count. Reply with only the Python code.", 300, true,
		pythonCheck(func(a string) string {
			return extractCode(a) + "\nassert word_freq('a b A c') == {'a': 2, 'b': 1, 'c': 1}\n"
		}))
	add("code/dedupe", "Write a Python function dedupe(xs) that removes duplicates while preserving order and returns a list. Reply with only the Python code.", 300, true,
		pythonCheck(func(a string) string {
			return extractCode(a) + "\nassert dedupe([3,1,3,2,1]) == [3,1,2]\nassert dedupe([]) == []\n"
		}))
	add("code/luhn", "Write a Python function luhn(s) that returns True if the digit string s passes the Luhn checksum. Reply with only the Python code.", 300, true,
		pythonCheck(func(a string) string {
			return extractCode(a) + "\nassert luhn('79927398713')\nassert not luhn('79927398710')\nassert luhn('0')\n"
		}))
	add("code/fixadd", "Fix this buggy Python function so it returns the sum of a and b:\ndef add(a, b):\n    return a - b\nReply with only the corrected Python code.", 200, true,
		pythonCheck(func(a string) string {
			return extractCode(a) + "\nassert add(2,3) == 5 and add(-1,1) == 0\n"
		}))
	add("code/rle", "Write a Python function rle(s) that run-length encodes a string: 'aaabbc' -> 'a3b2c1', empty string -> ''. Reply with only the Python code.", 300, true,
		pythonCheck(func(a string) string {
			return extractCode(a) + "\nassert rle('aaabbc') == 'a3b2c1'\nassert rle('') == ''\nassert rle('a') == 'a1'\n"
		}))
	add("code/roman", "Write a Python function roman(n) that converts an integer 1..3999 to its Roman numeral string. Reply with only the Python code.", 400, true,
		pythonCheck(func(a string) string {
			return extractCode(a) + "\nassert roman(1) == 'I' and roman(4) == 'IV' and roman(9) == 'IX' and roman(14) == 'XIV' and roman(1994) == 'MCMXCIV' and roman(3999) == 'MMMCMXCIX'\n"
		}))
	add("code/flatten", "Write a Python function flatten(x) that recursively flattens arbitrarily nested lists into a single list. Reply with only the Python code.", 300, true,
		pythonCheck(func(a string) string {
			return extractCode(a) + "\nassert flatten([1,[2,[3,4]],5]) == [1,2,3,4,5]\nassert flatten([]) == []\nassert flatten([[[[7]]]]) == [7]\n"
		}))
	add("code/median", "Write a Python function median(xs) that returns the median of a non-empty list of numbers, for odd and even lengths, without importing the statistics module. Reply with only the Python code.", 300, true,
		pythonCheck(func(a string) string {
			return extractCode(a) + "\nassert median([3,1,2]) == 2\nassert median([4,1,3,2]) == 2.5\nassert median([5]) == 5\n"
		}))
	add("code/balanced", "Write a Python function balanced(s) that returns True if the parentheses '(' and ')' in string s are balanced. Reply with only the Python code.", 300, true,
		pythonCheck(func(a string) string {
			return extractCode(a) + "\nassert balanced('(a(b))')\nassert not balanced('(a(b)')\nassert not balanced(')(')\nassert balanced('')\n"
		}))

	// long context / needle
	needleText := strings.Repeat("The archive contains many records from the old observatory. ", 40) +
		"IMPORTANT: the observatory's access code is 7391-55. " +
		strings.Repeat("The archive contains many records from the old observatory. ", 40)
	add("needle/code", "Read the following text and answer the question.\n\n"+needleText+"\n\nQuestion: What is the observatory's access code? Reply with only the code.", 24, false,
		plainCheck(func(a string) bool { return strings.Contains(a, "7391-55") }))

	longFacts := strings.Repeat("Fact A: The launch window opens on March 14, 2027. ", 10) +
		strings.Repeat("Fact B: The primary payload weighs 420 kg. ", 40) +
		strings.Repeat("Fact C: The launch site is in Kourou. ", 10)
	add("needle/date", "Read the following text and answer the question.\n\n"+longFacts+"\n\nQuestion: When does the launch window open? Reply with only the date.", 24, false,
		plainCheck(func(a string) bool {
			l := strings.ToLower(a)
			return strings.Contains(l, "march 14") && strings.Contains(l, "2027")
		}))
	add("needle/weight", "Read the following text and answer the question.\n\n"+longFacts+"\n\nQuestion: How much does the primary payload weigh? Reply with only the weight.", 24, false,
		plainCheck(func(a string) bool { return strings.Contains(a, "420") }))
	add("needle/site", "Read the following text and answer the question.\n\n"+longFacts+"\n\nQuestion: Where is the launch site? Reply with only the place.", 24, false,
		plainCheck(func(a string) bool { return strings.Contains(strings.ToLower(a), "kourou") }))
	countText := strings.Repeat("alpha beta gamma delta alpha epsilon alpha zeta alpha eta theta alpha ", 12) + "alpha omega"
	add("needle/count", "Read the following text and answer the question.\n\n"+countText+"\n\nQuestion: How many times does the word 'alpha' appear in the text above? Reply with only the number.", 24, false, numCheck(61))
	add("needle/summary", "Read the following text.\n\n"+strings.Repeat("The committee met on Tuesday. ", 30)+
		"The budget was approved unanimously. "+strings.Repeat("The committee met on Tuesday. ", 30)+
		"\n\nQuestion: What happened on Tuesday? Reply in one short sentence.", 40, false,
		plainCheck(func(a string) bool { return strings.Contains(strings.ToLower(a), "committee") }))

	// instruction following
	add("if/exact5", "Reply with exactly five words, nothing else.", 30, false,
		plainCheck(func(a string) bool { return len(strings.Fields(a)) == 5 }))
	add("if/yesno", "Is 17 a prime number? Reply with only YES or NO in uppercase.", 8, false,
		plainCheck(func(a string) bool {
			return strings.Trim(strings.ToUpper(strings.TrimSpace(a)), ".") == "YES"
		}))
	add("if/noe", "Write one short sentence about the ocean that does not contain the letter 'e' (neither lowercase nor uppercase).", 60, false,
		plainCheck(func(a string) bool {
			return utf8.RuneCountInString(a) > 10 && !strings.Contains(strings.ToLower(a), "e")
		}))
	add("if/json", "Output a JSON object with keys name (string) and year (integer) for the movie Inception. Reply with only the JSON.", 60, false,
		plainCheck(func(a string) bool {
			m := jsonObjRE.FindString(a)
			if m == "" {
				return false
			}
			o, ok := jsonDecode(m)
			if !ok {
				return false
			}
			if _, ok := o.(map[string]any); !ok {
				return false
			}
			name := strings.ToLower(pyStr(jsonField(o, "name")))
			return strings.Contains(name, "inception") && pyStr(jsonField(o, "year")) == "2010"
		}))
	add("if/list", "Reply with a valid Python list literal of the first five positive even numbers, nothing else.", 30, false,
		plainCheck(func(a string) bool {
			m := jsonArrayRE.FindString(a)
			if m == "" {
				return false
			}
			v, ok := ParseLiteral(m)
			if !ok {
				return false
			}
			return LiteralEqual(v, threeWordList[0]) || LiteralEqual(v, threeWordList[1])
		}))
	add("if/bullets", "Give three bullet points about animals. Each bullet must start with a hyphen followed by a space. Nothing else.", 120, false,
		plainCheck(func(a string) bool {
			n := 0
			norm := strings.ReplaceAll(strings.ReplaceAll(a, "\r\n", "\n"), "\r", "\n")
			for _, l := range strings.Split(norm, "\n") {
				if strings.HasPrefix(strings.TrimSpace(l), "- ") {
					n++
				}
			}
			return n >= 3
		}))
	add("if/onesentence", "Explain what an API is in exactly one sentence. No newlines.", 80, false,
		plainCheck(func(a string) bool {
			t := strings.TrimSpace(a)
			return !strings.Contains(t, "\n") && strings.Count(t, ".") == 1
		}))
	add("if/yesno2", "Is 0 a positive number? Reply with only 'yes' or 'no' in lowercase.", 8, false,
		plainCheck(func(a string) bool {
			return strings.Trim(strings.ToLower(strings.TrimSpace(a)), ".") == "no"
		}))

	// logic / knowledge
	add("logic/syllogism", "All bloops are razzies. Some razzies are green. Does it logically follow that some bloops are green? Reply with only Yes or No.", 8, false,
		plainCheck(func(a string) bool {
			return strings.Trim(strings.ToLower(strings.TrimSpace(a)), ".") == "no"
		}))
	add("logic/days", "If yesterday was Thursday, what day of the week is tomorrow? Reply with only the day.", 8, false,
		plainCheck(func(a string) bool { return strings.Contains(strings.ToLower(a), "saturday") }))
	add("logic/race", "In a race, A finished before B. C finished after B. D finished between A and B. Who finished first? Reply with only the letter.", 8, false,
		plainCheck(func(a string) bool { return raceARE.FindStringIndex(a) != nil }))
	add("logic/fraction", "Which is larger: 7/8 or 0.875? Reply with 'first', 'second' or 'equal'.", 8, false,
		plainCheck(func(a string) bool { return strings.Contains(strings.ToLower(a), "equal") }))
	add("logic/months", "How many months of the year have 28 days? Reply with only the number.", 200, false, numCheck(12))
	add("logic/capital", "What is the capital city of Australia? Reply with only the city name.", 8, false,
		plainCheck(func(a string) bool { return strings.Contains(strings.ToLower(a), "canberra") }))
	add("logic/prime", "What is the smallest prime number greater than 97? Reply with only the number.", 200, false, numCheck(101))
	add("logic/paint", "If 3 people take 3 hours to paint a wall, how many hours would 6 people take to paint the same wall, working at the same rate? Reply with only the number.", 16, false,
		plainCheck(func(a string) bool {
			v, ok := lastNumber(a)
			return (ok && (v == 1.5 || v == 90)) || strings.Contains(strings.ToLower(a), "one and a half")
		}))

	// tool call / schema
	add("tool/weather", "You have a function get_weather(city: str, unit: str). Call it for Paris in celsius. Output only the JSON object of arguments.", 40, false,
		plainCheck(func(a string) bool {
			return jsonChk(a, mustJSON(`{"city":"Paris","unit":"celsius"}`))
		}))
	add("tool/schema", "Output a JSON object matching this schema for a pancake recipe: {\"recipe\": string, \"servings\": integer, \"ingredients\": array of strings}. Reply with only the JSON.", 120, false,
		plainCheck(func(a string) bool {
			m := jsonObjRE.FindString(a)
			if m == "" {
				return false
			}
			o, ok := jsonDecode(m)
			if !ok {
				return false
			}
			mp, ok := o.(map[string]any)
			if !ok {
				return false
			}
			if _, ok := mp["recipe"].(string); !ok {
				return false
			}
			if !isPyInt(mp["servings"]) {
				return false
			}
			ing, ok := mp["ingredients"].([]any)
			if !ok || len(ing) < 2 {
				return false
			}
			for _, x := range ing {
				if _, ok := x.(string); !ok {
					return false
				}
			}
			return true
		}))
	datesWant := mustJSON(`["2026-12-15","2027-01-03"]`)
	datesRevWant := mustJSON(`["2027-01-03","2026-12-15"]`)
	add("tool/dates", "Extract all dates from this text as a JSON array of strings in the same format: 'The meeting is on 2026-12-15 and the deadline is 2027-01-03.' Reply with only the JSON array.", 40, false,
		plainCheck(func(a string) bool {
			return jsonChk(a, datesWant) || jsonChk(a, datesRevWant)
		}))
	add("tool/call", "Given the function search(query: str, limit: int), output a tool call as a JSON object {\"name\": \"search\", \"arguments\": {...}} for the query 'quantization' with limit 5. Reply with only the JSON.", 60, false,
		plainCheck(func(a string) bool {
			m := jsonObjRE.FindString(a)
			if m == "" {
				return false
			}
			o, ok := jsonDecode(m)
			if !ok {
				return false
			}
			mp, ok := o.(map[string]any)
			if !ok || mp["name"] != "search" {
				return false
			}
			args, ok := mp["arguments"].(map[string]any)
			if !ok || args["query"] != "quantization" {
				return false
			}
			num, ok := args["limit"].(json.Number)
			if !ok {
				return false
			}
			f, err := num.Float64()
			return err == nil && f == 5
		}))

	return items
}
