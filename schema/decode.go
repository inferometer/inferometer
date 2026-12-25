package schema

import (
	"strconv"
	"strings"
)

// MinDecodeTokens is the shortest reply that counts as a decode measurement: a quarter of the tokens asked for (32 of
// 128). A model may end its reply early where the engine cannot be told to go on; a handful of tokens says nothing
// about the speed of 128 (BENCHMARK_SPEC §6.1). The client, the server and the site all use this limit.
func MinDecodeTokens(requested int) int { return (requested + 3) / 4 }

// decodeTokens returns the number of tokens that a decode test asks for ("tg128", "tg128@d4096"); 0 for other tests.
func decodeTokens(test string) int {
	name, _, _ := strings.Cut(test, "@")
	digits, ok := strings.CutPrefix(name, "tg")
	n, err := strconv.Atoi(digits)
	if !ok || err != nil || n < 0 {
		return 0
	}
	return n
}

// TooShortForDecode reports whether r, a reply in the decode test called test, is too short to give a decode speed.
func (r Rep) TooShortForDecode(test string) bool {
	return r.GenTokens < MinDecodeTokens(decodeTokens(test))
}

// DecodeTooShort reports whether the replies of a decode test were too short to measure. When some of them have a speed,
// only those count, because the result rests on them. It reads the token count of each reply: PerfResult.GenTokens is the
// count of the last reply only, and that one may have failed. A result without any reply list cannot be judged (false).
func (p PerfResult) DecodeTooShort() bool {
	if decodeTokens(p.Test) == 0 || len(p.Reps) == 0 {
		return false
	}
	rated := func(r Rep) bool { return r.TGClient > 0 || r.TGNative != nil && *r.TGNative > 0 }
	arrived := func(r Rep) bool { return r.GenTokens > 0 }
	for _, counts := range []func(Rep) bool{rated, arrived} {
		n, short := 0, 0
		for _, r := range p.Reps {
			if counts(r) {
				n++
				if r.TooShortForDecode(p.Test) {
					short++
				}
			}
		}
		if n > 0 {
			return short == n
		}
	}
	return p.TG != nil // a speed although nothing arrived; without a speed, the requests failed
}
