package tasks

import (
	"strings"
	"unicode/utf8"
)

// Grading of an uploaded reply. Client and server both call GradeReply with the same arguments (the uploaded text
// and the run's forbidden_tokens), so client_correct and the server grade cannot differ in suite 2.

// DefaultControlTokens is the generic list of chat-template control tokens that no reply may contain.
var DefaultControlTokens = []string{
	"<|im_start|>", "<|im_end|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
	"<start_of_turn>", "<end_of_turn>", "[INST]", "[/INST]", "<<SYS>>", "<</SYS>>", "</s>",
	"<|endoftext|>", "<|end|>", "<|assistant|>", "<|user|>", "<|system|>",
}

// Bounds on a run's own forbidden_tokens. The list is untrusted: a client could otherwise "forbid" strings that make
// correct answers fail.
const (
	maxRunForbidden    = 64
	maxForbiddenLength = 128
	minForbiddenLength = 3
)

// ForbiddenFor is the extra forbidden list of one item: DefaultControlTokens plus the run's own tokens, without those
// that are not shaped like a control token (<...> or [...]), have a bad length, are not valid UTF-8 or occur in the
// expected answer.
func ForbiddenFor(item Item, runTokens []string) []string {
	out := append([]string(nil), DefaultControlTokens...)
	if len(runTokens) > maxRunForbidden {
		runTokens = runTokens[:maxRunForbidden]
	}
	answerLine := "Final answer: " + item.Answer
	for _, tok := range runTokens {
		if len(tok) < minForbiddenLength || len(tok) > maxForbiddenLength || !utf8.ValidString(tok) {
			continue
		}
		shaped := (strings.HasPrefix(tok, "<") && strings.HasSuffix(tok, ">")) ||
			(strings.HasPrefix(tok, "[") && strings.HasSuffix(tok, "]"))
		if !shaped || strings.Contains(answerLine, tok) {
			continue
		}
		out = append(out, tok)
	}
	return out
}

// GradeReply grades the uploaded text of one item two-sided under the run's suite version.
func GradeReply(suiteMajor, suiteMinor int, item Item, output string, runTokens []string) (correct bool, hits []string) {
	return GradeTwoSidedAt(suiteMajor, suiteMinor, item, output, ForbiddenFor(item, runTokens))
}

// ClipReply shortens a reply to at most max bytes. It keeps the end, where the final answer is, and starts on a
// rune boundary. clipped reports whether text was dropped.
func ClipReply(s string, max int) (out string, clipped bool) {
	if len(s) <= max {
		return s, false
	}
	s = s[len(s)-max:]
	for len(s) > 0 && !utf8.RuneStart(s[0]) {
		s = s[1:]
	}
	return s, true
}

// AnswerFinished reports whether a reply that stopped on the token limit still holds a finished answer: the final
// answer line is followed by a line break. "Final answer: 12" cut at the limit may be the start of 123. A
// constraints reply has no answer line, so a cut one is never finished.
func AnswerFinished(family, output string) bool {
	if family == "constraints" {
		return false
	}
	i := strings.LastIndex(asciiLower(output), "final answer")
	if i < 0 {
		return false
	}
	ans, ok := ExtractFinal(output[i:])
	if !ok || ans == "" {
		return false
	}
	tail := output[i:]
	j := strings.Index(tail, ans)
	return j >= 0 && strings.Contains(tail[j+len(ans):], "\n")
}
