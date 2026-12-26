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

// AnswerFinished reports whether a suite 2 reply that stopped on the token limit still holds a finished answer: the
// final answer line is followed by a line break. "Final answer: 12" cut at the limit may be the start of 123. The free
// texts of constraints and minutes have no answer line, so a cut one is never finished.
func AnswerFinished(family, output string) bool {
	if family == "constraints" || family == "minutes" {
		return false
	}
	rest, ok := answerAfter(output)
	switch {
	case !ok:
		return false
	case family == "json_fill":
		_, _, _, whole := jsonObject(rest)
		return whole
	case family == "trace": // all printed lines in one line, or one each and then an empty line or the end of the code fence
		rest = strings.TrimLeft(rest, " *_`\t\r\n")
		line, tail, more := strings.Cut(rest, "\n")
		return more && (strings.Contains(line, "|") || strings.Contains(tail, "\n\n") || strings.Contains(tail, "```"))
	}
	for {
		line, tail, more := strings.Cut(rest, "\n")
		if !more {
			return false
		}
		if cleanAnswer(line) != "" && !v2FenceRE.MatchString(line) {
			return true
		}
		rest = tail
	}
}
