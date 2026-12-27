package tasks

import (
	"strings"
	"unicode/utf8"
)

// Grading of an uploaded major 1 reply. The server calls GradeReply with the uploaded text and the run's forbidden_tokens.
// Major 2: GradeQuick.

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

// GradeReply grades the uploaded text of one major 1 item two-sided under the run's suite version.
func GradeReply(suiteMajor, suiteMinor int, item Item, output string, runTokens []string) (correct bool, hits []string) {
	return GradeTwoSidedAt(suiteMajor, suiteMinor, item, output, ForbiddenFor(item, runTokens))
}
