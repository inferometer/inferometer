package schema

import (
	"bytes"
	"encoding/json"
	"math"
)

// ValidAccuracyBenches lists the distributable qbench benches (BENCHMARK_SPEC §8.5), in canonical
// order. ARC-Challenge (CC BY-SA 4.0), LLM-judged tasks and the visual aesthetic bench are not
// redistributed and are not accepted here.
var ValidAccuracyBenches = []string{
	"gsm8k", "mmlu_pro", "aime", "humaneval", "cruxeval", "hellaswag", "winogrande", "truthfulqa", "custom",
}

// ValidAccuracyErrorKinds are the recorded harness/grading error classes for AccuracyItem.
var ValidAccuracyErrorKinds = []string{
	AccuracyErrHTTP, AccuracyErrTimeout, AccuracyErrTruncated, AccuracyErrUnsupported, AccuracyErrGrader,
}

// AccuracyItem error kinds (schema ValidAccuracyErrorKinds).
const (
	AccuracyErrHTTP        = "http"
	AccuracyErrTimeout     = "timeout"
	AccuracyErrTruncated   = "truncated"
	AccuracyErrUnsupported = "unsupported"
	AccuracyErrGrader      = "grader"
)

// Accuracy is the P8 distributable accuracy suite (qbench) result (BENCHMARK_SPEC §8.5). Fixed
// public benchmark items are run and graded locally by the client; unlike Tasks (P7), the server
// does not regenerate these external items. Additive and optional under schema v1.
type Accuracy struct {
	Suite   string          `json:"suite"`   // suite id, currently "qbench"
	Version string          `json:"version"` // qbench data/grader version, e.g. "1.0"
	Benches []AccuracyBench `json:"benches"`
}

// AccuracyBench is one bench with its per-item results and summary. Skipped is set when the whole
// bench is skipped (for example HumanEval when no Python interpreter is available).
type AccuracyBench struct {
	ID      string          `json:"id"`
	Items   []AccuracyItem  `json:"items"`
	Summary AccuracySummary `json:"summary"`
	Skipped *string         `json:"skipped,omitempty"`
}

// AccuracyItem is one graded (or errored) benchmark item. Harness errors are excluded from N and
// counted in Errors, never scored as wrong answers.
type AccuracyItem struct {
	Index            int     `json:"index"`
	Name             string  `json:"name,omitempty"` // custom task name or HumanEval task id
	OK               bool    `json:"ok"`
	Errored          bool    `json:"errored,omitempty"`
	ErrorKind        string  `json:"error_kind,omitempty"`
	Error            string  `json:"error,omitempty"`  // grader attempt detail (e.g. test stderr tail)
	Got              string  `json:"got,omitempty"`    // extracted answer where applicable
	Gold             string  `json:"gold,omitempty"`   // reference answer where applicable
	Answer           string  `json:"answer,omitempty"` // capped answer evidence
	DurationS        float64 `json:"duration_s,omitempty"`
	CompletionTokens int     `json:"completion_tokens,omitempty"`
}

// AccuracySummary summarizes one bench: Accuracy is Correct/N, or JSON null ("withheld") when no
// item was scorable (N == 0).
type AccuracySummary struct {
	N        int      `json:"n"`
	Correct  int      `json:"correct"`
	Errors   int      `json:"errors,omitempty"`
	Accuracy *float64 `json:"accuracy" jsonschema:"oneof_type=number;null"`
}

// UnmarshalJSON drops an accuracy that is just Correct/N, so documents round-trip with Accuracy nil.
func (a *AccuracySummary) UnmarshalJSON(b []byte) error {
	var v struct {
		N        int      `json:"n"`
		Correct  int      `json:"correct"`
		Errors   int      `json:"errors"`
		Accuracy *float64 `json:"accuracy"`
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&v); err != nil {
		return err
	}
	*a = AccuracySummary{N: v.N, Correct: v.Correct, Errors: v.Errors, Accuracy: v.Accuracy}
	if v.Accuracy != nil && v.N > 0 && math.Abs(*v.Accuracy-float64(v.Correct)/float64(v.N)) < 1e-9 {
		a.Accuracy = nil
	}
	return nil
}

// MarshalJSON always writes accuracy: Correct/N when N > 0, else null (never 0 for a withheld bench).
func (a AccuracySummary) MarshalJSON() ([]byte, error) {
	acc := a.Accuracy
	if acc == nil && a.N > 0 {
		v := float64(a.Correct) / float64(a.N)
		acc = &v
	}
	if a.N == 0 {
		acc = nil
	}
	return json.Marshal(struct {
		N        int      `json:"n"`
		Correct  int      `json:"correct"`
		Errors   int      `json:"errors,omitempty"`
		Accuracy *float64 `json:"accuracy"`
	}{a.N, a.Correct, a.Errors, acc})
}
