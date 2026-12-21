package schema

import (
	"bytes"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"
)

func sampleAccuracy() *Accuracy {
	return &Accuracy{
		Suite: "qbench", Version: "1.0",
		Benches: []AccuracyBench{
			{
				ID: "gsm8k",
				Items: []AccuracyItem{
					{Index: 0, OK: true, Got: "18", Gold: "18", Answer: "#### 18", DurationS: 2.5, CompletionTokens: 40},
					{Index: 1, OK: false, Got: "4", Gold: "3", Answer: "#### 4"},
					{Index: 2, Errored: true, ErrorKind: AccuracyErrTimeout, Error: "request timed out"},
				},
				Summary: AccuracySummary{N: 2, Correct: 1, Errors: 1},
			},
			{
				ID: "humaneval", Items: []AccuracyItem{},
				Summary: AccuracySummary{},
				Skipped: func() *string { s := SkipUnsupported; return &s }(),
			},
		},
	}
}

func accuracyRun(t *testing.T) *Run {
	t.Helper()
	r := loadGolden(t)
	r.SuiteVersion = SuiteVersion
	r.Accuracy = sampleAccuracy()
	return r
}

func TestAccuracyValidRoundTrip(t *testing.T) {
	r := accuracyRun(t)
	if err := r.Validate(); err != nil {
		t.Fatalf("valid accuracy document rejected: %v", err)
	}
	if err := r.CheckSizes(); err != nil {
		t.Fatalf("CheckSizes: %v", err)
	}
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	dec, err := DecodeAndValidate(bytes.NewReader(b))
	if err != nil {
		t.Fatalf("round trip decode: %v", err)
	}
	if !reflect.DeepEqual(r.Accuracy, dec.Accuracy) {
		t.Fatalf("accuracy round trip mismatch:\n got %+v\nwant %+v", dec.Accuracy, r.Accuracy)
	}
	// Marshal always writes computed accuracy, never a redundant explicit field on decode.
	var raw map[string]any
	if err := json.Unmarshal(b, &raw); err != nil {
		t.Fatal(err)
	}
	acc := raw["accuracy"].(map[string]any)
	benches := acc["benches"].([]any)
	summary := benches[0].(map[string]any)["summary"].(map[string]any)
	if summary["accuracy"] != 0.5 {
		t.Errorf("gsm8k accuracy = %v, want 0.5", summary["accuracy"])
	}
	skipped := benches[1].(map[string]any)
	if skipped["summary"].(map[string]any)["accuracy"] != nil {
		t.Errorf("skipped bench accuracy = %v, want null", skipped["summary"])
	}
}

func TestAccuracySummaryJSON(t *testing.T) {
	for _, tc := range []struct {
		name string
		s    AccuracySummary
		want string
	}{
		{"computed", AccuracySummary{N: 4, Correct: 3, Errors: 1}, `{"n":4,"correct":3,"errors":1,"accuracy":0.75}`},
		{"withheld", AccuracySummary{}, `{"n":0,"correct":0,"accuracy":null}`},
		{"explicit ignored when n zero", AccuracySummary{Accuracy: func() *float64 { v := 1.0; return &v }()}, `{"n":0,"correct":0,"accuracy":null}`},
	} {
		b, err := json.Marshal(tc.s)
		if err != nil {
			t.Fatal(err)
		}
		if string(b) != tc.want {
			t.Errorf("%s: got %s want %s", tc.name, b, tc.want)
		}
	}
	var s AccuracySummary
	if err := json.Unmarshal([]byte(`{"n":4,"correct":3,"errors":1,"accuracy":0.75}`), &s); err != nil {
		t.Fatal(err)
	}
	if s.Accuracy != nil {
		t.Errorf("redundant accuracy kept: %+v", s)
	}
	if err := json.Unmarshal([]byte(`{"n":4,"correct":3,"accuracy":0.5}`), &s); err != nil {
		t.Fatal(err)
	}
	if s.Accuracy == nil || *s.Accuracy != 0.5 {
		t.Errorf("non-redundant accuracy lost: %+v", s)
	}
	if err := json.Unmarshal([]byte(`{"n":1,"bogus":2}`), &s); err == nil {
		t.Error("unknown summary field accepted")
	}
}

func TestAccuracyInvalid(t *testing.T) {
	cases := []struct {
		name  string
		mut   func(a *Accuracy)
		field string
	}{
		{"bad suite", func(a *Accuracy) { a.Suite = "other" }, "accuracy.suite"},
		{"no version", func(a *Accuracy) { a.Version = "" }, "accuracy.version"},
		{"no benches", func(a *Accuracy) { a.Benches = nil }, "accuracy.benches"},
		{"unknown bench", func(a *Accuracy) { a.Benches[0].ID = "arc" }, "accuracy.benches[0].id"},
		{"duplicate bench", func(a *Accuracy) { a.Benches[1].ID = "gsm8k" }, "accuracy.benches[1].id"},
		{"bad skip", func(a *Accuracy) { s := "lazy"; a.Benches[1].Skipped = &s }, "accuracy.benches[1].skipped"},
		{"correct greater than n", func(a *Accuracy) { a.Benches[0].Summary.Correct = 5 }, "accuracy.benches[0].summary"},
		{"negative errors", func(a *Accuracy) { a.Benches[0].Summary.Errors = -1 }, "accuracy.benches[0].summary.errors"},
		{"accuracy out of range", func(a *Accuracy) {
			v := 1.5
			a.Benches[0].Summary.Accuracy = &v
		}, "accuracy.benches[0].summary.accuracy"},
		{"accuracy on n=0", func(a *Accuracy) {
			v := 0.0
			a.Benches[1].Summary.Accuracy = &v
		}, "accuracy.benches[1].summary.accuracy"},
		{"accuracy mismatch", func(a *Accuracy) {
			v := 0.9
			a.Benches[0].Summary.Accuracy = &v
		}, "accuracy.benches[0].summary.accuracy"},
		{"summary counts mismatch", func(a *Accuracy) { a.Benches[0].Summary.N = 5 }, "accuracy.benches[0].summary"},
		{"duplicate item index", func(a *Accuracy) { a.Benches[0].Items[1].Index = 0 }, "accuracy.benches[0].items[1].index"},
		{"errored ok", func(a *Accuracy) { a.Benches[0].Items[2].OK = true }, "accuracy.benches[0].items[2].ok"},
		{"errored missing kind", func(a *Accuracy) { a.Benches[0].Items[2].ErrorKind = "" }, "accuracy.benches[0].items[2].error_kind"},
		{"errored bad kind", func(a *Accuracy) { a.Benches[0].Items[2].ErrorKind = "weird" }, "accuracy.benches[0].items[2].error_kind"},
		{"kind without errored", func(a *Accuracy) { a.Benches[0].Items[0].ErrorKind = AccuracyErrHTTP }, "accuracy.benches[0].items[0].error_kind"},
		{"negative index", func(a *Accuracy) { a.Benches[0].Items[0].Index = -1 }, "accuracy.benches[0].items[0].index"},
		{"negative tokens", func(a *Accuracy) { a.Benches[0].Items[0].CompletionTokens = -1 }, "accuracy.benches[0].items[0].completion_tokens"},
		{"negative duration", func(a *Accuracy) { a.Benches[0].Items[0].DurationS = -1 }, "accuracy.benches[0].items[0].duration_s"},
		{"name too long", func(a *Accuracy) { a.Benches[0].Items[0].Name = strings.Repeat("x", 129) }, "accuracy.benches[0].items[0].name"},
		{"got too long", func(a *Accuracy) { a.Benches[0].Items[0].Got = strings.Repeat("x", 513) }, "accuracy.benches[0].items[0].got"},
		{"gold too long", func(a *Accuracy) { a.Benches[0].Items[0].Gold = strings.Repeat("x", 513) }, "accuracy.benches[0].items[0].gold"},
		{"error too long", func(a *Accuracy) { a.Benches[0].Items[2].Error = strings.Repeat("x", 1025) }, "accuracy.benches[0].items[2].error"},
		{"answer too long", func(a *Accuracy) { a.Benches[0].Items[0].Answer = strings.Repeat("x", MaxOutputBytes+1) }, "accuracy.benches[0].items[0].answer"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := accuracyRun(t)
			tc.mut(r.Accuracy)
			err := r.Validate()
			var ve ValidationErrors
			if !errors.As(err, &ve) {
				t.Fatalf("want ValidationErrors, got %v", err)
			}
			if !ve.Has(tc.field) {
				t.Fatalf("want error at %q, got %v", tc.field, ve)
			}
		})
	}
}

func TestAccuracyCheckSizes(t *testing.T) {
	r := loadGolden(t)
	r.Accuracy = sampleAccuracy()
	r.Accuracy.Benches[0].Items[0].Answer = strings.Repeat("y", MaxOutputBytes+1)
	err := r.CheckSizes()
	var ve ValidationErrors
	if !errors.As(err, &ve) || !ve.Has("accuracy.benches[0].items[0].answer") {
		t.Fatalf("CheckSizes want accuracy answer field, got %v", err)
	}
}

// Accuracy is additive: absent from the old golden and valid when the suite version moves.
func TestAccuracyOptionalForOlderRuns(t *testing.T) {
	r := loadGolden(t)
	if r.Accuracy != nil {
		t.Fatal("golden unexpectedly has accuracy")
	}
	if err := r.Validate(); err != nil {
		t.Fatalf("old run rejected: %v", err)
	}
}
