package main

import (
	"strings"
	"testing"
)

func TestExtractSVG(t *testing.T) {
	svg := `<svg viewBox="0 0 512 512"><circle cx="1" cy="2" r="3"/></svg>`
	for _, in := range []string{
		svg,
		"Here you go:\n```svg\n" + svg + "\n```\nHope it helps",
		"prefix <svg viewBox=\"0 0 1 1\"><path d=\"M0 0\"/></svg> suffix",
	} {
		if got := extractSVG(in); got == "" || !strings.Contains(got, "<svg") || !strings.HasSuffix(got, "</svg>") {
			t.Fatalf("extractSVG(%q) = %q", in, got)
		}
	}
	if got := extractSVG("no svg here"); got != "" {
		t.Fatalf("extractSVG prose = %q, want empty", got)
	}
}

func TestSVGWellFormed(t *testing.T) {
	if !svgWellFormed(`<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1"/></svg>`) {
		t.Fatal("valid svg rejected")
	}
	if svgWellFormed(`<svg><rect></svg>`) {
		t.Fatal("mismatched svg accepted")
	}
	if svgWellFormed("just text") {
		t.Fatal("non-svg accepted")
	}
}

func TestGenRequestPelican(t *testing.T) {
	r := genRequestPelican(pelicanOpts{maxTokens: 123, temperature: 0, disableThinking: true}, 7)
	if len(r.Messages) != 1 || !strings.Contains(r.Messages[0].Content, "pelican") {
		t.Fatalf("messages = %+v", r.Messages)
	}
	if r.MaxTokens != 123 || r.Seed == nil || *r.Seed != 7 || r.TopK != 1 || !r.NoCache || !r.DisableThinking {
		t.Fatalf("request = %+v", r)
	}
}
