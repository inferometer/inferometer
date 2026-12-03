package schema

import (
	"strings"
	"testing"
)

func pelicanBase(t *testing.T) *Run {
	t.Helper()
	r := loadGolden(t)
	r.Mode = ModePelican
	r.Profile = ProfilePelican
	r.Perf = nil
	r.Concurrency = nil
	r.Scenarios = nil
	r.Pelican = &PelicanResult{
		Prompt: PelicanPrompt, WallS: 12.5, TTFTMS: 300, PromptTokens: 74, CompletionTokens: 1200,
		TokensPerSecond: 20, OverallTokensPerSecond: 18, SVG: "<svg/>", SVGBytes: 6, ValidSVG: true,
	}
	return r
}

func TestPelicanValid(t *testing.T) {
	if err := pelicanBase(t).Validate(); err != nil {
		t.Fatalf("valid pelican run rejected: %v", err)
	}
}

func TestPelicanInvalid(t *testing.T) {
	cases := []struct {
		name  string
		mut   func(*Run)
		field string
	}{
		{"wrong prompt", func(r *Run) { r.Pelican.Prompt = "draw a bird" }, "pelican.prompt"},
		{"missing block", func(r *Run) { r.Pelican = nil }, "pelican"},
		{"profile not pelican", func(r *Run) { r.Profile = ProfileStandard }, "profile"},
		{"carries perf", func(r *Run) { r.Perf = []PerfResult{{Test: "tg128"}} }, "mode"},
		{"pelican block on run", func(r *Run) {
			r.Mode, r.Profile = ModeRun, ProfileStandard
		}, "pelican"},
		{"svg over cap", func(r *Run) { r.Pelican.SVGBytes = MaxPelicanSVGBytes + 1 }, "pelican.svg_bytes"},
		{"negative wall", func(r *Run) { r.Pelican.WallS = -1 }, "pelican.wall_s"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := pelicanBase(t)
			tc.mut(r)
			err := r.Validate()
			if err == nil || !strings.Contains(err.Error(), tc.field) {
				t.Fatalf("want error mentioning %q, got %v", tc.field, err)
			}
		})
	}
}
