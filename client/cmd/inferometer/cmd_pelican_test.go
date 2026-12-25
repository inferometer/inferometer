package main

import (
	"bufio"
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/schema"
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
	if r := genRequestPelican(pelicanOpts{temperature: 0.8}, 7); r.TopK != 0 || r.Temperature != 0.8 {
		t.Fatalf("a sampled draw must not be greedy: %+v", r)
	}
}

func TestPelicanRunIsValidCanary(t *testing.T) {
	report := pelicanReport{
		Client:   schema.ClientInfo{Version: "test", OS: "linux", Arch: "amd64"},
		Hardware: schema.Hardware{Source: schema.HardwareLocal, CPU: schema.CPU{Model: "test cpu", Cores: 8, Threads: 16}, RAM: schema.RAM{TotalGB: 64}, GPUs: []schema.GPU{{Name: "AMD Radeon RX 9070 XT", Vendor: "amd"}}, OS: schema.OSInfo{Name: "Linux"}},
		Engine:   schema.EngineInfo{Name: "llama.cpp", Version: "b12939", Backend: "vulkan", NCtx: 16384, Slots: 4},
		Model:    schema.ModelInfo{Evidence: schema.ModelEvidence{FileName: "model.gguf"}},
		Prompt:   schema.PelicanPrompt,
		Result:   pelicanResult{WallS: 12.5, TTFTMS: 300, PromptTokens: 74, CompletionTokens: 1200, ReasoningTokens: 800, TokensPerSecond: 20, OverallTPS: 18, SVG: "<svg/>", SVGBytes: 6, ValidSVG: true, FinishReason: "stop"},
	}
	r := pelicanRun(report, pelicanOpts{maxTokens: 16384, seed: 1, temperature: 0}, time.Now().Add(-13*time.Second))
	if r.Mode != schema.ModePelican || r.Profile != schema.ProfilePelican || r.Pelican == nil {
		t.Fatalf("run is not a pelican canary: %+v", r)
	}
	if r.Pelican.WallS != 12.5 || r.Pelican.CompletionTokens != 1200 || r.Pelican.MaxTokens != 16384 {
		t.Fatalf("pelican result = %+v", r.Pelican)
	}
	if len(r.Perf) != 0 || len(r.Concurrency) != 0 || len(r.Scenarios) != 0 {
		t.Fatal("pelican run must not carry benchmark sections")
	}
	if err := r.Validate(); err != nil {
		t.Fatalf("pelican run rejected: %v", err)
	}
}

// pelican --upload must show the same preview, ask the same question and scrub like run does.
func TestPelicanUploadPreviewsConfirmsAndScrubs(t *testing.T) {
	posts := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		posts++
		w.WriteHeader(http.StatusTeapot)
	}))
	defer srv.Close()
	report := pelicanReport{
		Client:   schema.ClientInfo{Version: "test", OS: "linux", Arch: "amd64"},
		Hardware: schema.Hardware{Source: schema.HardwareLocal, CPU: schema.CPU{Model: "cpu"}, GPUs: []schema.GPU{{Name: "gpu", Vendor: "amd"}}},
		Engine:   schema.EngineInfo{Name: "llama.cpp", LaunchCmdRaw: "srv -m /home/alice/x.gguf --api-key hunter2"},
		Model:    schema.ModelInfo{Evidence: schema.ModelEvidence{ServedIDs: []string{"/home/alice/x.gguf"}}},
		Prompt:   schema.PelicanPrompt, Result: pelicanResult{WallS: 1, SVG: "<svg/>", SVGBytes: 6, ValidSVG: true},
	}
	upload := func(answer string, yes bool) (string, error) {
		var w strings.Builder
		err := uploadPelican(context.Background(), bufio.NewReader(strings.NewReader(answer)), &w, pelicanOpts{server: srv.URL, yes: yes}, report, time.Now())
		return w.String(), err
	}
	out, err := upload("n\n", false)
	if err != nil || posts != 0 {
		t.Fatalf("declined upload: err=%v posts=%d", err, posts)
	}
	for _, want := range []string{"Upload preview", "Upload exactly this?", "srv -m x.gguf"} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	for _, bad := range []string{"alice", "hunter2"} {
		if strings.Contains(out, bad) {
			t.Errorf("preview shows %q", bad)
		}
	}
	if out, _ = upload("", true); posts != 1 || !strings.Contains(out, "Upload preview") || strings.Contains(out, "Upload exactly this?") {
		t.Errorf("--yes: posts=%d\n%s", posts, out)
	}
}
