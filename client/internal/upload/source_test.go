package upload

import "testing"

func TestScrubKeepsPublicSourceURL(t *testing.T) {
	r := goldenRun(t)
	r.Engine.SourceURL = "https://github.com/someone/llama.cpp"
	r.Engine.SourceRef = "my-branch"
	out, _, err := Scrub(r, ScrubOptions{Hostname: "mybox", Username: "alice"})
	if err != nil {
		t.Fatal(err)
	}
	if out.Engine.SourceURL != "https://github.com/someone/llama.cpp" || out.Engine.SourceRef != "my-branch" {
		t.Fatalf("source scrubbed: %q %q", out.Engine.SourceURL, out.Engine.SourceRef)
	}
}
