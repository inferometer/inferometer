package phases

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/schema"
)

// A 3000-byte oracle reply must be capped when the output is created, so the run it lands in
// can never fail the schema's 2048-byte output check later.
func TestToOutputCapsOracleText(t *testing.T) {
	text := strings.Repeat("x", 3000)
	out := toOutput("p1", "chat", adapters.GenResult{Text: text, CompletionTokens: 42})
	if got, want := len(out.Text), schema.MaxOutputBytes; got != want {
		t.Fatalf("text is %d bytes, want %d", got, want)
	}
	if !utf8.ValidString(out.Text) {
		t.Fatal("capped text is not valid UTF-8")
	}
	if out.PromptID != "p1" || out.Mode != "chat" || out.CompletionTokens != 42 {
		t.Fatalf("unexpected output: %+v", out)
	}
	run := &schema.Run{Fidelity: &schema.Fidelity{Oracle: []schema.OracleOutput{out}}}
	if err := run.CheckSizes(); err != nil {
		t.Fatalf("capped output must pass the size check: %v", err)
	}
}

// The cap counts bytes, not runes, and never leaves a partial rune behind.
func TestToOutputCapsMultibyteText(t *testing.T) {
	out := toOutput("p1", "raw", adapters.GenResult{Text: strings.Repeat("é", 2000)}) // 4000 bytes
	if len(out.Text) > schema.MaxOutputBytes {
		t.Fatalf("text is %d bytes, want <= %d", len(out.Text), schema.MaxOutputBytes)
	}
	if !utf8.ValidString(out.Text) {
		t.Fatal("capped text is not valid UTF-8")
	}
}

func TestCapUTF8Boundary(t *testing.T) {
	if got := capUTF8("abc", 3); got != "abc" {
		t.Fatalf("exact fit changed: %q", got)
	}
	if got := capUTF8("abcd", 3); got != "abc" {
		t.Fatalf("over cap: %q", got)
	}
	// Cutting inside a 2-byte rune drops the partial rune.
	if got := capUTF8("aé", 2); got != "a" {
		t.Fatalf("partial rune kept: %q", got)
	}
}
