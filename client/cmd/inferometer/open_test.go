package main

import (
	"context"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/execx"
)

func TestOpenBrowserCommands(t *testing.T) {
	for _, c := range []struct{ goos, want string }{
		{"linux", "xdg-open https://s.test/r/abc"},
		{"darwin", "open https://s.test/r/abc"},
		{"windows", "rundll32 url.dll,FileProtocolHandler https://s.test/r/abc"},
	} {
		name, _ := openCommand(c.goos, "https://s.test/r/abc")
		f := &execx.Fake{Paths: map[string]bool{name: true}, Outputs: map[string]string{c.want: ""}}
		if err := openBrowser(context.Background(), f, c.goos, "https://s.test/r/abc"); err != nil {
			t.Errorf("%s: %v", c.goos, err)
		}
		if len(f.Calls) != 1 || f.Calls[0] != c.want {
			t.Errorf("%s: calls = %v", c.goos, f.Calls)
		}
	}
}

func TestOpenBrowserRefusesOtherSchemesAndMissingOpener(t *testing.T) {
	f := &execx.Fake{Paths: map[string]bool{"xdg-open": true}}
	for _, u := range []string{"file:///etc/passwd", "javascript:alert(1)", "", "https:///x", "ms-msdt:foo"} {
		if err := openBrowser(context.Background(), f, "linux", u); err == nil || len(f.Calls) != 0 {
			t.Errorf("%q: err=%v calls=%v", u, err, f.Calls)
		}
	}
	if err := openBrowser(context.Background(), &execx.Fake{}, "linux", "https://s.test/r/a"); err == nil || !strings.Contains(err.Error(), "manually") {
		t.Errorf("missing opener: %v", err)
	}
}
