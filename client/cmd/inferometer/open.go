package main

import (
	"context"
	"fmt"
	"net/url"
	"runtime"
	"time"

	"github.com/inferometer/inferometer/client/internal/execx"
)

// openCommand is the platform command that opens a URL in the default browser.
func openCommand(goos, u string) (name string, args []string) {
	switch goos {
	case "darwin":
		return "open", []string{u}
	case "windows":
		return "rundll32", []string{"url.dll,FileProtocolHandler", u}
	}
	return "xdg-open", []string{u}
}

// openBrowser opens an http(s) URL. It is only ever called for an explicit --open; other schemes are refused so a
// server-provided string can never become a file:// or custom-protocol launch.
func openBrowser(ctx context.Context, r execx.Runner, goos, u string) error {
	p, err := url.Parse(u)
	if err != nil || (p.Scheme != "http" && p.Scheme != "https") || p.Host == "" {
		return fmt.Errorf("refusing to open %q: not an http(s) URL", u)
	}
	name, args := openCommand(goos, u)
	if _, err := r.LookPath(name); err != nil {
		return fmt.Errorf("%s not found: open the link manually", name)
	}
	_, err = r.Run(ctx, name, args...)
	return err
}

func openDefaultBrowser(ctx context.Context, u string) error {
	return openBrowser(ctx, execx.Real{Timeout: 10 * time.Second}, runtime.GOOS, u)
}
