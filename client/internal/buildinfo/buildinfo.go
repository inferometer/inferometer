// Package buildinfo reports the sha256 of the running executable. It is a self-reported label
// (a modified client can report anything), never authentication.
package buildinfo

import (
	"runtime/debug"
	"strings"

	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
	"sync"
)

var (
	once sync.Once
	hash string
)

// Hash returns the hex sha256 of os.Executable, computed once per process. Empty if unavailable.
func Hash() string {
	once.Do(func() {
		p, err := os.Executable()
		if err != nil {
			return
		}
		hash = HashFile(p)
	})
	return hash
}

// HashFile returns the hex sha256 of a file, or "" on error.
func HashFile(p string) string {
	f, err := os.Open(p)
	if err != nil {
		return ""
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil))
}

// VCS returns the source commit, modified-tree flag and Go version embedded at build time
// (empty commit for builds without VCS stamping, e.g. `go run`).
func VCS() (commit string, modified bool, goVersion string) {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return "", false, ""
	}
	for _, s := range bi.Settings {
		switch s.Key {
		case "vcs.revision":
			commit = s.Value
		case "vcs.modified":
			modified = s.Value == "true"
		}
	}
	return commit, modified, bi.GoVersion
}

// Version names a binary the release pipeline did not stamp: `go install ...@v0.1.16` reports the
// module version, a plain `go build` reports its VCS revision (dev-<short>[-dirty]). Without this a
// source build uploads "0.0.0-dev", which says nothing about which code produced the numbers.
func Version(fallback string) string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return fallback
	}
	if v := bi.Main.Version; v != "" && v != "(devel)" && !strings.HasPrefix(v, "v0.0.0-") {
		return strings.TrimPrefix(v, "v")
	}
	commit, modified, _ := VCS()
	if commit == "" {
		return fallback
	}
	short := commit
	if len(short) > 7 {
		short = short[:7]
	}
	if modified {
		return "dev-" + short + "-dirty"
	}
	return "dev-" + short
}
