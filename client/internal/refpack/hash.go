// Package refpack builds and uploads reference packs on the user's machine (docs/BENCHMARK_SPEC.md §7.4,
// refpacks/FORMAT.md). kind=file packs are produced here with a pinned llama.cpp CPU build; kind=base packs
// are produced by the Python tool in refpacks/ run through a pinned `uv`.
package refpack

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
)

// SHA256File hashes path in a streaming fashion (1 MiB reads). progress, if non-nil, is called with
// (bytes done, total) after every chunk; ctx cancellation aborts.
func SHA256File(ctx context.Context, path string, progress func(done, total int64)) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	var total int64
	if fi, err := f.Stat(); err == nil {
		total = fi.Size()
	}
	h := sha256.New()
	buf := make([]byte, 1<<20)
	var done int64
	for {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		n, err := f.Read(buf)
		if n > 0 {
			h.Write(buf[:n])
			done += int64(n)
			if progress != nil {
				progress(done, total)
			}
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return "", err
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
