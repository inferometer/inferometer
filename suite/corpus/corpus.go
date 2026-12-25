// Package corpus embeds the text used to build benchmark prompts (BENCHMARK_SPEC §5).
// Selection is deterministic from (seed, length), so suite_version + item id fixes every prompt.
//
// SOURCES.md names the texts and gen/mix.py builds the prose. A change of the text requires a suite_version MAJOR bump (SPEC §12).
package corpus

import (
	"bytes"
	"compress/gzip"
	"embed"
	"io"
	"sync"
)

//go:embed data/*.gz
var files embed.FS

const (
	KindProse = "prose"
	KindCode  = "code"
)

var (
	mu    sync.Mutex
	cache = map[string]string{}
)

// Text returns the whole corpus of the given kind ("prose" default, or "code").
func Text(kind string) string {
	if kind != KindCode {
		kind = KindProse
	}
	mu.Lock()
	defer mu.Unlock()
	if s, ok := cache[kind]; ok {
		return s
	}
	raw, err := files.ReadFile("data/" + kind + ".txt.gz")
	if err != nil {
		return ""
	}
	zr, err := gzip.NewReader(bytes.NewReader(raw))
	if err != nil {
		return ""
	}
	b, _ := io.ReadAll(zr)
	cache[kind] = string(b)
	return cache[kind]
}

// Slice returns nChars bytes of prose starting at a seed-derived offset (wrapping around).
func Slice(seed uint64, nChars int) string { return SliceKind(KindProse, seed, nChars) }

// SliceKind is Slice for a specific kind. Starts on a word boundary; wraps around the corpus.
func SliceKind(kind string, seed uint64, nChars int) string {
	t := Text(kind)
	if t == "" || nChars <= 0 {
		return ""
	}
	// splitmix64 so adjacent seeds land far apart
	z := seed + 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	z ^= z >> 31
	off := int(z % uint64(len(t)))
	for off < len(t) && off > 0 && t[off-1] != ' ' && t[off-1] != '\n' {
		off++
	}
	if off >= len(t) {
		off = 0
	}
	var b bytes.Buffer
	b.Grow(nChars)
	for b.Len() < nChars {
		need := nChars - b.Len()
		end := off + need
		if end > len(t) {
			end = len(t)
		}
		b.WriteString(t[off:end])
		off = 0
	}
	return b.String()
}
