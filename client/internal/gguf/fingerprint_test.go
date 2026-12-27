package gguf

import (
	"bytes"
	"context"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// emptyGGUF is a header without metadata and tensors, then n bytes of data that count 0 to 250 again and again.
func emptyGGUF(n int) []byte {
	b := binary.LittleEndian.AppendUint32([]byte("GGUF"), 3)
	b = append(b, make([]byte, 16+8)...)
	for i := range n {
		b = append(b, byte(i%251))
	}
	return b
}

// The vectors of BENCHMARK_SPEC §2.3. They were computed with a second implementation, written in Python from the text of the spec.
func TestFingerprint(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, b []byte) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	fp := func(paths ...string) string {
		t.Helper()
		s, err := Fingerprint(context.Background(), paths)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	large, small := emptyGGUF(5_000_000), emptyGGUF(100)
	a, b := write("a.gguf", large), write("b.gguf", small)
	for _, c := range []struct {
		files []string
		want  string
	}{
		{[]string{a}, "gguf1:5e5a15518489259f0ce891b077780e4784fa9aa6eef650a39baf93ea849dc53b"},
		{[]string{b}, "gguf1:ee6e8dff17bcbcc51915b6d7b45e4b55fe0a3f85ae89ee4e7445257b9754edde"},
		{[]string{a, b}, "gguf1:b2086ba68c7df5ba8350a617ba8107ca44fc89d2c8fe2f2bc64473cf91eda765"},
	} {
		if got := fp(c.files...); got != c.want {
			t.Errorf("%d files: %s, want %s", len(c.files), got, c.want)
		}
	}

	changed := func(at int) []byte {
		b := bytes.Clone(large)
		b[at]++
		return b
	}
	seen := map[string]string{fp(a): "as it was"}
	for name, data := range map[string][]byte{
		"other version":             append([]byte("GGUF\x02"), large[5:]...),
		"one byte longer":           append(bytes.Clone(large), 0),
		"other first block":         changed(32 + 100),
		"other block in the middle": changed(32 + 31*(5_000_000-sampleBytes)/63),
		"other last block":          changed(len(large) - 1),
	} {
		got := fp(write("c.gguf", data))
		if old, ok := seen[got]; ok {
			t.Errorf("%s: same as %s", name, old)
		}
		seen[got] = name
	}
	if fp(a, b) == fp(b, a) {
		t.Error("the order of the files does not count")
	}
	if fp(write("moved.gguf", large)) != fp(a) {
		t.Error("the name of the file counts")
	}

	stopped, cancel := context.WithCancel(context.Background())
	cancel()
	for name, c := range map[string]struct {
		ctx   context.Context
		files []string
	}{
		"no files":     {context.Background(), nil},
		"missing":      {context.Background(), []string{a, filepath.Join(dir, "no")}},
		"another kind": {context.Background(), []string{write("x", make([]byte, 100))}},
		"stopped":      {stopped, []string{a}},
	} {
		if s, err := Fingerprint(c.ctx, c.files); err == nil || s != "" {
			t.Errorf("%s: %q, %v", name, s, err)
		}
	}
}
