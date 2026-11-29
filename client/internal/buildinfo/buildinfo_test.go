package buildinfo

import (
	"os"
	"path/filepath"
	"testing"
)

func TestHashFile(t *testing.T) {
	p := filepath.Join(t.TempDir(), "x")
	os.WriteFile(p, []byte("abc"), 0o644)
	if got := HashFile(p); got != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" {
		t.Fatal(got)
	}
	if HashFile(p+"nope") != "" {
		t.Fatal("expected empty")
	}
	if h := Hash(); len(h) != 64 {
		t.Fatalf("exe hash %q", h)
	}
}
