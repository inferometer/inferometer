package corpus

import (
	"strings"
	"testing"

	"github.com/inferometer/inferometer/suite/passages"
)

func TestCorpus(t *testing.T) {
	if len(Text("prose")) < 1_000_000 || len(Text("code")) < 50_000 {
		t.Fatal("corpus too small")
	}
	if Slice(1, 5000) != Slice(1, 5000) || Slice(1, 100) == Slice(2, 100) {
		t.Fatal("slice determinism")
	}
	for _, n := range []int{1, 777, 3_000_000} {
		if len(Slice(42, n)) != n {
			t.Fatalf("len %d", n)
		}
	}
	if len(SliceKind("code", 3, 1000)) != 1000 {
		t.Fatal("code")
	}
}

// A model that finds a decode passage in its context, with the text that follows it, copies that text.
func TestPassagesAreNotInTheCorpus(t *testing.T) {
	prose := Text(KindProse)
	for i := range passages.Count() {
		p := passages.Text(i)
		for k := 0; k+60 <= len(p); k += 20 {
			if strings.Contains(prose, p[k:k+60]) {
				t.Fatalf("passage %d: %q is in the corpus", i, p[k:k+60])
			}
		}
	}
}

func TestProseIsPlainASCII(t *testing.T) { // it is cut at any byte
	for i, c := range []byte(Text(KindProse)) {
		if c > 126 || c < 32 && c != '\n' {
			t.Fatalf("byte %d is %#x", i, c)
		}
	}
}
