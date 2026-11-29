package corpus

import "testing"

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
