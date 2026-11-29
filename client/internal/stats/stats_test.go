package stats

import (
	"math"
	"testing"
)

func TestQuantile(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   []float64
		q    float64
		want float64
	}{
		{"empty", nil, 0.5, 0},
		{"single", []float64{7}, 0.99, 7},
		{"median odd", []float64{1, 2, 3}, 0.5, 2},
		{"median even", []float64{1, 2, 3, 4}, 0.5, 2.5},
		{"p99 interpolates", []float64{0, 100}, 0.99, 99},
		{"clamped", []float64{1, 2}, 5, 2},
	} {
		if got := Quantile(tc.in, tc.q); math.Abs(got-tc.want) > 1e-9 {
			t.Errorf("%s: got %v want %v", tc.name, got, tc.want)
		}
	}
}

func TestValid(t *testing.T) {
	for _, tc := range []struct {
		n    int
		q    float64
		want bool
	}{
		{19, 0.5, false}, {20, 0.5, true}, {999, 0.99, false}, {1000, 0.99, true},
		{0, 0.5, false}, {381, 0.99, false}, {381, 0.5, true}, {8, 0.99, false},
	} {
		if got := Valid(tc.n, tc.q); got != tc.want {
			t.Errorf("Valid(%d, %v) = %v, want %v", tc.n, tc.q, got, tc.want)
		}
	}
}

func TestVerdict(t *testing.T) {
	for _, tc := range []struct {
		cv   float64
		want string
	}{{0, Stable}, {0.05, Stable}, {0.0501, Noisy}, {0.10, Noisy}, {0.1001, Unstable}, {3, Unstable}} {
		if got := Verdict(tc.cv); got != tc.want {
			t.Errorf("Verdict(%v) = %s, want %s", tc.cv, got, tc.want)
		}
	}
}

func TestCV(t *testing.T) {
	for _, tc := range []struct {
		name  string
		in    []float64
		ok    bool
		stdev float64
		cv    float64
	}{
		{"none", nil, false, 0, 0},
		{"single rep has no stdev", []float64{10}, false, 0, 0},
		{"two", []float64{9, 11}, true, math.Sqrt2, math.Sqrt2 / 10},
		{"identical", []float64{5, 5, 5}, true, 0, 0},
		{"zero mean", []float64{0, 0}, false, 0, 0},
	} {
		sd, cv, ok := CV(tc.in)
		if ok != tc.ok || math.Abs(sd-tc.stdev) > 1e-9 || math.Abs(cv-tc.cv) > 1e-9 {
			t.Errorf("%s: got (%v, %v, %v) want (%v, %v, %v)", tc.name, sd, cv, ok, tc.stdev, tc.cv, tc.ok)
		}
	}
}

func TestBootstrapDeterministicAndBracketing(t *testing.T) {
	var blocks [][]float64
	for r := 0; r < 5; r++ {
		var b []float64
		for i := 0; i < 40; i++ {
			b = append(b, 10+float64(r)+float64(i%7)*0.1)
		}
		blocks = append(blocks, b)
	}
	a := BlockBootstrap(blocks, 0.5, 500, 42)
	b := BlockBootstrap(blocks, 0.5, 500, 42)
	if a != b {
		t.Fatalf("not deterministic: %+v vs %+v", a, b)
	}
	if !a.HasCI || !a.Valid || a.N != 200 {
		t.Fatalf("unexpected estimate %+v", a)
	}
	if !(a.Lo <= a.Value && a.Value <= a.Hi) {
		t.Errorf("CI [%v, %v] does not bracket value %v", a.Lo, a.Hi, a.Value)
	}
	if a.Hi-a.Lo <= 0 {
		t.Errorf("block bootstrap over differing blocks should have a non-degenerate CI, got [%v, %v]", a.Lo, a.Hi)
	}
}

func TestBlockBootstrapWiderThanIID(t *testing.T) {
	// Requests differ strongly from each other but are internally constant: resampling requests must give a
	// wider interval than resampling the pooled gaps as if independent.
	var blocks [][]float64
	var flat []float64
	for r := 0; r < 4; r++ {
		var b []float64
		for i := 0; i < 50; i++ {
			b = append(b, float64(10*(r+1)))
		}
		blocks = append(blocks, b)
		flat = append(flat, b...)
	}
	bb := BlockBootstrap(blocks, 0.5, 400, 1)
	ib := Bootstrap(flat, 0.5, 400, 1)
	if !(bb.Hi-bb.Lo > ib.Hi-ib.Lo) {
		t.Errorf("block CI [%v,%v] should be wider than iid CI [%v,%v]", bb.Lo, bb.Hi, ib.Lo, ib.Hi)
	}
}

func TestBootstrapEdgeCases(t *testing.T) {
	for _, tc := range []struct {
		name   string
		blocks [][]float64
		q      float64
		valid  bool
		hasCI  bool
		n      int
	}{
		{"no data", nil, 0.5, false, false, 0},
		{"one block no CI", [][]float64{{1, 2, 3}}, 0.5, false, false, 3},
		{"empty blocks ignored", [][]float64{{}, {4}, {}}, 0.99, false, false, 1},
		{"two small blocks", [][]float64{{1}, {2}}, 0.5, false, true, 2},
		{"p99 of 1000 valid", [][]float64{make([]float64, 500), make([]float64, 500)}, 0.99, true, true, 1000},
	} {
		e := BlockBootstrap(tc.blocks, tc.q, 50, 7)
		if e.Valid != tc.valid || e.HasCI != tc.hasCI || e.N != tc.n {
			t.Errorf("%s: %+v", tc.name, e)
		}
	}
}
