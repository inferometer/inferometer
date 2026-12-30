package data

import "testing"

func TestEngineOf(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range []struct{ name, src, want string }{
		{"basalt", "https://github.com/dunkman/Basalt-Ampere", "basalt-ampere"},
		{"Basalt", "https://github.com/dunkman/basalt-ampere.git/", "basalt-ampere"},
		{"basalt", "https://github.com/KurrynDev13/Basalt-Ada", "basalt-ada"},
		{"basalt", "https://github.com/inferometer/tegel", "tegel"},
		{"strata", "https://github.com/simplexai-labs/PolyStrata", "polystrata"},
		// the original
		{"basalt", "https://github.com/jesdga95/basalt", "basalt"},
		// someone's own copy
		{"basalt", "https://github.com/someone/basalt", "basalt"},
		// no source
		{"basalt", "", "basalt"},
		// not the engine it comes from
		{"vllm", "https://github.com/dunkman/Basalt-Ampere", "vllm"},
		{"basalt-ampere", "https://github.com/dunkman/Basalt-Ampere", "basalt-ampere"},
		{"", "https://github.com/dunkman/Basalt-Ampere", ""},
	} {
		if got := c.EngineOf(x.name, x.src); got != x.want {
			t.Errorf("EngineOf(%q, %q) = %q, want %q", x.name, x.src, got, x.want)
		}
	}
}
