package schema

import (
	"errors"
	"testing"
)

func TestSetSizePrecedence(t *testing.T) {
	var e ModelEvidence
	if e.SetSize(0, 5, "a.gguf", "", SizeSourceFile) || e.SetSize(5, 0, "a.gguf", "", "guess") || e.Size != nil || e.FileName != "" {
		t.Fatalf("an unknown size or source was recorded: %+v", e)
	}
	if !e.SetSize(10, 3, "/home/alice/reported.basalt", "org/repo", SizeSourceEngine) {
		t.Fatal("engine size refused")
	}
	if *e.Size != (ModelSize{10, 3, SizeSourceEngine}) || e.FileName != "reported.basalt" || e.HFRepo != "org/repo" {
		t.Fatalf("%+v %+v", e, e.Size)
	}
	if !e.SetSize(20, 0, `C:\Users\alice\real.gguf`, "other/repo", SizeSourceFile) {
		t.Fatal("the file must win over the engine")
	}
	if *e.Size != (ModelSize{20, 0, SizeSourceFile}) || e.FileName != "real.gguf" || e.HFRepo != "org/repo" {
		t.Fatalf("%+v %+v", e, e.Size)
	}
	if e.SetSize(30, 0, "x", "", SizeSourceEngine) || e.SetSize(30, 0, "x", "", SizeSourceOllama) || e.Size.WeightBytes != 20 || e.FileName != "real.gguf" {
		t.Fatalf("a weaker source replaced the file: %+v", e)
	}
	var f ModelEvidence
	f.SetSize(1, 0, "", "/home/alice/x", SizeSourceEngine)
	f.SetSize(1, 0, "", "home/alice/x", SizeSourceEngine)
	if f.HFRepo != "" {
		t.Fatalf("a path was taken for a repo: %q", f.HFRepo)
	}
}

func TestSizeValidation(t *testing.T) {
	for _, c := range []struct {
		size  ModelSize
		field string
	}{
		{ModelSize{WeightBytes: 20516282464, EngramBytes: 21760487616, Source: SizeSourceFile}, ""},
		{ModelSize{Source: SizeSourceFile}, "model.evidence.size.weight_bytes"},
		{ModelSize{WeightBytes: 1 << 60, Source: SizeSourceFile}, "model.evidence.size.weight_bytes"},
		{ModelSize{WeightBytes: 1, EngramBytes: -1, Source: SizeSourceFile}, "model.evidence.size.engram_bytes"},
		{ModelSize{WeightBytes: 1, Source: "estimate"}, "model.evidence.size.source"},
	} {
		r := goldenRun()
		r.Model.Evidence.Size = &c.size
		err := r.Validate()
		var ve ValidationErrors
		if c.field == "" && err != nil || c.field != "" && (!errors.As(err, &ve) || !ve.Has(c.field)) {
			t.Errorf("%+v: %v, want an error at %q", c.size, err, c.field)
		}
	}
}
