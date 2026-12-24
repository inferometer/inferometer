package benchinfo

import (
	"testing"

	"github.com/inferometer/inferometer/schema"
)

func TestRecordSize(t *testing.T) {
	doc := func(version string, weight, file, engram int64) *Doc {
		d := &Doc{Version: version}
		d.Model.WeightBytes, d.Model.FileBytes, d.Model.FileName = weight, file, "/home/alice/m.basalt"
		if engram > 0 {
			d.Model.Parts.Engram = &Part{Bytes: engram}
		}
		return d
	}
	var e schema.ModelEvidence
	if !RecordSize(doc("1.1.0", 20, 42, 22), &e) || *e.Size != (schema.ModelSize{WeightBytes: 20, EngramBytes: 22, Source: schema.SizeSourceEngine}) || e.FileName != "m.basalt" {
		t.Fatalf("1.1: %+v, file %q", e.Size, e.FileName)
	}
	for name, d := range map[string]*Doc{
		"no document":             nil,
		"1.0 may count the whole": doc("1.0.0", 42, 0, 0),
		"major only":              doc("1", 42, 0, 0),
		"larger than the files":   doc("1.1", 43, 42, 0),
		"no weight size":          doc("1.1", 0, 42, 0),
	} {
		var e schema.ModelEvidence
		if RecordSize(d, &e) || e.Size != nil {
			t.Errorf("%s: recorded %+v", name, e.Size)
		}
	}
	read := schema.ModelEvidence{}
	read.SetSize(19, 0, "m.gguf", "", schema.SizeSourceFile)
	if RecordSize(doc("1.2", 20, 0, 0), &read) || read.Size.WeightBytes != 19 || read.FileName != "m.gguf" {
		t.Errorf("the engine's size replaced the one read from the file: %+v", read.Size)
	}
}
