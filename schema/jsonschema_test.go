package schema_test

import (
	"bytes"
	"encoding/json"
	"os"
	"testing"

	"github.com/inferometer/inferometer/schema/internal/schemagen"
)

func TestSchemaFileUpToDate(t *testing.T) {
	want, err := schemagen.Generate()
	if err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile("run.schema.json")
	if err != nil {
		t.Fatalf("run.schema.json missing; run `go run ./cmd/genschema`: %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatal("run.schema.json is stale; run `cd schema && go run ./cmd/genschema`")
	}
	var m map[string]any
	if err := json.Unmarshal(got, &m); err != nil {
		t.Fatal(err)
	}
	if m["$id"] != schemagen.ID {
		t.Errorf("$id = %v", m["$id"])
	}
	if m["$schema"] != "https://json-schema.org/draft/2020-12/schema" {
		t.Errorf("$schema = %v", m["$schema"])
	}
}
