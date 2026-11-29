// Package schemagen builds the JSON Schema (draft 2020-12) for schema.Run.
package schemagen

import (
	"encoding/json"
	"reflect"

	"github.com/invopop/jsonschema"

	"github.com/inferometer/inferometer/schema"
)

// ID is the $id of the generated schema.
const ID = "https://inferometer.fyi/schema/run.v1.json"

// Generate returns the indented JSON Schema for schema.Run, with a trailing newline.
func Generate() ([]byte, error) {
	r := &jsonschema.Reflector{
		DoNotReference: false,
		Mapper: func(t reflect.Type) *jsonschema.Schema {
			switch t {
			case reflect.TypeOf(schema.Mode("")):
				return &jsonschema.Schema{Type: "string", Enum: toAny(schema.ValidModes)}
			case reflect.TypeOf(schema.Profile("")):
				return &jsonschema.Schema{Type: "string", Enum: toAny(schema.ValidProfiles)}
			}
			return nil
		},
	}
	s := r.Reflect(&schema.Run{})
	s.ID = jsonschema.ID(ID)
	s.Title = "Inferometer run document"
	out, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(out, '\n'), nil
}

func toAny[T any](xs []T) []any {
	out := make([]any, len(xs))
	for i, x := range xs {
		out[i] = x
	}
	return out
}
