// Package savedruns holds the drafting evidence of every public run of 2026-12-25 (702 runs), for tests of the drafting rule in
// the client and in the server. Equal ones are one entry, and values that have nothing to do with drafting are "x".
package savedruns

import (
	_ "embed"
	"encoding/json"
)

// Run is one kind of run with its expected answer.
type Run struct {
	Engine   string `json:"engine"`
	Command  string `json:"command"`
	Recorded bool   `json:"recorded"` // spec_decoding as uploaded
	Runs     int    `json:"runs"`
	State    string `json:"state"` // on | off | unknown
}

//go:embed runs.json
var raw []byte

// All returns the entries.
func All() ([]Run, error) {
	var out []Run
	err := json.Unmarshal(raw, &out)
	return out, err
}
