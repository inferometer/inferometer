// Command genschema writes run.schema.json. Usage: go run ./cmd/genschema [out-path]
package main

import (
	"fmt"
	"os"

	"github.com/inferometer/inferometer/schema/internal/schemagen"
)

func main() {
	out := "run.schema.json"
	if len(os.Args) > 1 {
		out = os.Args[1]
	}
	b, err := schemagen.Generate()
	if err != nil {
		fmt.Fprintln(os.Stderr, "genschema:", err)
		os.Exit(1)
	}
	if err := os.WriteFile(out, b, 0o644); err != nil {
		fmt.Fprintln(os.Stderr, "genschema:", err)
		os.Exit(1)
	}
}
