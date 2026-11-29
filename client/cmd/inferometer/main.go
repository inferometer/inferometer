// Command inferometer is the Inferometer client. Each subcommand lives in its own
// cmd_<name>.go file and registers itself with rootCmd in init().
package main

import (
	"fmt"
	"os"

	"github.com/spf13/cobra"
)

var version = "0.0.0-dev"

var rootCmd = &cobra.Command{
	Use:     "inferometer",
	Short:   "Benchmark your LLM inference engine",
	Version: version,
}

func main() {
	if err := rootCmd.Execute(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
