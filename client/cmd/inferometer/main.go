// Command inferometer is the Inferometer client. Each subcommand lives in its own
// cmd_<name>.go file and registers itself with rootCmd in init().
package main

import (
	"fmt"
	"os"

	"github.com/spf13/cobra"

	"github.com/inferometer/inferometer/client/internal/buildinfo"
)

// version is set by the release pipeline (-X main.version=...). A source build keeps the dev
// placeholder, so it is replaced by the module version or VCS revision it was actually built from.
var version = "0.0.0-dev"

func init() {
	if version == "0.0.0-dev" {
		version = buildinfo.Version(version)
		// rootCmd was built before init ran, so its Version captured the placeholder.
		rootCmd.Version = version
	}
}

var rootCmd = &cobra.Command{
	Use:     "inferometer",
	Short:   "Benchmark your LLM inference engine",
	Version: version,
}

var versionCmd = &cobra.Command{
	Use:   "version",
	Short: "Print the client version",
	Args:  cobra.NoArgs,
	Run: func(cmd *cobra.Command, _ []string) {
		fmt.Fprintln(cmd.OutOrStdout(), version)
	},
}

func init() {
	rootCmd.AddCommand(versionCmd)
}

func main() {
	if err := rootCmd.Execute(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
