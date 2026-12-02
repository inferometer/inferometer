package main

import "github.com/spf13/cobra"

// deprecatedFlag keeps a renamed flag working for one release. pflag hides it from --help and prints
// a deprecation warning naming the replacement when it is used.
func deprecatedFlag(cmd *cobra.Command, old, new string) {
	_ = cmd.Flags().MarkDeprecated(old, "use --"+new+" instead")
	_ = cmd.Flags().MarkHidden(old)
}

// hiddenFlag removes an expert-only flag from the default help without deprecating it.
func hiddenFlag(cmd *cobra.Command, name string) {
	_ = cmd.Flags().MarkHidden(name)
}
