package main

import (
	"encoding/base64"
	"encoding/json"
	"fmt"

	"github.com/spf13/cobra"

	"github.com/inferometer/inferometer/client/internal/manifest"
)

// manifest-key reports the compiled-in manifest verification key. The release workflow runs it on the
// built binary to prove the production key was injected; a missing/placeholder key fails here.
func init() {
	var asJSON bool
	cmd := &cobra.Command{
		Use:    "manifest-key",
		Short:  "Print the compiled manifest verification key (release check)",
		Hidden: true,
		Args:   cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			key, err := manifest.ValidatePublicKeyB64(manifest.PublicKeyB64)
			if err != nil {
				return err
			}
			id := manifest.KeyID(key)
			w := cmd.OutOrStdout()
			if asJSON {
				return json.NewEncoder(w).Encode(map[string]string{
					"public_key_b64": base64.StdEncoding.EncodeToString(key),
					"key_id":         id,
				})
			}
			fmt.Fprintln(w, id)
			return nil
		},
	}
	cmd.Flags().BoolVar(&asJSON, "json", false, "print the base64 key and key id as JSON")
	rootCmd.AddCommand(cmd)
}
