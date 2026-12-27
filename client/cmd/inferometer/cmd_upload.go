package main

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/inferometer/inferometer/client/internal/install"
	"github.com/inferometer/inferometer/client/internal/upload"
	"github.com/inferometer/inferometer/schema"
)

// DefaultServer is the public Inferometer API. Upload is opt-in, but once requested it should not require a URL.
const DefaultServer = "https://api.inferometer.fyi"

// explicitServerURL returns only a user-configured server (flag or environment), so challenge fetching does not
// contact production for a local-only run. INFEROMETER_BASE_URL is the older name for INFEROMETER_SERVER.
func explicitServerURL(flag string) string {
	if s := strings.TrimSpace(flag); s != "" {
		return s
	}
	if s := strings.TrimSpace(os.Getenv("INFEROMETER_SERVER")); s != "" {
		return s
	}
	return strings.TrimSpace(os.Getenv("INFEROMETER_BASE_URL"))
}

// serverURL resolves the API base: flag, then INFEROMETER_SERVER (or its alias INFEROMETER_BASE_URL), then the
// public server. There is no "disabled" sentinel: a local run simply omits --upload, and `upload --dry-run`
// previews without contacting anything.
func serverURL(flag string) string {
	if s := explicitServerURL(flag); s != "" {
		return s
	}
	return DefaultServer
}

// manifestSource resolves the signed manifest location: --manifest, then <server>/manifest.json.
func manifestSource(flag, server string) string {
	if s := strings.TrimSpace(flag); s != "" {
		return s
	}
	return strings.TrimRight(serverURL(server), "/") + "/manifest.json"
}

// telemetryPathFor is where `inferometer run` saves the telemetry blob next to out.
func telemetryPathFor(out string) string {
	return strings.TrimSuffix(out, ".json") + ".telemetry.jsonl.zst"
}

type uploadOpts struct {
	server, telemetry string
	yes, showJSON     bool
	open              bool   // --open: open the report page in the browser after a successful upload
	dryRun            bool   // --dry-run: prepare and preview, write the exact document, never contact the server
	dryRunOut         string // --dry-run-out: where --dry-run writes the document (default: <run>.upload.json)
	endpoint          string // engine endpoint, when known: removed from error text
}

// uploadRun scrubs, previews, confirms (unless --yes) and uploads the run file.
func uploadRun(ctx context.Context, in *bufio.Reader, w io.Writer, runPath string, o uploadOpts) error {
	server := serverURL(o.server)
	f, err := os.Open(runPath)
	if err != nil {
		return err
	}
	run, err := schema.DecodeAndValidate(f)
	f.Close()
	if err != nil {
		return fmt.Errorf("%s: %w", runPath, err)
	}
	// A remote engine's GPU is not on this machine. Anything the local sampler recorded (or an old
	// blob next to run.json) describes the submitting machine, so it must not travel as engine telemetry.
	if run.Hardware.Source == schema.HardwareRemote {
		if run.TelemetrySummary != nil {
			run.TelemetrySummary = nil
			fmt.Fprintln(w, "Remote engine: dropping telemetry_summary (collected on this machine, not the engine host).")
		}
		if o.telemetry != "" {
			fmt.Fprintf(w, "Remote engine: not uploading %s (collected on this machine, not the engine host).\n", o.telemetry)
			o.telemetry = ""
		}
	}
	askCacheRepo(in, w, run, upload.LoadCacheRepo(runPath), o.yes || o.dryRun)
	c := &upload.Client{Server: server, Scrub: scrubOptions(o.endpoint), Challenge: upload.LoadChallenge(runPath, time.Now())}
	if why := c.Separate(run); why != "" {
		fmt.Fprintf(w, "note: %s, so its page will say \"uploaded separately\". To avoid that, upload within 6 hours from the PC and folder of the run.\n", why)
	}
	clean, err := c.Prepare(run)
	if err != nil {
		return err
	}
	// Pre-upload check: name the exact field and byte count before showing the preview, so an
	// oversized run is refused here and never silently lost to a server-side 413/422.
	if _, err := upload.Check(clean); err != nil {
		return fmt.Errorf("%s: %w", runPath, err)
	}
	var tel io.Reader
	telBytes := int64(-1)
	if o.telemetry != "" {
		b, err := os.ReadFile(o.telemetry)
		if err != nil {
			return fmt.Errorf("telemetry: %w", err)
		}
		tel, telBytes = strings.NewReader(string(b)), int64(len(b))
	}
	if err := showPreview(w, clean, telBytes, o.showJSON); err != nil {
		return err
	}
	if o.dryRun {
		return writeDryRun(w, clean, runPath, o.dryRunOut, telBytes)
	}
	if !confirmUpload(in, w, server, o.yes) {
		fmt.Fprintf(w, "Upload cancelled; the run is still at %s. To upload it later: inferometer upload %s\n", runPath, runPath)
		return nil
	}
	res, err := c.Upload(ctx, clean, tel)
	if res != nil {
		printUploaded(w, res)
		if tel != nil && res.TelemetryUploaded {
			fmt.Fprintln(w, "Telemetry uploaded.")
		}
		if err == nil {
			showReport(ctx, w, c, res, server, o.open)
		}
	}
	return err
}

// askCacheRepo asks whether to include a repository name that is known only from the local Hugging Face cache. Nothing
// here can tell a private repository from a public one, so without a yes the name stays out.
func askCacheRepo(in *bufio.Reader, w io.Writer, run *schema.Run, repo string, noQuestion bool) {
	if repo == "" || run.Model.Evidence.HFRepo != "" {
		return
	}
	if noQuestion {
		fmt.Fprintf(w, "note: the name of the model's Hugging Face repository (%s) is left out, because it is known only from your local cache and may be private\n", repo)
		return
	}
	switch strings.ToLower(ask(in, w, "The model files are from "+repo+" in your Hugging Face cache. Include that name? Say no if the repository is private. y/N", "n")) {
	case "y", "yes":
		run.Model.Evidence.HFRepo = repo
	}
}

// scrubOptions lists the private values this process knows: names and home directory, the engine API key and the
// engine endpoint (empty when unknown).
func scrubOptions(endpoint string) upload.ScrubOptions {
	o := upload.DefaultScrubOptions()
	o.Endpoint = endpoint
	for _, k := range []string{apiKey, engineAPIKeyEnv()} {
		if k != "" {
			o.Secrets = append(o.Secrets, k)
		}
	}
	return o
}

// showPreview prints what will be sent. clean is the scrubbed document. Every upload path must call it.
func showPreview(w io.Writer, clean *schema.Run, telBytes int64, showJSON bool) error {
	fmt.Fprintln(w, upload.Preview(clean, telBytes))
	if showJSON {
		doc, err := upload.Encode(clean)
		if err != nil {
			return err
		}
		fmt.Fprintf(w, "\n%s\n\n", doc)
	}
	return nil
}

// confirmUpload names the server and asks for consent, unless --yes gave it.
func confirmUpload(in *bufio.Reader, w io.Writer, server string, yes bool) bool {
	fmt.Fprintf(w, "Server: %s\n", server)
	if yes {
		return true
	}
	fmt.Fprint(w, "Upload exactly this? [y/N]: ")
	line, _ := in.ReadString('\n')
	l := strings.ToLower(strings.TrimSpace(line))
	return l == "y" || l == "yes"
}

// printUploaded shows the submission id and the claim token once. The token is also saved in install.json, but a
// one-line copy means a later delete does not depend on finding the config dir.
func printUploaded(w io.Writer, res *upload.Result) {
	fmt.Fprintf(w, "Uploaded: %s\n", res.URL)
	fmt.Fprintf(w, "Submission: %s\n", res.ID)
	if res.ClaimToken != "" {
		fmt.Fprintf(w, "Claim token: %s\n", res.ClaimToken)
	}
	fmt.Fprintf(w, "To delete it later: inferometer delete %s\n", res.ID)
}

// writeDryRun saves the exact document an upload would send (after scrubbing) and sends nothing.
func writeDryRun(w io.Writer, clean *schema.Run, runPath, out string, telBytes int64) error {
	doc, err := upload.Encode(clean)
	if err != nil {
		return fmt.Errorf("encode: %w", err)
	}
	if out == "" {
		out = strings.TrimSuffix(runPath, filepath.Ext(runPath)) + ".upload.json"
	}
	if err := os.WriteFile(out, append(doc, '\n'), 0o600); err != nil {
		return fmt.Errorf("write %s: %w", out, err)
	}
	fmt.Fprintf(w, "Dry run: nothing was sent.\nThe exact document an upload would send is in %s (%d bytes).\n", out, len(doc))
	if telBytes >= 0 {
		fmt.Fprintf(w, "The telemetry file would be sent as is (%d bytes).\n", telBytes)
	}
	return nil
}

// showReport prints the short post-upload summary and the report link (ARCHITECTURE §8). It never fails the upload: any
// error from the report endpoint only shortens the output. The browser opens only with --open.
func showReport(ctx context.Context, w io.Writer, c *upload.Client, res *upload.Result, server string, open bool) {
	link := upload.ReportLink(res.URL, server, res.ID)
	rctx, cancel := context.WithTimeout(ctx, 25*time.Second)
	defer cancel()
	if rep, err := c.FetchReport(rctx, res.ID); err != nil {
		fmt.Fprintf(w, "(no summary available right now: %v)\n", err)
	} else {
		for _, l := range rep.Summary() {
			fmt.Fprintln(w, l)
		}
	}
	fmt.Fprintf(w, "Report:   %s\n", link)
	if open {
		if err := openDefaultBrowser(ctx, link); err != nil {
			fmt.Fprintf(w, "could not open the browser: %v\n", err)
		}
	}
}

func init() {
	var o uploadOpts
	up := &cobra.Command{
		Use:   "upload run.json",
		Short: "Preview and upload a run.json (and its telemetry) to an Inferometer server",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if o.telemetry == "" {
				if p := telemetryPathFor(args[0]); fileExists(p) {
					o.telemetry = p
				}
			}
			return uploadRun(cmd.Context(), bufio.NewReader(cmd.InOrStdin()), cmd.OutOrStdout(), args[0], o)
		},
	}
	f := up.Flags()
	f.StringVar(&o.telemetry, "telemetry", "", "telemetry blob (default: run.telemetry.jsonl.zst next to run.json, if present)")
	f.BoolVar(&o.yes, "yes", false, "assume yes for every prompt (install/launch, upload, questions)")
	f.BoolVar(&o.showJSON, "show-json", false, "print the full JSON document that will be sent")
	f.BoolVar(&o.open, "open", false, "open the report page in your browser after a successful upload")
	f.StringVar(&o.server, "server", "", "Inferometer server base URL (default: https://api.inferometer.fyi)")
	f.BoolVar(&o.dryRun, "dry-run", false, "prepare and preview the upload, save the exact document it would send, and send nothing")
	f.StringVar(&o.dryRunOut, "dry-run-out", "", "with --dry-run: file for the document (default: <run>.upload.json)")
	f.StringVar(&o.dryRunOut, "out", "", "with --dry-run: file for the document (deprecated alias)")
	deprecatedFlag(up, "out", "dry-run-out")
	rootCmd.AddCommand(up)

	var server string
	del := &cobra.Command{
		Use:   "delete <id>",
		Short: "Delete a submission you uploaded from this machine",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			c := &upload.Client{Server: deleteServer(server, args[0])}
			ctx, cancel := context.WithTimeout(cmd.Context(), 2*time.Minute)
			defer cancel()
			if err := c.Delete(ctx, args[0]); err != nil {
				return err
			}
			fmt.Fprintf(cmd.OutOrStdout(), "Deleted %s\n", args[0])
			return nil
		},
	}
	del.Flags().StringVar(&server, "server", "", "server base URL (default: the one used at upload time, else https://api.inferometer.fyi)")
	rootCmd.AddCommand(del)
}

// deleteServer is the server to delete id from: the flag, else "" when the upload is on record (upload.Delete then uses
// the recorded server), else the default server, where a signature of this install's key replaces the lost token.
func deleteServer(flag, id string) string {
	if flag != "" {
		return flag
	}
	if u, ok, err := install.Lookup(id); err == nil && ok && u.Server != "" {
		return ""
	}
	return serverURL("")
}

func fileExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}
