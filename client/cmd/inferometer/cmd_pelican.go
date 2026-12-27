package main

// `inferometer pelican` is a deliberately small, separate canary: one fixed creative prompt, one SVG, wall-clock
// timing and throughput. It is not part of `run` and never contributes to the ranking tables. The point is to expose
// the difference between "fast decode" and "actually finishes the drawing", especially for thinking models.

import (
	"bufio"
	"context"
	"encoding/json"
	"encoding/xml"
	"fmt"
	"io"
	"os"
	"runtime"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/buildinfo"
	"github.com/inferometer/inferometer/client/internal/install"
	"github.com/inferometer/inferometer/client/internal/locality"
	"github.com/inferometer/inferometer/client/internal/upload"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/drafting"
)

const pelicanPrompt = schema.PelicanPrompt

type pelicanOpts struct {
	endpoint, model, engineName, hardwareFile, out string
	server, baseModel, quant, quantizer, format    string
	engineBackend                                  string
	maxTokens, seed                                int
	temperature                                    float64
	disableThinking, jsonOut, upload, ramOffload   bool
	yes, inspectProcess                            bool
	noTerminal                                     bool // nobody can answer a question
	timeout                                        time.Duration
}

type pelicanReport struct {
	SchemaVersion int               `json:"schema_version"`
	CreatedAt     time.Time         `json:"created_at"`
	Client        schema.ClientInfo `json:"client"`
	Hardware      schema.Hardware   `json:"hardware"`
	Engine        schema.EngineInfo `json:"engine"`
	Model         schema.ModelInfo  `json:"model"`
	Prompt        string            `json:"prompt"`
	Result        pelicanResult     `json:"result"`
}

type pelicanResult struct {
	WallS            float64 `json:"wall_s"`
	TTFTMS           float64 `json:"ttft_ms"`
	PromptTokens     int     `json:"prompt_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	ReasoningTokens  int     `json:"reasoning_tokens"`
	TokensPerSecond  float64 `json:"tokens_per_second"`
	OverallTPS       float64 `json:"overall_tokens_per_second"`
	FinishReason     string  `json:"finish_reason,omitempty"`
	StreamEnded      bool    `json:"stream_ended"`
	SVG              string  `json:"svg,omitempty"`
	SVGBytes         int     `json:"svg_bytes"`
	ValidSVG         bool    `json:"valid_svg"`
	ReasoningChars   int     `json:"reasoning_chars"`
}

func pelicanCmd() *cobra.Command {
	o := pelicanOpts{maxTokens: 16384, seed: 1, timeout: 30 * time.Minute, out: "pelican.json"}
	cmd := &cobra.Command{
		Use:   "pelican",
		Short: "Draw a pelican on a unicycle as SVG and report wall-clock time and throughput",
		Long: "A separate canary, not a ranking run: detects the engine/model/hardware, asks for one fixed SVG, and\n" +
			"reports wall-clock draw time, TTFT, completion tokens and decode tok/s. Thinking models are measured with\n" +
			"thinking enabled by default; use --disable-thinking to compare. The report is written locally; --upload\n" +
			"also submits it as a pelican-mode run and creates its gallery entry, after a preview and a confirmation\n" +
			"(--yes skips the question).",
		RunE: func(cmd *cobra.Command, args []string) error {
			o.noTerminal = !canAnswer(cmd.InOrStdin())
			return runPelican(cmd.Context(), bufio.NewReader(cmd.InOrStdin()), cmd.OutOrStdout(), o)
		},
	}
	f := cmd.Flags()
	f.StringVar(&o.endpoint, "endpoint", "", "OpenAI-compatible endpoint, e.g. http://127.0.0.1:8080 (required)")
	f.StringVar(&o.model, "model", "", "model id served by the endpoint (optional)")
	f.StringVar(&o.engineName, "engine-name", "", "engine adapter name when detection is ambiguous")
	f.StringVar(&o.engineBackend, "engine-backend", "", "compute backend of the engine build: cuda | rocm | vulkan | metal | sycl | cpu")
	f.BoolVar(&o.inspectProcess, "inspect-process", false, "look up the backend in the local engine process and the file names in its folder (opt-in; read-only)")
	f.StringVar(&o.hardwareFile, "hardware", "", "hardware JSON from `inferometer detect --json` on the engine host")
	f.IntVar(&o.maxTokens, "max-tokens", o.maxTokens, "generation cap for the SVG")
	f.IntVar(&o.seed, "seed", o.seed, "sampling seed (fixed by default so the canary is comparable)")
	f.Float64Var(&o.temperature, "temperature", 0, "sampling temperature; 0 keeps the canary deterministic")
	f.BoolVar(&o.disableThinking, "disable-thinking", false, "ask the engine to skip its reasoning phase")
	f.DurationVar(&o.timeout, "timeout", o.timeout, "hard cap for the whole draw")
	f.StringVar(&o.out, "out", o.out, "where to write the pelican report JSON")
	f.BoolVar(&o.jsonOut, "json", false, "print the full report JSON instead of the summary")
	f.BoolVar(&o.upload, "upload", false, "submit the canary as a pelican-mode run and create its gallery entry")
	f.BoolVar(&o.yes, "yes", false, "with --upload: upload after the preview without asking")
	f.StringVar(&o.server, "server", "", "Inferometer API base URL for --upload (default: the public server)")
	f.StringVar(&o.baseModel, "base-model", "", "canonical model name/display for engines that do not report GGUF metadata")
	f.StringVar(&o.quant, "quant", "", "quant label for engines that do not report GGUF metadata (requires --base-model)")
	f.StringVar(&o.quantizer, "quantizer", "", "quantizer name for --base-model/--quant")
	f.StringVar(&o.format, "format", "gguf", "model format for --base-model/--quant")
	f.BoolVar(&o.ramOffload, "ram-offload", false, "record that some weights/expert cache ran in system RAM")
	_ = cmd.MarkFlagRequired("endpoint")
	return cmd
}

func init() { rootCmd.AddCommand(pelicanCmd()) }

func runPelican(parent context.Context, in *bufio.Reader, w io.Writer, o pelicanOpts) error {
	// The cap is for the draw. The upload question may wait longer than that.
	ctx, cancel := context.WithTimeout(parent, o.timeout)
	defer cancel()
	endpoint := strings.TrimRight(strings.TrimSpace(o.endpoint), "/")
	if endpoint == "" {
		return fmt.Errorf("--endpoint is required")
	}
	local := locality.HostIsThisMachine(endpoint)
	a, err := detectAdapter(ctx, endpoint, o.model, o.engineName)
	if err != nil {
		return err
	}
	eng, model, perr := a.Probe(ctx)
	if perr != nil {
		fmt.Fprintf(w, "warning: engine probe failed: %v\n", perr)
	}
	if eng.Name == "" {
		eng.Name = a.Name()
	}
	if o.engineName != "" {
		eng.Name = o.engineName
	}
	// An upload shows the backend, and llama.cpp's API does not report it. Without an upload nothing needs it.
	qo := runOpts{inspectProcess: o.inspectProcess, yes: o.yes, noTerminal: o.noTerminal}
	if normalizeBackend(o.engineBackend) != "" {
		eng.Backend, eng.BackendSource = normalizeBackend(o.engineBackend), schema.BackendSourceFlag
	} else if normalizeBackend(eng.Backend) == "" && (o.upload || o.inspectProcess) {
		qw := w
		if o.jsonOut {
			qw = os.Stderr
		}
		if local && mayInspect(in, qw, qo, pelicanBackendQuestion) {
			if tree, ok := processForEndpoint(ctx, endpoint, false); ok {
				if b, _ := backendFromLibs(tree.Engine().Exe, tree.Engine().PID); b != "" {
					eng.Backend, eng.BackendSource = b, schema.BackendSourceLibs
				}
			}
		}
		if eng.Backend == "" && !o.yes && !o.noTerminal {
			eng.Backend, eng.BackendSource = askBackend(in, qw, "the picture is then shown without one")
		}
		if eng.Backend == "" {
			noteUnknownBackend(qw, qo, local, "the picture will be shown without one")
		}
		// The time spent on the questions does not count against the draw.
		cancel()
		ctx, cancel = context.WithTimeout(parent, o.timeout)
		defer cancel()
	}
	if normalizeBackend(eng.Backend) != "" {
		eng.Backend = normalizeBackend(eng.Backend)
		if eng.BackendSource == "" {
			eng.BackendSource = schema.BackendSourceProbe
		}
	}
	if o.baseModel != "" || o.quant != "" {
		if o.baseModel == "" || o.quant == "" {
			return fmt.Errorf("--base-model and --quant must be used together")
		}
		format := o.format
		if format == "" {
			format = "gguf"
		}
		model.UserConfirmed = &schema.ModelIdentity{BaseModel: o.baseModel, Quant: o.quant, Format: format}
		setMaker(model.UserConfirmed, o.quantizer, "", "")
	}
	if o.ramOffload {
		if eng.Flags == nil {
			eng.Flags = map[string]any{}
		}
		eng.Flags["ram_offload"] = true
	}
	hw, err := hardwareFor(ctx, local, runOpts{hardwareFile: o.hardwareFile}, w)
	if err != nil {
		return err
	}
	client := schema.ClientInfo{Version: version, OS: runtime.GOOS, Arch: runtime.GOARCH, BuildHash: buildinfo.Hash()}
	if id, err := install.ID(); err == nil {
		client.InstallID = id
	}
	client.Commit, client.Modified, client.GoVersion = buildinfo.VCS()
	if pk, err := install.PublicKey(); err == nil {
		client.Pubkey = pk
	}

	seed := o.seed
	req := genRequestPelican(o, seed)
	if o.disableThinking {
		req.ThinkingEffort = adapters.ThinkingEffortForModel(model)
	}
	start := time.Now()
	res, err := a.Complete(ctx, req)
	if err != nil {
		return fmt.Errorf("pelican draw failed after %s: %w", time.Since(start).Round(time.Millisecond), err)
	}
	wall := res.TLast.Sub(res.T0)
	if res.T0.IsZero() {
		wall = time.Since(start)
	}
	tokens := res.CompletionTokens
	if tokens == 0 {
		for _, c := range res.Chunks {
			tokens += c.Tokens
		}
	}
	ttft := 0.0
	if !res.TFirst.IsZero() && !res.T0.IsZero() {
		ttft = res.TFirst.Sub(res.T0).Seconds() * 1000
	}
	decodeS := wall.Seconds()
	if !res.TFirst.IsZero() && !res.TLast.IsZero() && res.TLast.After(res.TFirst) {
		decodeS = res.TLast.Sub(res.TFirst).Seconds()
	}
	tps, overall := 0.0, 0.0
	if decodeS > 0 {
		tps = float64(tokens) / decodeS
	}
	if wall.Seconds() > 0 {
		overall = float64(tokens) / wall.Seconds()
	}
	svg := extractSVG(res.Text)
	if res.Draft != nil {
		if eng.Drafting == nil {
			eng.Drafting = &schema.Drafting{}
		}
		eng.Drafting.Counts = res.Draft
	}
	drafting.Settle(&eng)
	valid := svgWellFormed(svg)
	report := pelicanReport{
		SchemaVersion: 1, CreatedAt: time.Now().UTC(), Client: client, Hardware: hw, Engine: eng, Model: model, Prompt: pelicanPrompt,
		Result: pelicanResult{
			WallS: wall.Seconds(), TTFTMS: ttft, PromptTokens: res.PromptTokens, CompletionTokens: tokens,
			ReasoningTokens: res.ReasoningTokens, TokensPerSecond: tps, OverallTPS: overall,
			FinishReason: res.FinishReason, StreamEnded: res.StreamEnded, SVG: svg, SVGBytes: len(svg), ValidSVG: valid,
			ReasoningChars: len(res.Reasoning),
		},
	}
	if o.out != "" {
		b, err := json.MarshalIndent(report, "", "  ")
		if err != nil {
			return err
		}
		if err := os.WriteFile(o.out, b, 0o644); err != nil {
			return fmt.Errorf("writing %s: %w", o.out, err)
		}
	}
	if o.upload {
		uw := w
		if o.jsonOut {
			uw = os.Stderr
		}
		if err := uploadPelican(parent, in, uw, o, report, start); err != nil {
			return err
		}
	}
	if o.jsonOut {
		b, _ := json.MarshalIndent(report, "", "  ")
		fmt.Fprintf(w, "%s\n", b)
		return nil
	}
	fmt.Fprintf(w, "Pelican draw: %.2f s wall · %.0f ms TTFT · %.1f tok/s decode · %.1f tok/s overall\n", wall.Seconds(), ttft, tps, overall)
	fmt.Fprintf(w, "Tokens: %d completion (prompt %d)", tokens, res.PromptTokens)
	if res.ReasoningTokens > 0 || res.Reasoning != "" {
		fmt.Fprintf(w, ", %d reasoning", res.ReasoningTokens)
	}
	fmt.Fprintln(w)
	fmt.Fprintf(w, "SVG: %d bytes, %s\n", len(svg), map[bool]string{true: "valid", false: "not valid"}[valid])
	if !res.StreamEnded {
		fmt.Fprintln(w, "warning: the stream did not end cleanly")
	}
	if o.out != "" {
		fmt.Fprintf(w, "Wrote %s\n", o.out)
	}
	return nil
}

// pelicanRun turns the local report into the submission document. It is deliberately a canary: empty perf,
// concurrency and scenario arrays, mode=pelican, so no ranking or aggregate can consume it.
func pelicanRun(report pelicanReport, o pelicanOpts, started time.Time) *schema.Run {
	return &schema.Run{
		SchemaVersion: schema.SchemaVersion, SuiteVersion: schema.SuiteVersion, Client: report.Client,
		Mode: schema.ModePelican, Profile: schema.ProfilePelican, StartedAt: started.UTC(),
		DurationS: report.Result.WallS, Complete: true, Hardware: report.Hardware, Engine: report.Engine, Model: report.Model,
		Perf: []schema.PerfResult{}, Concurrency: []schema.ConcurrencyResult{}, Scenarios: []schema.ScenarioResult{}, Skips: []schema.Skip{},
		Pelican: &schema.PelicanResult{
			Prompt: report.Prompt, WallS: report.Result.WallS, TTFTMS: report.Result.TTFTMS,
			PromptTokens: report.Result.PromptTokens, CompletionTokens: report.Result.CompletionTokens,
			ReasoningTokens: report.Result.ReasoningTokens, TokensPerSecond: report.Result.TokensPerSecond,
			OverallTokensPerSecond: report.Result.OverallTPS, FinishReason: report.Result.FinishReason,
			StreamEnded: report.Result.StreamEnded, SVG: report.Result.SVG, SVGBytes: report.Result.SVGBytes,
			ValidSVG: report.Result.ValidSVG, ReasoningChars: report.Result.ReasoningChars,
			MaxTokens: o.maxTokens, Seed: o.seed, Temperature: o.temperature, DisableThinking: o.disableThinking,
		},
	}
}

// uploadPelican scrubs, previews, confirms and uploads the canary, like uploadRun does for a run.
func uploadPelican(ctx context.Context, in *bufio.Reader, w io.Writer, o pelicanOpts, report pelicanReport, started time.Time) error {
	server := serverURL(o.server)
	c := &upload.Client{Server: server, Scrub: scrubOptions(o.endpoint)}
	clean, err := c.Prepare(pelicanRun(report, o, started))
	if err != nil {
		return err
	}
	if _, err := upload.Check(clean); err != nil {
		return fmt.Errorf("pelican: %w", err)
	}
	if err := showPreview(w, clean, -1, false); err != nil {
		return err
	}
	if !confirmUpload(in, w, server, o.yes) {
		fmt.Fprintln(w, "Upload cancelled; nothing was sent. To upload without this question, add --yes.")
		return nil
	}
	res, err := c.Upload(ctx, clean, nil)
	if err != nil {
		return fmt.Errorf("uploading pelican: %w", err)
	}
	fmt.Fprintln(w)
	printUploaded(w, res)
	return nil
}

func genRequestPelican(o pelicanOpts, seed int) adapters.GenRequest {
	topK := 1
	if o.temperature > 0 {
		topK = 0 // top_k 1 would keep the draw greedy whatever the temperature
	}
	return adapters.GenRequest{
		Messages:  []adapters.Message{{Role: "user", Content: pelicanPrompt}},
		MaxTokens: o.maxTokens, Temperature: o.temperature, Seed: &seed, TopK: topK, NoCache: true,
		DisableThinking: o.disableThinking,
	}
}

// extractSVG returns the first complete <svg>...</svg> block, tolerating prose and ```svg fences around it.
func extractSVG(s string) string {
	i := strings.Index(s, "<svg")
	if i < 0 {
		return ""
	}
	s = s[i:]
	j := strings.LastIndex(s, "</svg>")
	if j < 0 {
		return ""
	}
	return strings.TrimSpace(s[:j+len("</svg>")])
}

func svgWellFormed(s string) bool {
	if s == "" {
		return false
	}
	d := xml.NewDecoder(strings.NewReader(s))
	saw := false
	for {
		tok, err := d.Token()
		if err == io.EOF {
			break
		}
		if err != nil {
			return false
		}
		if st, ok := tok.(xml.StartElement); ok && strings.EqualFold(st.Name.Local, "svg") {
			saw = true
		}
	}
	return saw
}
