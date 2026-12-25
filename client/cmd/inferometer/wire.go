package main

// wire.go connects the run command's pluggable hooks to the concrete packages.

import (
	"context"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/client/internal/hwinfo"
	"github.com/inferometer/inferometer/client/internal/phases"
	"github.com/inferometer/inferometer/client/internal/procinfo"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/client/internal/telemetry"
	"github.com/inferometer/inferometer/data"
	"github.com/inferometer/inferometer/data/flags"
	"github.com/inferometer/inferometer/schema"
)

// lastHardware lets telemetry map GPU vendors to indices.
var lastHardware schema.Hardware

func init() {
	detectAdapter = func(ctx context.Context, endpoint, model, want string) (adapters.Adapter, error) {
		hc := engineHTTPClient(endpoint)
		if f, ok := adapterFactory(want); ok {
			return f(strings.TrimRight(endpoint, "/"), model, hc), nil
		}
		a, scores := adapters.DetectBest(ctx, strings.TrimRight(endpoint, "/"), hc)
		if a == nil {
			return nil, fmt.Errorf("no engine detected at %s (scores: %s)", endpoint, fmtScores(scores))
		}
		if model != "" {
			if f, ok := adapters.Get(a.Name()); ok {
				a = f(strings.TrimRight(endpoint, "/"), model, hc)
			}
		}
		return a, nil
	}
	hardwareProbe = func(ctx context.Context) schema.Hardware {
		hw := hwinfo.Detect(ctx, execx.Real{}, os.DirFS("/"))
		lastHardware = hw
		return hw
	}
	pcieRefresh = func(ctx context.Context, hw *schema.Hardware) {
		hwinfo.RefreshPCIe(ctx, execx.Real{}, os.DirFS("/"), hw)
	}
	newTelemetry = func(ctx context.Context) (runner.TelemetrySampler, func() *schema.TelemetrySummary) {
		vendors := make([]string, len(lastHardware.GPUs))
		pciIDs := make([]string, len(lastHardware.GPUs))
		vram := make([]float64, len(lastHardware.GPUs))
		names := make([]string, len(lastHardware.GPUs))
		for i, g := range lastHardware.GPUs {
			vendors[i], pciIDs[i], vram[i], names[i] = g.Vendor, g.PCIID, g.VRAMGB, g.Name
		}
		s := telemetry.New(telemetry.Config{GPUVendors: vendors, GPUPCIIDs: pciIDs, GPUVRAMGB: vram, GPUNames: names, Interval: 250 * time.Millisecond, PID: int(enginePID)})
		if err := s.Start(ctx); err != nil {
			fmt.Fprintf(os.Stderr, "warning: telemetry disabled: %v\n", err)
			return nil, func() *schema.TelemetrySummary { return nil }
		}
		var samples []telemetry.Sample
		telemetrySamples = func() []telemetry.Sample { return samples }
		return s, func() *schema.TelemetrySummary {
			var sum schema.TelemetrySummary
			samples, sum = s.Stop()
			return &sum
		}
	}
	extraPhases = phases.All
}

func fmtScores(m map[string]int) string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, fmt.Sprintf("%s=%d", k, m[k]))
	}
	return strings.Join(parts, " ")
}

// parseEngineFlags normalizes a launch command with the data catalog's flag map,
// falling back to the adapter's own parser.
func parseEngineFlags(a adapters.Adapter, name, cmd string) (map[string]any, map[string]any) {
	id := strings.ReplaceAll(strings.ToLower(name), ".", "")
	if spec, err := flags.SpecFor(id); err == nil {
		return flags.Normalize(cmd, spec)
	}
	return a.ParseFlags(cmd)
}

// authTransport adds a bearer API key (run --engine-api-key, INFEROMETER_ENGINE_API_KEY or its older
// alias INFEROMETER_API_KEY) to requests to the engine's own address. A redirect to another host does not get the key.
type authTransport struct {
	key  string
	to   *url.URL // the endpoint
	base http.RoundTripper
}

func (t authTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.Header.Get("Authorization") == "" && t.sameHost(r.URL) {
		r = r.Clone(r.Context())
		r.Header.Set("Authorization", "Bearer "+t.key)
	}
	return t.base.RoundTrip(r)
}

// sameHost reports whether u is on the endpoint's host and port, and not on plain HTTP when the endpoint uses HTTPS.
func (t authTransport) sameHost(u *url.URL) bool {
	return t.to != nil && strings.EqualFold(u.Host, t.to.Host) && (u.Scheme == t.to.Scheme || u.Scheme == "https")
}

var apiKey string

// engineAPIKeyEnv reads the engine endpoint key: INFEROMETER_ENGINE_API_KEY, then the older
// INFEROMETER_API_KEY alias.
func engineAPIKeyEnv() string {
	if v := strings.TrimSpace(os.Getenv("INFEROMETER_ENGINE_API_KEY")); v != "" {
		return v
	}
	return strings.TrimSpace(os.Getenv("INFEROMETER_API_KEY"))
}

func init() {
	// --api-key was a global flag before it became `run --engine-api-key`; keep it working for one release.
	rootCmd.PersistentFlags().StringVar(&apiKey, "api-key", "",
		"bearer API key for the engine endpoint (deprecated alias)")
	_ = rootCmd.PersistentFlags().MarkDeprecated("api-key", "use run --engine-api-key")
	_ = rootCmd.PersistentFlags().MarkHidden("api-key")
	rootCmd.SilenceUsage = true // runtime errors should not dump usage
}

// engineHTTPClient is the client for the engine at endpoint; the API key goes nowhere else.
func engineHTTPClient(endpoint string) *http.Client {
	if apiKey == "" {
		apiKey = engineAPIKeyEnv()
	}
	if apiKey == "" {
		return &http.Client{}
	}
	u, err := url.Parse(strings.TrimSpace(endpoint))
	if err != nil {
		u = nil
	}
	return &http.Client{Transport: authTransport{key: apiKey, to: u, base: http.DefaultTransport}}
}

// upstreamRepo returns the catalog repo URL for an engine name (e.g. "llama.cpp" -> ggml-org/llama.cpp).
func upstreamRepo(engine string) string {
	cat, err := data.Load()
	if err != nil {
		return ""
	}
	id := strings.ReplaceAll(strings.ToLower(engine), ".", "")
	for _, e := range cat.Engines {
		if e.ID == id || strings.EqualFold(e.Engine, engine) || strings.EqualFold(e.Name, engine) {
			return e.RepoURL
		}
	}
	return ""
}

// enginePID is the local engine process (0 if unknown), set by run for telemetry RSS/CPU. Compare mode
// knows it from the process it launched; a plain run learns it only with the user's permission.
var enginePID int32

// engineRoots are the engine processes whose compute work is not "other GPU work". They are set when
// process inspection identifies an externally managed engine; a launched engine needs only enginePID.
var engineRoots []int32

// gpuWorkCheck counts other compute processes on the GPUs (BENCHMARK_SPEC §2.1). Only counts are recorded.
func gpuWorkCheck(ctx context.Context, hw *schema.Hardware, when string) {
	gpuWorkCheckWith(ctx, execx.Real{Timeout: 3 * time.Second}, runtime.GOOS, hw, when)
}

// gpuWorkCheckWith is gpuWorkCheck with the command runner and OS injected (tests).
func gpuWorkCheckWith(ctx context.Context, r execx.Runner, goos string, hw *schema.Hardware, when string) {
	hwinfo.CheckOtherGPUWork(ctx, r, goos, hw, engineOwnPID(), when)
}

// engineOwnPID identifies the engine's own process for the other-GPU-work check. The PID of an engine the
// client launched is enough to exclude it (no process inspection needed, on every OS). --inspect-process
// remains for an externally managed engine, where the listener and its workers are the roots.
func engineOwnPID() hwinfo.OwnPIDFunc {
	roots := engineRoots
	if len(roots) == 0 && enginePID > 0 {
		roots = []int32{enginePID}
	}
	if len(roots) == 0 {
		return nil
	}
	return hwinfo.OwnPIDFunc(procinfo.OwnFunc(roots...))
}

// processPatterns returns engine id -> process_match regexes from the data catalog.
func processPatterns() map[string][]string {
	cat, err := data.Load()
	if err != nil {
		return nil
	}
	out := map[string][]string{}
	for _, e := range cat.Engines {
		if len(e.ProcessMatch) > 0 {
			out[e.ID] = e.ProcessMatch
		}
	}
	return out
}
