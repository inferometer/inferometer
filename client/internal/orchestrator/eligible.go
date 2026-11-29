package orchestrator

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/inferometer/inferometer/client/internal/manifest"
)

// Model formats.
const (
	FormatGGUF        = "gguf"
	FormatSafetensors = "safetensors"
	FormatEXL         = "exl3"
	FormatUnknown     = ""
)

// DetectFormat inspects the model path: a file starting with the GGUF magic is gguf; a directory with
// *.safetensors is safetensors (or exl2/exl3 when its config declares exllama quantization).
func DetectFormat(path string) (string, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return FormatUnknown, err
	}
	if !fi.IsDir() {
		f, err := os.Open(path)
		if err != nil {
			return FormatUnknown, err
		}
		defer f.Close()
		var m [4]byte
		if _, err := io.ReadFull(f, m[:]); err == nil && string(m[:]) == "GGUF" {
			return FormatGGUF, nil
		}
		return FormatUnknown, nil
	}
	if m, _ := filepath.Glob(filepath.Join(path, "*.safetensors")); len(m) > 0 {
		for _, c := range []string{"quantization_config.json", "config.json"} {
			if b, err := os.ReadFile(filepath.Join(path, c)); err == nil {
				s := strings.ToLower(string(b))
				if strings.Contains(s, `"exl3"`) || strings.Contains(s, `"exl2"`) || strings.Contains(s, "exllama") {
					return FormatEXL, nil
				}
			}
		}
		return FormatSafetensors, nil
	}
	return FormatUnknown, nil
}

func formatMatches(e *manifest.Engine, format string) bool {
	for _, f := range e.Formats {
		f = strings.ToLower(f)
		if f == format || (format == FormatEXL && (f == "exl2" || f == "exl3")) {
			return true
		}
	}
	return false
}

// Eligible reports whether engine e can run a model of the given format on this platform and GPU set.
// vendors are the detected GPU vendors; driver is the lowest NVIDIA driver version (optional, "" = unknown).
func Eligible(e *manifest.Engine, format, platform string, vendors []string, driver string) (bool, string) {
	if !formatMatches(e, format) {
		return false, fmt.Sprintf("does not support %q models", format)
	}
	if len(e.Platforms) > 0 {
		ok := false
		for _, p := range e.Platforms {
			ok = ok || p == platform
		}
		if !ok {
			return false, "not available on " + platform
		}
	}
	if v := e.Requires.GPUVendor; v != "" {
		ok := false
		for _, x := range vendors {
			ok = ok || x == v
		}
		if !ok {
			return false, "needs a " + v + " GPU"
		}
	}
	if md := e.Requires.MinDriver; md != "" && driver != "" && manifest.CompareVersions(driver, md) < 0 {
		return false, "needs driver >= " + md
	}
	return true, ""
}

// Variant is one sweep configuration of an engine.
type Variant struct {
	Label string // "" = baseline
	Args  string
}

// SweepVariants returns the baseline plus one-at-a-time variations from the engine's flag grid.
// Values[0] of an axis is the baseline (its Args are ignored: the launch template already is that
// setting). Axes with When="low_vram" are included only when lowVRAM is true. Engines without a grid
// yield only the baseline.
func SweepVariants(e *manifest.Engine, lowVRAM bool) []Variant {
	out := []Variant{{Label: "baseline"}}
	for _, ax := range e.Grid {
		if ax.When == "low_vram" && !lowVRAM {
			continue
		}
		for i, v := range ax.Values {
			if i > 0 {
				out = append(out, Variant{Label: ax.Name + "=" + v.Label, Args: v.Args})
			}
		}
	}
	return out
}
