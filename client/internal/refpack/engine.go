package refpack

import (
	"context"
	"fmt"
	"io"
	"runtime"
	"strings"

	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/client/internal/orchestrator"
	"github.com/inferometer/inferometer/schema"
)

// ReferenceEngineID is the manifest entry that pins the llama.cpp CPU build used for file packs.
const ReferenceEngineID = "llamacpp-cpu-reference"

// ReferenceArgs are appended to the manifest launch template: CPU only, f32 KV cache, no flash attention,
// a single slot, fixed seed. (llama.cpp CPU already accumulates in FP32; f32 KV avoids an f16 rounding step.)
func ReferenceArgs(threads int) string {
	if threads < 1 {
		threads = 1
	}
	return fmt.Sprintf("-ngl 0 --threads %d --parallel 1 --seed 1234 --temp 0 -ctk f32 -ctv f32 -fa off --no-warmup", threads)
}

// FindEngine returns the reference engine entry of m.
func FindEngine(m *manifest.Manifest) (*manifest.Engine, error) {
	for i := range m.Engines {
		if m.Engines[i].ID == ReferenceEngineID {
			return &m.Engines[i], nil
		}
	}
	return nil, fmt.Errorf("manifest has no %q engine entry (needed to build file packs)", ReferenceEngineID)
}

// ProvenanceFrom builds the provenance block from the probed hardware (no paths or hostnames).
func ProvenanceFrom(hw schema.Hardware, threads int, clientVersion, device string) Provenance {
	p := Provenance{CPUModel: hw.CPU.Model, ISA: hw.CPU.ISA, Threads: threads, OS: runtime.GOOS, Arch: runtime.GOARCH,
		ClientVersion: clientVersion, Device: device}
	if device == "cuda" {
		for _, g := range hw.GPUs {
			if g.Vendor == "nvidia" {
				p.GPUs = append(p.GPUs, g.Name)
			}
		}
	}
	return p
}

// BuildFileViaEngine installs and launches the pinned llama.cpp CPU engine on the GGUF at sess.Model and
// builds the file pack through its /completion endpoint.
func BuildFileViaEngine(ctx context.Context, sess *orchestrator.Session, e *manifest.Engine, o FileOptions, log io.Writer) (*FilePack, error) {
	var pack *FilePack
	o.EngineVer = e.Install.Pin
	fail, err := sess.Run(ctx, e, orchestrator.Variant{Label: "reference", Args: ReferenceArgs(o.Prov.Threads)},
		func(ctx context.Context, l orchestrator.Launched) error {
			o.Complete = HTTPCompleter(l.Endpoint, nil)
			if log != nil {
				o.Log = func(s string) { fmt.Fprintln(log, "  "+s) }
			}
			var err error
			pack, err = BuildFilePack(ctx, o)
			return err
		})
	if err != nil {
		return nil, err
	}
	if fail != nil {
		return nil, fmt.Errorf("reference engine failed (%s): %s", fail.Class, strings.TrimSpace(tailStr(fail.LogTail, 600)))
	}
	if pack == nil {
		return nil, fmt.Errorf("reference engine produced no pack")
	}
	return pack, nil
}

func tailStr(s string, n int) string {
	if len(s) > n {
		return s[len(s)-n:]
	}
	return s
}
