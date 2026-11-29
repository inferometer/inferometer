package microbench

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/schema"
)

// GPU runs the ibgpu helper (on PATH, or next to the running executable) and returns its measurements.
// It returns (nil, nil) when the helper is not installed, and (nil, err) when it fails or prints bad JSON.
// The runner's timeout applies; use an execx.Real with a longer Timeout than the 3 s probe default.
func GPU(ctx context.Context, r execx.Runner) (*schema.Microbench, error) {
	bin := findIBGPU(r)
	if bin == "" {
		return nil, nil
	}
	out, err := r.Run(ctx, bin)
	if err != nil {
		return nil, fmt.Errorf("ibgpu: %w", err)
	}
	return parseIBGPU(out)
}

func findIBGPU(r execx.Runner) string {
	return findIBGPUWith(r, os.Executable)
}

// findIBGPUWith is findIBGPU with the executable lookup injected for tests.
func findIBGPUWith(r execx.Runner, executable func() (string, error)) string {
	if p, err := r.LookPath("ibgpu"); err == nil {
		return p
	}
	exe, err := executable()
	if err != nil {
		return ""
	}
	return findSibling(filepath.Dir(exe))
}

// findSibling returns dir/ibgpu (ibgpu.exe on Windows) when it is a regular file. Release archives put the
// helper there, next to inferometer; a missing or non-file entry means the GPU fields stay unmeasured.
func findSibling(dir string) string {
	name := "ibgpu"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	p := filepath.Join(dir, name)
	if st, err := os.Stat(p); err == nil && !st.IsDir() {
		return p
	}
	return ""
}

type ibgpuOut struct {
	VRAMRead *float64 `json:"vram_read_gbs"`
	VRAMCopy *float64 `json:"vram_copy_gbs"`
	H2D      *float64 `json:"h2d_gbs"`
	D2H      *float64 `json:"d2h_gbs"`
	FP16     *float64 `json:"fp16_tflops"`
	Tool     string   `json:"tool"`
}

func parseIBGPU(b []byte) (*schema.Microbench, error) {
	var o ibgpuOut
	if err := json.Unmarshal(b, &o); err != nil {
		return nil, fmt.Errorf("ibgpu output: %w", err)
	}
	if o.VRAMRead == nil && o.VRAMCopy == nil && o.H2D == nil && o.D2H == nil && o.FP16 == nil {
		return nil, fmt.Errorf("ibgpu output has no measurements")
	}
	return &schema.Microbench{VRAMReadGBs: o.VRAMRead, VRAMCopyGBs: o.VRAMCopy, H2DGBs: o.H2D, D2HGBs: o.D2H,
		FP16TFLOPS: o.FP16, Tool: o.Tool, GPUMicroSource: "ibgpu"}, nil
}

// Merge copies the non-nil measurement fields of src into dst.
func Merge(dst, src *schema.Microbench) {
	if dst == nil || src == nil {
		return
	}
	cp := func(d **float64, s *float64) {
		if s != nil {
			*d = s
		}
	}
	cp(&dst.RAMReadGBs, src.RAMReadGBs)
	cp(&dst.RAMWriteGBs, src.RAMWriteGBs)
	cp(&dst.RAMCopyGBs, src.RAMCopyGBs)
	cp(&dst.RAMLatencyNs, src.RAMLatencyNs)
	cp(&dst.VRAMReadGBs, src.VRAMReadGBs)
	cp(&dst.VRAMCopyGBs, src.VRAMCopyGBs)
	cp(&dst.H2DGBs, src.H2DGBs)
	cp(&dst.D2HGBs, src.D2HGBs)
	cp(&dst.FP16TFLOPS, src.FP16TFLOPS)
	if src.Tool != "" {
		dst.Tool = src.Tool
	}
	if src.GPUMicroSource != "" {
		dst.GPUMicroSource = src.GPUMicroSource
	}
}
