package refpack

import (
	"fmt"
	"strings"
)

// Kinds of reference pack.
const (
	KindBase = "base"
	KindFile = "file"
)

// Execution paths chosen by Preflight.
const (
	PathCPU     = "cpu"     // everything in host RAM
	PathGPU     = "gpu"     // transformers device_map="auto" across GPUs, shard-by-shard load
	PathOffload = "offload" // accelerate disk offload (slow)
	PathNone    = "none"    // nothing fits
)

// Resources is what the machine offers. Negative values mean "unknown" and are treated as unlimited,
// with a warning, so that detection failures never block a run (fail soft).
type Resources struct {
	FreeRAMGB  float64
	FreeVRAMGB []float64 // per GPU (CUDA-capable GPUs only)
	FreeDiskGB float64   // in the cache dir
	Cores      int
}

// Need describes the job.
type Need struct {
	Kind         string
	ModelGB      float64 // size of the model file / weight files on disk
	ParamsB      float64 // billions of parameters (base: estimated from weight bytes / 2 when unknown)
	DownloadGB   float64 // bytes still to download (0 for local models)
	Device       string  // "", "auto", "cpu", "cuda", "offload" (user override; ignored for kind=file)
	AllowOffload bool
	Dtype        string // "", "float32" or "bfloat16"; empty keeps the plan's per-path defaults
}

// Plan is the chosen path with human-readable numbers.
type Plan struct {
	Path     string
	Device   string // value passed to refpacks --device ("cpu"|"cuda")
	Dtype    string // "float32" (CPU) or "bfloat16" (GPU path)
	NeedRAM  float64
	NeedVRAM float64
	NeedDisk float64
	Minutes  float64
	Notes    []string
	Refusal  string // set when Path == PathNone
}

// Rough throughput constants used for estimates only.
const (
	cpuFileGBps    = 10.0 // effective memory bandwidth for llama.cpp CPU decoding
	cpuGFLOPS      = 100.0
	gpuTFLOPSEff   = 20.0
	diskOffloadGBs = 2.0
)

// Preflight chooses an execution path. kind=file always uses the CPU (it defines the reference) and needs
// RAM = file size + KV cache + overhead; it is refused when that does not fit.
func Preflight(r Resources, n Need) Plan {
	known := func(x float64) bool { return x >= 0 }
	fits := func(have, need float64) bool { return !known(have) || have >= need }
	var p Plan
	if n.Device != "" && n.Device != "auto" && n.Device != "cpu" && n.Device != "cuda" && n.Device != PathOffload {
		return refuse(Plan{Path: PathNone, Device: n.Device}, fmt.Sprintf("unknown device %q (auto|cpu|cuda|offload)", n.Device))
	}
	if n.Kind == KindFile {
		p = Plan{Path: PathCPU, Device: "cpu", Dtype: "file", NeedRAM: n.ModelGB*1.1 + 1.5,
			NeedDisk: n.DownloadGB + 0.5}
		toks := 24.0 * 128
		p.Minutes = toks / (cpuFileGBps / maxF(n.ModelGB, 0.1)) / 60 * 1.3
		if !fits(r.FreeRAMGB, p.NeedRAM) {
			return refuse(p, fmt.Sprintf("needs about %.1f GB of free RAM for the llama.cpp CPU reference but %.1f GB is free (file packs always run on CPU)", p.NeedRAM, r.FreeRAMGB))
		}
		return finishDisk(r, p)
	}
	params := n.ParamsB
	if params <= 0 {
		params = n.ModelGB / 2
	}
	// fp32 needs 4 bytes/param (+10% activations), bf16 2 bytes/param. An explicit dtype is applied to
	// every path before fitting is decided, so a forced bf16 CPU run cannot clear a cuda/disk refusal and
	// an explicit fp32 is not silently replaced by the GPU's default bf16 plan.
	fp32GB, bf16GB := params*4*1.1+2, params*2*1.15+2
	cpuRAM, cpuDtype := fp32GB, "float32"
	gpuVRAM, gpuDtype := bf16GB, "bfloat16"
	switch n.Dtype {
	case "", "float32":
		if n.Dtype == "float32" {
			gpuVRAM, gpuDtype = fp32GB, "float32"
		}
	case "bfloat16":
		cpuRAM, cpuDtype = bf16GB, "bfloat16"
	}
	cpuP := Plan{Path: PathCPU, Device: "cpu", Dtype: cpuDtype, NeedRAM: cpuRAM, NeedDisk: n.DownloadGB + 0.5,
		Minutes: 128 * (24 * 2 * params * 1e9 / (cpuGFLOPS * 1e9)) / 60}
	totalV, maxV := 0.0, 0.0
	for _, v := range r.FreeVRAMGB {
		totalV += v
		maxV = maxF(maxV, v)
	}
	gpuP := Plan{Path: PathGPU, Device: "cuda", Dtype: gpuDtype, NeedVRAM: gpuVRAM, NeedRAM: minF(4, gpuVRAM/4) + 1,
		NeedDisk: n.DownloadGB + 0.5, Minutes: maxF(3, 128*(24*2*params*1e9/(gpuTFLOPSEff*1e12))/60*3)}
	gpuP.Notes = append(gpuP.Notes, "transformers device_map=\"auto\" across GPUs, safetensors loaded shard by shard (low_cpu_mem_usage); "+gpuDtype+" compute; recorded in the pack as device=cuda. Still valid for consensus (tolerance covers CPU/GPU numeric differences).")
	// Offload defaults to fp32, the reference path. bf16 halves the folder and the bytes streamed per pass,
	// but different CPUs disagree on greedy tokens (Inkling: top-1 0.56 between two bf16 builds), so a bf16
	// pack cannot reach consensus. --dtype bfloat16 stays available for a quick local look.
	offGB, offDtype := fp32GB, "float32"
	if n.Dtype == "bfloat16" {
		offGB, offDtype = bf16GB, "bfloat16"
	}
	offP := Plan{Path: PathOffload, Device: "cpu", Dtype: offDtype, NeedRAM: 8, NeedDisk: n.DownloadGB + offGB + 0.5,
		Minutes: 128 * (n.ModelGB / diskOffloadGBs) * 2 / 60}
	offP.Notes = append(offP.Notes, "disk offload (accelerate) is very slow: every forward pass streams the weights from disk; "+offDtype+" weights in the offload folder")
	cpuOK := fits(r.FreeRAMGB, cpuP.NeedRAM)
	gpuOK := len(r.FreeVRAMGB) > 0 && totalV >= gpuP.NeedVRAM && fits(r.FreeRAMGB, gpuP.NeedRAM)
	// `--device offload` is an explicit request, so it does not require --allow-offload as well.
	offAllowed := n.AllowOffload || n.Device == PathOffload
	offOK := offAllowed && fits(r.FreeRAMGB, offP.NeedRAM)
	switch n.Device {
	case "cpu":
		switch {
		case cpuOK:
			p = cpuP
		case offOK:
			p = offP
		default:
			return refuse(cpuP, fmt.Sprintf("--device cpu: needs %.1f GB free RAM (fp32), %.1f GB free", cpuP.NeedRAM, r.FreeRAMGB))
		}
	case "cuda":
		if !gpuOK {
			return refuse(gpuP, fmt.Sprintf("--device cuda: needs %.1f GB of VRAM across GPUs (bf16) and %.1f GB of RAM; have %.1f GB VRAM over %d GPU(s), %.1f GB RAM", gpuP.NeedVRAM, gpuP.NeedRAM, totalV, len(r.FreeVRAMGB), r.FreeRAMGB))
		}
		p = gpuP
	case PathOffload: // explicit request: skip the CPU/GPU fit checks entirely
		if !fits(r.FreeRAMGB, offP.NeedRAM) {
			return refuse(offP, fmt.Sprintf("--device offload: needs %.1f GB of RAM for the accelerate loader but %.1f GB is free", offP.NeedRAM, r.FreeRAMGB))
		}
		p = offP
	default: // auto: CPU when RAM fits (reference-quality fp32), GPU when RAM is small, then offload
		switch {
		case cpuOK:
			p = cpuP
		case gpuOK:
			p = gpuP
			p.Notes = append(p.Notes, fmt.Sprintf("not enough free RAM for fp32 on CPU (%.1f GB needed, %.1f free)", cpuP.NeedRAM, r.FreeRAMGB))
		case offOK:
			p = offP
		default:
			msg := fmt.Sprintf("%.1f B parameters need about %.0f GB RAM (fp32 CPU) or %.0f GB VRAM (bf16 GPU); this machine has %.1f GB free RAM and %.1f GB VRAM", params, cpuP.NeedRAM, gpuP.NeedVRAM, r.FreeRAMGB, totalV)
			if !n.AllowOffload {
				msg += "; disk offload is possible but slow, re-run with --allow-offload"
			}
			return refuse(cpuP, msg)
		}
	}
	return finishDisk(r, p)
}

func finishDisk(r Resources, p Plan) Plan {
	if r.FreeDiskGB >= 0 && r.FreeDiskGB < p.NeedDisk {
		return refuse(p, fmt.Sprintf("needs about %.1f GB of free disk in the cache directory but %.1f GB is free", p.NeedDisk, r.FreeDiskGB))
	}
	return p
}

func refuse(p Plan, why string) Plan {
	p.Path, p.Refusal = PathNone, why
	return p
}

// Describe renders the plan for the up-front confirmation.
func (p Plan) Describe() string {
	var b strings.Builder
	if p.Path == PathNone {
		fmt.Fprintf(&b, "Cannot build here: %s\n", p.Refusal)
		return b.String()
	}
	fmt.Fprintf(&b, "Plan: %s path (device %s, %s)\n", p.Path, p.Device, p.Dtype)
	fmt.Fprintf(&b, "  estimated time : %s (rough)\n", fmtMinutes(p.Minutes))
	if p.NeedVRAM > 0 {
		fmt.Fprintf(&b, "  VRAM           : ~%.0f GB across GPUs\n", p.NeedVRAM)
	}
	fmt.Fprintf(&b, "  RAM            : ~%.1f GB\n  disk           : ~%.1f GB\n", p.NeedRAM, p.NeedDisk)
	for _, n := range p.Notes {
		fmt.Fprintf(&b, "  note           : %s\n", n)
	}
	return b.String()
}

func fmtMinutes(m float64) string {
	switch {
	case m < 1:
		return "under a minute"
	case m < 120:
		return fmt.Sprintf("~%.0f min", m)
	}
	return fmt.Sprintf("~%.1f h", m/60)
}

func maxF(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}
func minF(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}
