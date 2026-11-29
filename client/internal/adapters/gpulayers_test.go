package adapters

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"testing"

	"github.com/inferometer/inferometer/schema"
)

func ginfo(blocks int, weightBytes int64) *schema.GGUFInfo {
	return &schema.GGUFInfo{Architecture: "llama", BlockCount: blocks, WeightBytes: weightBytes}
}

func f64(v float64) *float64 { return &v }

// TestGPULayersFrac is the per-adapter rule table. Every case states what the engine exposes, and nil means
// "unknown, do not guess" — never 0 (which means nothing on the GPU).
func TestGPULayersFrac(t *testing.T) {
	tests := []struct {
		name    string
		engine  string
		backend string
		flags   map[string]any
		extra   map[string]any
		gguf    *schema.GGUFInfo
		want    *float64
	}{
		// llama.cpp family: -ngl / --n-gpu-layers / --gpulayers divided by block_count.
		{"llama.cpp 20 of 40", "llama.cpp", "cuda", map[string]any{"gpu_layers": 20}, nil, ginfo(40, 0), f64(0.5)},
		{"llama.cpp 999 is all", "llama.cpp", "cuda", map[string]any{"gpu_layers": 999}, nil, ginfo(40, 0), f64(1)},
		{"llama.cpp -1 is all", "llama.cpp", "cuda", map[string]any{"gpu_layers": -1}, nil, ginfo(40, 0), f64(1)},
		{"llama.cpp all string", "llama.cpp", "cuda", map[string]any{"gpu_layers": "all"}, nil, ginfo(40, 0), f64(1)},
		{"llama.cpp 0 is none", "llama.cpp", "cuda", map[string]any{"gpu_layers": 0}, nil, ginfo(40, 0), f64(0)},
		{"llama.cpp over block count clamps", "llama.cpp", "cuda", map[string]any{"gpu_layers": 80}, nil, ginfo(40, 0), f64(1)},
		{"llama.cpp unknown blocks", "llama.cpp", "cuda", map[string]any{"gpu_layers": 20}, nil, nil, nil},
		{"llama.cpp zero blocks", "llama.cpp", "cuda", map[string]any{"gpu_layers": 20}, nil, ginfo(0, 0), nil},
		{"llama.cpp no flag", "llama.cpp", "cuda", nil, nil, ginfo(40, 0), nil},
		{"llama.cpp cpu build", "llama.cpp", "cpu", map[string]any{"gpu_layers": 20}, nil, ginfo(40, 0), nil},
		{"ik_llama.cpp 10 of 40", "ik_llama.cpp", "cuda", map[string]any{"gpu_layers": 10}, nil, ginfo(40, 0), f64(0.25)},
		{"llamafile 30 of 40", "llamafile", "rocm", map[string]any{"gpu_layers": 30}, nil, ginfo(40, 0), f64(0.75)},
		{"llamafile --gpu disabled", "llamafile", "cuda", map[string]any{"gpu_layers": 30, "gpu_backend": "disabled"}, nil, ginfo(40, 0), nil},
		{"koboldcpp --gpulayers 10", "koboldcpp", "vulkan", map[string]any{"gpu_layers": 10}, nil, ginfo(40, 0), f64(0.25)},
		{"koboldcpp --usecpu", "koboldcpp", "", map[string]any{"gpu_layers": 10, "use_cpu": true}, nil, ginfo(40, 0), nil},

		// vLLM / SGLang / TGI: fully resident unless a CPU offload budget is set.
		{"vllm full", "vllm", "cuda", nil, nil, nil, f64(1)},
		{"vllm cpu backend", "vllm", "cpu", nil, nil, nil, nil},
		{"vllm offload with weight", "vllm", "cuda", map[string]any{"cpu_offload_gb": 5.0}, nil, ginfo(0, 20e9), f64(0.75)},
		{"vllm offload without weight", "vllm", "cuda", map[string]any{"cpu_offload_gb": 5.0}, nil, nil, nil},
		{"vllm zero offload", "vllm", "cuda", map[string]any{"cpu_offload_gb": 0.0}, nil, nil, f64(1)},
		{"sglang full", "sglang", "cuda", nil, nil, nil, f64(1)},
		{"sglang cpu backend", "sglang", "cpu", nil, nil, nil, nil},
		{"tgi full", "tgi", "rocm", nil, nil, nil, f64(1)},
		{"tgi offload in extras", "tgi", "cuda", nil, map[string]any{"cpu-offload-gb": 2.5}, ginfo(0, 10e9), f64(0.75)},

		// LM Studio: --gpu off|max|ratio.
		{"lmstudio off", "lmstudio", "cuda", map[string]any{"gpu_layers": "off"}, nil, nil, f64(0)},
		{"lmstudio max", "lmstudio", "cuda", map[string]any{"gpu_layers": "max"}, nil, nil, f64(1)},
		{"lmstudio ratio", "lmstudio", "metal", map[string]any{"gpu_layers": "0.6"}, nil, nil, f64(0.6)},
		{"lmstudio no flag", "lmstudio", "cuda", nil, nil, nil, nil},
		{"lmstudio out of range", "lmstudio", "cuda", map[string]any{"gpu_layers": "1.5"}, nil, nil, nil},

		// Everything else stays null: no estimate from parameters or VRAM.
		{"tabbyapi", "tabbyapi", "cuda", map[string]any{"gpu_layers": 99}, nil, nil, nil},
		{"strata", "strata", "cuda", nil, nil, nil, nil},
		{"polystrata", "polystrata", "cuda", nil, nil, nil, nil},
		{"mlx", "mlx-lm", "metal", nil, nil, nil, nil},
		{"unknown engine", "", "", nil, nil, nil, nil},
		{"cpu backend wins", "llama.cpp", "cpu", map[string]any{"gpu_layers": 999}, nil, ginfo(40, 0), nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := GPULayersFrac(tc.engine, tc.backend, tc.flags, tc.extra, tc.gguf)
			switch {
			case tc.want == nil && got != nil:
				t.Fatalf("got %v, want nil", *got)
			case tc.want != nil && got == nil:
				t.Fatalf("got nil, want %v", *tc.want)
			case tc.want != nil && *got != *tc.want:
				t.Fatalf("got %v, want %v", *got, *tc.want)
			}
		})
	}
}

// TestOllamaGPULayersFrac checks the measured /api/ps rule (size_vram/size) and the block_count carried in
// /api/show model_info.
func TestOllamaGPULayersFrac(t *testing.T) {
	tests := []struct {
		name     string
		size     float64
		sizeVRAM float64
		want     *float64
	}{
		{"fully resident", 6.5e9, 6.5e9, f64(1)},
		{"half resident", 6.5e9, 3.25e9, f64(0.5)},
		{"cpu only", 6.5e9, 0, f64(0)},
		{"vram larger than model clamps", 6.5e9, 7e9, f64(1)},
		{"size missing", 0, 0, nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ps := map[string]any{"models": []any{map[string]any{
				"name": "qwen3:8b", "model": "qwen3:8b", "size": tc.size, "size_vram": tc.sizeVRAM,
			}}}
			b, _ := json.Marshal(ps)
			f := fake(t, map[string]http.HandlerFunc{
				"/api/version": fx(t, "ollama/version.json", "application/json"),
				"/api/tags":    fx(t, "ollama/tags.json", "application/json"),
				"/api/show":    fx(t, "ollama/show.json", "application/json"),
				"/api/ps": func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.WriteString(w, string(b))
				},
			})
			ei, mi, err := mkAd(t, "ollama", f.URL, "").Probe(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			switch {
			case tc.want == nil && ei.GPULayersFrac != nil:
				t.Fatalf("got %v, want nil", *ei.GPULayersFrac)
			case tc.want != nil && ei.GPULayersFrac == nil:
				t.Fatalf("got nil, want %v", *tc.want)
			case tc.want != nil && *ei.GPULayersFrac != *tc.want:
				t.Fatalf("got %v, want %v", *ei.GPULayersFrac, *tc.want)
			}
			if mi.Evidence.GGUF == nil || mi.Evidence.GGUF.BlockCount != 36 {
				t.Fatalf("gguf block_count = %+v, want 36", mi.Evidence.GGUF)
			}
		})
	}
}
