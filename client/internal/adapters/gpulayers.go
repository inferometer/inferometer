package adapters

import (
	"encoding/json"
	"strconv"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

// GPULayersFrac derives the fraction of a model's weights resident in GPU memory (0..1) from what an engine
// exposes, or returns nil when it cannot be known without guessing. It is called after a run, when the engine
// name and backend are final, so it must not read or write adapter state.
//
// The rules per engine family (docs/BENCHMARK_SPEC §2.2, §9):
//   - Ollama: measured in Probe as /api/ps size_vram/size, so this function leaves its value alone (it is only
//     called when EngineInfo.GPULayersFrac is nil).
//   - llama.cpp, ik_llama.cpp, llamafile, koboldcpp: the launch -ngl value divided by the GGUF block_count.
//     -1/999/all mean every layer; block_count unknown means nil.
//   - vLLM, SGLang, TGI: 1.0 unless the launch offloads some weights to the CPU (--cpu-offload-gb), in which
//     case 1 - offload_gb/weight_gb; nil when the weight size is unknown.
//   - LM Studio: --gpu off|max|ratio maps directly to 0|1|ratio.
//   - TabbyAPI/ExLlamaV2, Strata/PolyStrata, MLX, and any other engine: nil (never estimated).
//
// flags and extra are the normalized launch flags (EngineInfo.Flags / FlagsExtra); gguf is the model header.
func GPULayersFrac(engine, backend string, flags, extra map[string]any, gguf *schema.GGUFInfo) *float64 {
	e := strings.ToLower(strings.TrimSpace(engine))
	if strings.ToLower(strings.TrimSpace(backend)) == "cpu" {
		return nil // CPU-only decode: the fraction is not "unknown", it is deliberately not estimated
	}
	switch e {
	case "llama.cpp", "llama-cpp", "llamacpp", "ik_llama.cpp", "ik-llamacpp", "llamafile", "koboldcpp":
		if b, ok := flags["use_cpu"].(bool); ok && b {
			return nil
		}
		if strings.EqualFold(str(flags, "gpu_backend"), "disabled") { // llamafile --gpu disabled
			return nil
		}
		return llamaGPULayersFrac(flags, gguf)
	case "vllm", "sglang", "tgi":
		return serverGPULayersFrac(flags, extra, gguf)
	case "lmstudio", "lm studio":
		return lmStudioGPULayersFrac(flags)
	default:
		return nil
	}
}

// llamaGPULayersFrac reads the llama.cpp-family -ngl value and divides it by the model's layer count.
func llamaGPULayersFrac(flags map[string]any, gguf *schema.GGUFInfo) *float64 {
	v, ok := firstFlag(flags, "gpu_layers", "n_gpu_layers", "ngl", "gpulayers")
	if !ok {
		return nil
	}
	if s, ok := v.(string); ok && strings.EqualFold(strings.TrimSpace(s), "all") {
		return fptr(1)
	}
	n, ok := flagNumber(v)
	if !ok {
		return nil
	}
	// llama.cpp treats a negative layer count as "all layers"; 999 is the customary shorthand.
	if n < 0 || n >= 999 {
		return fptr(1)
	}
	if n == 0 {
		return fptr(0)
	}
	if gguf == nil || gguf.BlockCount <= 0 {
		return nil // do not guess the layer count
	}
	return fptr(clamp01(n / float64(gguf.BlockCount)))
}

// serverGPULayersFrac covers vLLM/SGLang/TGI, which keep the whole model on the GPU unless launched with a
// CPU-offload budget.
func serverGPULayersFrac(flags, extra map[string]any, gguf *schema.GGUFInfo) *float64 {
	offload, ok := flagNum(flags, "cpu_offload_gb")
	if !ok {
		offload, ok = flagNum(extra, "cpu-offload-gb", "cpu_offload_gb")
	}
	if !ok || offload <= 0 {
		return fptr(1)
	}
	if gguf == nil || gguf.WeightBytes <= 0 {
		return nil // offloaded weights, but no model size to divide by
	}
	return fptr(clamp01(1 - offload/(float64(gguf.WeightBytes)/1e9)))
}

// lmStudioGPULayersFrac maps LM Studio's --gpu off|max|ratio (recorded as a string) to a fraction.
func lmStudioGPULayersFrac(flags map[string]any) *float64 {
	v, ok := firstFlag(flags, "gpu_layers")
	if !ok {
		return nil
	}
	if s, ok := v.(string); ok {
		switch strings.ToLower(strings.TrimSpace(s)) {
		case "off":
			return fptr(0)
		case "max":
			return fptr(1)
		}
	}
	n, ok := flagNumber(v)
	if !ok || n < 0 || n > 1 {
		return nil
	}
	return fptr(n)
}

func fptr(v float64) *float64 { return &v }

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// firstFlag returns the first present, non-nil value among keys.
func firstFlag(m map[string]any, keys ...string) (any, bool) {
	for _, k := range keys {
		if v, ok := m[k]; ok && v != nil {
			return v, true
		}
	}
	return nil, false
}

func flagNum(m map[string]any, keys ...string) (float64, bool) {
	v, ok := firstFlag(m, keys...)
	if !ok {
		return 0, false
	}
	return flagNumber(v)
}

// flagNumber converts the numeric shapes a flag can take after parsing (int in-process, float64 after a JSON
// round trip) plus decimal strings.
func flagNumber(v any) (float64, bool) {
	switch x := v.(type) {
	case int:
		return float64(x), true
	case int32:
		return float64(x), true
	case int64:
		return float64(x), true
	case uint:
		return float64(x), true
	case uint64:
		return float64(x), true
	case float32:
		return float64(x), true
	case float64:
		return x, true
	case json.Number:
		n, err := x.Float64()
		return n, err == nil
	case string:
		n, err := strconv.ParseFloat(strings.TrimSpace(x), 64)
		return n, err == nil
	}
	return 0, false
}
