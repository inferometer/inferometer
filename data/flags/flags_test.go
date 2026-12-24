package flags

import (
	"reflect"
	"testing"
)

func TestRawArgsKeepPaths(t *testing.T) {
	spec, err := SpecFor("llamacpp")
	if err != nil {
		t.Fatal(err)
	}
	got := RawArgs(`CUDA_VISIBLE_DEVICES=0 llama-server -m "/home/bob/my models/x.gguf" --mmproj=/m/p.gguf -ngl 9 --ple /m/t.gguf --jinja`, spec)
	want := []RawArg{{"model_file", "-m", "/home/bob/my models/x.gguf"}, {"mmproj", "--mmproj", "/m/p.gguf"}, {"gpu_layers", "-ngl", "9"}, {"", "--ple", "/m/t.gguf"}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v", got)
	}
}

func TestNormalize(t *testing.T) {
	tests := []struct {
		name, engine, cmd string
		flags, extra      map[string]any
	}{
		{
			name: "llama-server long and short mix", engine: "llamacpp",
			cmd: `./build/bin/llama-server -m /home/bob/models/Qwen3-30B-A3B-Q4_K_M.gguf -c 32768 -ngl 99 -fa on -ctk q8_0 --cache-type-v=q8_0 ` +
				`--threads 8 -ub 2048 --no-mmap --jinja --host 0.0.0.0 --port 8080 --api-key sk-secret -ot "blk\.(2[0-9]|3[0-9])\.ffn_.*_exps\.=CPU" -ot exps=CPU --mystery 7 --flag-only`,
			flags: map[string]any{"model_file": "Qwen3-30B-A3B-Q4_K_M.gguf", "ctx_size": 32768, "gpu_layers": 99, "flash_attn": true,
				"kv_cache_type_k": "q8_0", "kv_cache_type_v": "q8_0", "threads": 8, "ubatch": 2048, "mmap": false, "jinja": true,
				"override_tensor": []string{`blk\.(2[0-9]|3[0-9])\.ffn_.*_exps\.=CPU`, "exps=CPU"}},
			extra: map[string]any{"mystery": 7, "flag-only": true},
		},
		{
			name: "llama-server old bare -fa, cpu-moe, spec decoding, multiline", engine: "llamacpp",
			cmd: "llama-server \\\n  --model C:\\Models\\gpt-oss-20b-mxfp4.gguf \\\n  --n-gpu-layers 999 -fa \\\n  --cpu-moe --n-cpu-moe 12 -md draft.gguf --draft-max 8",
			flags: map[string]any{"model_file": "gpt-oss-20b-mxfp4.gguf", "gpu_layers": 999, "flash_attn": true, "cpu_moe_offload": true,
				"n_cpu_moe": 12, "draft_model": "draft.gguf", "draft_max": 8, "spec_decoding": true},
			extra: map[string]any{},
		},
		{
			name: "llama-server auto fa, negative values", engine: "llamacpp",
			cmd:   `llama-server -m "/my models/x.gguf" -fa auto -ngl -1 -ts 3,1 -np 4`,
			flags: map[string]any{"model_file": "x.gguf", "flash_attn": "auto", "gpu_layers": -1, "tensor_split": "3,1", "parallel": 4},
			extra: map[string]any{},
		},
		{
			name: "vllm serve positional", engine: "vllm",
			cmd: `vllm serve Qwen/Qwen3-8B --tensor-parallel-size 2 --max-model-len=16384 --gpu-memory-utilization 0.92 ` +
				`--kv-cache-dtype fp8 --enable-prefix-caching --max-num-seqs 128 --quantization awq --port 8000 --enforce-eager`,
			flags: map[string]any{"model_file": "Qwen3-8B", "tensor_parallel": 2, "ctx_size": 16384, "gpu_memory_utilization": 0.92,
				"kv_cache_dtype": "fp8", "prefix_caching": true, "max_num_seqs": 128, "quantization": "awq", "enforce_eager": true},
			extra: map[string]any{},
		},
		{
			name: "vllm python -m with speculative and negation", engine: "vllm",
			cmd:   `CUDA_VISIBLE_DEVICES=0,1 HOME=/home/bob python -m vllm.entrypoints.openai.api_server --model /data/m/Llama-3.1-8B -tp 2 --no-enable-prefix-caching --speculative-config '{"model":"x","num_speculative_tokens":3}'`,
			flags: map[string]any{"model_file": "Llama-3.1-8B", "tensor_parallel": 2, "prefix_caching": false, "speculative_config": `{"model":"x","num_speculative_tokens":3}`, "spec_decoding": true},
			extra: map[string]any{"env:CUDA_VISIBLE_DEVICES": "0,1"},
		},
		{
			name: "ollama env prefix", engine: "ollama",
			cmd:   `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_NUM_PARALLEL=2 OLLAMA_HOST=0.0.0.0 ollama serve`,
			flags: map[string]any{"flash_attn": true, "kv_cache_type": "q8_0", "kv_cache_type_k": "q8_0", "kv_cache_type_v": "q8_0", "parallel": 2},
			extra: map[string]any{},
		},
		{
			name: "ollama run model", engine: "ollama",
			cmd:   `OLLAMA_FLASH_ATTENTION=0 HSA_OVERRIDE_GFX_VERSION=12.0.1 ollama run qwen3.6:35b-a3b --verbose`,
			flags: map[string]any{"flash_attn": false, "model_file": "qwen3.6:35b-a3b", "verbose": true},
			extra: map[string]any{"env:HSA_OVERRIDE_GFX_VERSION": "12.0.1"},
		},
		{
			name: "sglang", engine: "sglang",
			cmd: `python3 -m sglang.launch_server --model-path /models/Qwen3-32B-FP8 --tp 2 --mem-fraction-static 0.88 --attention-backend flashinfer ` +
				`--kv-cache-dtype fp8_e5m2 --disable-radix-cache --max-running-requests 64 --enable-torch-compile --host 0.0.0.0 --port 30000 --trust-remote-code`,
			flags: map[string]any{"model_file": "Qwen3-32B-FP8", "tensor_parallel": 2, "mem_fraction_static": 0.88, "attention_backend": "flashinfer",
				"kv_cache_dtype": "fp8_e5m2", "prefix_caching": false, "max_num_seqs": 64, "enable_torch_compile": true},
			extra: map[string]any{"trust-remote-code": true},
		},
		{
			name: "koboldcpp", engine: "koboldcpp",
			cmd: `python koboldcpp.py --model ~/models/mistral-small-Q5_K_M.gguf --usecublas --gpulayers 99 --contextsize 8192 --flashattention ` +
				`--quantkv 1 --threads 6 --blasbatchsize 512 --nommap --jinja --port 5001 --multiuser 2`,
			flags: map[string]any{"model_file": "mistral-small-Q5_K_M.gguf", "backend": "cuda", "gpu_layers": 99, "ctx_size": 8192, "flash_attn": true,
				"kv_cache_quant": 1, "threads": 6, "batch": 512, "mmap": false, "jinja": true, "parallel": 2},
			extra: map[string]any{},
		},
		{
			name: "koboldcpp exe positional model", engine: "koboldcpp",
			cmd:   `koboldcpp.exe D:\llm\gemma-3-12b-Q4_K_S.gguf --usevulkan --gpulayers 40`,
			flags: map[string]any{"model_file": "gemma-3-12b-Q4_K_S.gguf", "backend": "vulkan", "gpu_layers": 40},
			extra: map[string]any{},
		},
		{
			name: "mlx server", engine: "mlx-lm",
			cmd:   `mlx_lm.server --model mlx-community/Qwen3-8B-4bit --draft-model mlx-community/Qwen3-0.6B-4bit --num-draft-tokens 4 --port 8080`,
			flags: map[string]any{"model_file": "Qwen3-8B-4bit", "draft_model": "Qwen3-0.6B-4bit", "draft_max": 4, "spec_decoding": true},
			extra: map[string]any{},
		},
		{
			name: "empty", engine: "llamacpp", cmd: "", flags: map[string]any{}, extra: map[string]any{},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spec, err := SpecFor(tc.engine)
			if err != nil {
				t.Fatal(err)
			}
			f, e := Normalize(tc.cmd, spec)
			if !reflect.DeepEqual(f, tc.flags) {
				t.Errorf("flags:\n got  %#v\n want %#v", f, tc.flags)
			}
			if !reflect.DeepEqual(e, tc.extra) {
				t.Errorf("extra:\n got  %#v\n want %#v", e, tc.extra)
			}
		})
	}
}

func TestTokenize(t *testing.T) {
	got := Tokenize(`a "b c" 'd e' f\ g --x="y z" C:\p\q`)
	want := []string{"a", "b c", "d e", "f g", "--x=y z", `C:\p\q`}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %q want %q", got, want)
	}
}

func TestAllEnginesHaveSpecs(t *testing.T) {
	for _, id := range []string{"llamacpp", "ik-llamacpp", "llamafile", "ollama", "lmstudio", "vllm", "sglang", "tgi", "koboldcpp", "tabbyapi", "mlx-lm"} {
		if _, err := SpecFor(id); err != nil {
			t.Error(err)
		}
	}
}
