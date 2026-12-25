package precision

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// writeShard writes only the safetensors header (8-byte LE length + JSON); no
// tensor data is needed because the reader never seeks past the header.
func writeShard(t *testing.T, dir, name string, tensors map[string]string) {
	t.Helper()
	h := make(map[string]any, len(tensors)+1)
	h["__metadata__"] = map[string]string{"format": "pt"}
	for n, dtype := range tensors {
		h[n] = map[string]any{"dtype": dtype, "shape": []int{1}, "data_offsets": []int{0, 2}}
	}
	b, err := json.Marshal(h)
	if err != nil {
		t.Fatal(err)
	}
	var lenbuf [8]byte
	binary.LittleEndian.PutUint64(lenbuf[:], uint64(len(b)))
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, append(lenbuf[:], b...), 0o644); err != nil {
		t.Fatal(err)
	}
}

func writeConfig(t *testing.T, dir, body string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestDetect(t *testing.T) {
	cases := []struct {
		name    string
		config  string            // "" = no config.json
		tensors map[string]string // first/only shard contents
		want    Result
	}{
		{
			name:    "bf16 from config and header",
			config:  `{"torch_dtype":"bfloat16"}`,
			tensors: map[string]string{"model.embed_tokens.weight": "BF16", "model.norm.weight": "BF16"},
			want:    Result{Quant: "BF16", Class: "bf16", Source: "config.torch_dtype"},
		},
		{
			name:    "fp16 from config",
			config:  `{"torch_dtype":"float16"}`,
			tensors: map[string]string{"model.embed_tokens.weight": "F16"},
			want:    Result{Quant: "FP16", Class: "fp16", Source: "config.torch_dtype"},
		},
		{
			name:    "bf16 from header only",
			tensors: map[string]string{"model.embed_tokens.weight": "BF16"},
			want:    Result{Quant: "BF16", Class: "bf16", Source: "header", Tensor: "model.embed_tokens.weight"},
		},
		{
			name:    "fp16 lm_head from header only",
			tensors: map[string]string{"lm_head.weight": "F16", "model.layers.0.mlp.up_proj.weight": "F16"},
			want:    Result{Quant: "FP16", Class: "fp16", Source: "header", Tensor: "lm_head.weight"},
		},
		{
			name:    "fp8 wins over bf16 torch_dtype",
			config:  `{"torch_dtype":"bfloat16","quantization_config":{"quant_method":"fp8","fmt":"float8_e4m3fn"}}`,
			tensors: map[string]string{"model.embed_tokens.weight": "BF16"},
			want:    Result{Quant: "FP8_E4M3", Class: "fp8", Source: "config.quantization_config"},
		},
		{
			name:    "fp8 generic",
			config:  `{"quantization_config":{"quant_method":"fp8","fmt":"float8_e5m2"}}`,
			tensors: map[string]string{"model.embed_tokens.weight": "F8_E5M2"},
			want:    Result{Quant: "FP8", Class: "fp8", Source: "config.quantization_config"},
		},
		{
			name:    "fp8 header only",
			tensors: map[string]string{"model.embed_tokens.weight": "F8_E4M3"},
			want:    Result{Quant: "FP8_E4M3", Class: "fp8", Source: "header", Tensor: "model.embed_tokens.weight"},
		},
		{
			name:    "awq",
			config:  `{"torch_dtype":"bfloat16","quantization_config":{"quant_method":"awq","bits":4,"group_size":128}}`,
			tensors: map[string]string{"model.embed_tokens.weight": "BF16", "model.layers.0.self_attn.q_proj.qweight": "I32"},
			want:    Result{Quant: "AWQ", Class: "4bit", Source: "config.quantization_config"},
		},
		{
			name:    "gptq 4-bit",
			config:  `{"quantization_config":{"quant_method":"gptq","bits":4}}`,
			tensors: map[string]string{"model.embed_tokens.weight": "F16", "model.layers.0.mlp.down_proj.qweight": "I32"},
			want:    Result{Quant: "GPTQ", Class: "4bit", Source: "config.quantization_config"},
		},
		{
			name:    "gptq 8-bit",
			config:  `{"quantization_config":{"quant_method":"gptq","bits":8}}`,
			tensors: map[string]string{"model.embed_tokens.weight": "F16"},
			want:    Result{Quant: "GPTQ-INT8", Class: "q8", Source: "config.quantization_config"},
		},
		{
			name:    "compressed tensors int8",
			config:  `{"quantization_config":{"quant_method":"compressed-tensors","format":"int-quantized","config_groups":{"group_0":{"weights":{"num_bits":8,"type":"int","strategy":"channel"}}}}}`,
			tensors: map[string]string{"model.embed_tokens.weight": "I8"},
			want:    Result{Quant: "INT8", Class: "q8", Source: "config.quantization_config"},
		},
		{
			name:    "compressed tensors fp8",
			config:  `{"quantization_config":{"quant_method":"compressed-tensors","format":"float-quantized","config_groups":{"group_0":{"weights":{"num_bits":8,"type":"float","strategy":"channel"}}}}}`,
			tensors: map[string]string{"model.embed_tokens.weight": "F8_E4M3", "model.layers.0.mlp.down_proj.weight_scale_inv": "F32"},
			want:    Result{Quant: "FP8", Class: "fp8", Source: "config.quantization_config"},
		},
		{
			name:    "mxfp4",
			config:  `{"quantization_config":{"quant_method":"mxfp4"}}`,
			tensors: map[string]string{"model.embed_tokens.weight": "BF16"},
			want:    Result{Quant: "MXFP4", Class: "4bit", Source: "config.quantization_config"},
		},
		{
			name:    "unknown float32",
			config:  `{"torch_dtype":"float32"}`,
			tensors: map[string]string{"model.embed_tokens.weight": "F32"},
			want:    Result{},
		},
		{
			name:    "unknown packed quant is not guessed from header",
			config:  `{"torch_dtype":"bfloat16","quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized","config_groups":{"group_0":{"weights":{"num_bits":4,"type":"int","strategy":"group"}}}}}`,
			tensors: map[string]string{"model.embed_tokens.weight": "BF16", "model.layers.0.mlp.down_proj.weight_packed": "I32"},
			want:    Result{},
		},
		{
			name:    "unknown bitsandbytes nf4",
			config:  `{"torch_dtype":"bfloat16","quantization_config":{"quant_method":"bitsandbytes","bits":4}}`,
			tensors: map[string]string{"model.embed_tokens.weight": "BF16"},
			want:    Result{},
		},
		{
			name:    "packed header without config is not guessed",
			tensors: map[string]string{"model.embed_tokens.weight": "F16", "model.layers.0.self_attn.q_proj.qweight": "I32"},
			want:    Result{},
		},
		{
			name:    "unknown dtype",
			tensors: map[string]string{"model.embed_tokens.weight": "U8"},
			want:    Result{},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if tc.config != "" {
				writeConfig(t, dir, tc.config)
			}
			writeShard(t, dir, "model.safetensors", tc.tensors)
			got, err := Detect(dir)
			if err != nil {
				t.Fatal(err)
			}
			if got != tc.want {
				t.Fatalf("Detect() = %+v, want %+v", got, tc.want)
			}
		})
	}
}

func TestDetectUsesIndexForRepresentativeShard(t *testing.T) {
	dir := t.TempDir()
	writeConfig(t, dir, `{"torch_dtype":"bfloat16"}`)
	// First shard holds only expert weights with an unusual dtype; the index says
	// embed_tokens lives in the second shard.
	writeShard(t, dir, "model-00001-of-00002.safetensors", map[string]string{"model.layers.0.mlp.down_proj.weight": "F8_E4M3"})
	writeShard(t, dir, "model-00002-of-00002.safetensors", map[string]string{"model.embed_tokens.weight": "F16"})
	idx := `{"weight_map":{"model.layers.0.mlp.down_proj.weight":"model-00001-of-00002.safetensors","model.embed_tokens.weight":"model-00002-of-00002.safetensors"}}`
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(idx), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := Detect(dir)
	if err != nil {
		t.Fatal(err)
	}
	// config.json is authoritative for a plain model, so both shards are moot here.
	if got.Quant != "BF16" || got.Class != "bf16" {
		t.Fatalf("Detect() = %+v", got)
	}

	// Without torch_dtype, the index must send the header reader to the shard
	// whose representative tensor is the embedding.
	writeConfig(t, dir, `{}`)
	got, err = Detect(dir)
	if err != nil {
		t.Fatal(err)
	}
	want := Result{Quant: "FP16", Class: "fp16", Source: "header", Tensor: "model.embed_tokens.weight"}
	if got != want {
		t.Fatalf("Detect() = %+v, want %+v", got, want)
	}
}

func TestIsSafetensorsDir(t *testing.T) {
	dir := t.TempDir()
	if IsSafetensorsDir(dir) {
		t.Fatal("empty dir accepted")
	}
	writeConfig(t, dir, `{}`)
	if IsSafetensorsDir(dir) {
		t.Fatal("dir without shards accepted")
	}
	writeShard(t, dir, "model.safetensors", map[string]string{"model.embed_tokens.weight": "BF16"})
	if !IsSafetensorsDir(dir) {
		t.Fatal("safetensors dir rejected")
	}
	file := filepath.Join(dir, "model.safetensors")
	if IsSafetensorsDir(file) {
		t.Fatal("file path accepted as a directory")
	}
	if IsSafetensorsDir(filepath.Join(dir, "nope")) {
		t.Fatal("missing path accepted")
	}
}

func TestDetectMissingDir(t *testing.T) {
	if _, err := Detect(filepath.Join(t.TempDir(), "nope")); err == nil {
		t.Fatal("expected an error for a missing directory")
	}
}

// Some tools keep the quantization out of config.json, where torch_dtype still names the original precision.
func TestDetectSidecarQuantization(t *testing.T) {
	for _, tc := range []struct {
		name, file, body, config string
		want                     string
	}{
		{"modelopt fp8", "hf_quant_config.json", `{"producer":{"name":"modelopt"},"quantization":{"quant_algo":"FP8"}}`, `{"torch_dtype":"bfloat16"}`, "FP8"},
		{"modelopt without config.json", "hf_quant_config.json", `{"quantization":{"quant_algo":"NVFP4"}}`, "", "NVFP4"},
		{"modelopt scheme without a catalog name", "hf_quant_config.json", `{"quantization":{"quant_algo":"W4A8_AWQ"}}`, `{"torch_dtype":"bfloat16"}`, ""},
		{"modelopt, only the KV cache", "hf_quant_config.json", `{"quantization":{"quant_algo":null,"kv_cache_quant_algo":"FP8"}}`, `{"torch_dtype":"bfloat16"}`, "BF16"},
		{"old gptq", "quantize_config.json", `{"bits":4,"group_size":128}`, `{"torch_dtype":"float16"}`, "GPTQ"},
		{"config.json wins", "quantize_config.json", `{"bits":4}`, `{"quantization_config":{"quant_method":"awq","bits":4}}`, "AWQ"},
		{"bitsandbytes 8-bit", "unrelated.json", `{}`, `{"torch_dtype":"float16","quantization_config":{"quant_method":"bitsandbytes","load_in_8bit":true}}`, "INT8"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			writeShard(t, dir, "model.safetensors", map[string]string{"model.embed_tokens.weight": "BF16"})
			if tc.config != "" {
				writeConfig(t, dir, tc.config)
			}
			if err := os.WriteFile(filepath.Join(dir, tc.file), []byte(tc.body), 0o644); err != nil {
				t.Fatal(err)
			}
			got, err := Detect(dir)
			if err != nil || got.Quant != tc.want {
				t.Fatalf("got %+v, %v; want %q", got, err, tc.want)
			}
		})
	}
}
