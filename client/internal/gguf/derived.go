package gguf

import (
	"fmt"
	"math"

	"github.com/inferometer/inferometer/schema"
)

// DefaultKVTypeBytes is the f16 KV cache element size.
const DefaultKVTypeBytes = 2.0

// BytesPerDecodeToken estimates bytes read per decoded token (SPEC §9):
// active weight bytes plus the KV-cache bytes read at the current depth.
// GGUFInfo carries no expert/non-expert byte split, so active weight bytes are
// WeightBytes x ParamsActive/ParamsTotal (exact when all tensors share a quant;
// Metadata.ActiveWeightBytes is exact and preferred when meta is at hand).
// The token-embedding table is counted in full (slight over-estimate; only one
// row is gathered per token).
func BytesPerDecodeToken(info *schema.GGUFInfo, kvBytesAtDepth int64) int64 {
	if info == nil {
		return kvBytesAtDepth
	}
	w := info.WeightBytes
	if info.ParamsTotal > 0 && info.ParamsActive > 0 && info.ParamsActive < info.ParamsTotal {
		w = int64(float64(w) * float64(info.ParamsActive) / float64(info.ParamsTotal))
	}
	return w + kvBytesAtDepth
}

// KVSpec describes the per-layer KV geometry.
type KVSpec struct {
	// Per layer: K+V elements stored per token (n_head_kv*(key_len+value_len),
	// or kv_lora_rank+rope_dim for MLA models).
	ElemsPerLayer []int64
	// Sliding[i] is true if layer i uses sliding-window attention.
	Sliding []bool
	Window  int64 // sliding window size in tokens (0 = none)
}

// boolList reads a per-layer flag array (bools or 0/1 integers). ok is false when v is not an array.
func boolList(v any, n int) (out []bool, ok bool) {
	x, ok := v.([]any)
	if !ok {
		return nil, false
	}
	out = make([]bool, n)
	for i := 0; i < n && i < len(x); i++ {
		switch e := x[i].(type) {
		case bool:
			out[i] = e
		case int64:
			out[i] = e != 0
		case uint64:
			out[i] = e != 0
		case float64: // JSON (Ollama /api/show)
			out[i] = e != 0
		}
	}
	return out, true
}

// recurrentLayers marks the layers of a hybrid model that keep a fixed-size recurrent state instead of an
// attention KV cache. The rule is llama.cpp's: the attention.recurrent_layers array when the file has one, else
// every layer except each full_attention_interval-th; the trailing nextn (MTP) layers are attention layers.
func recurrentLayers(m *Metadata, n int) []bool {
	if rec, ok := boolList(m.KV[m.Arch+".attention.recurrent_layers"], n); ok {
		return rec
	}
	rec := make([]bool, n)
	every, ok := m.ArchInt("full_attention_interval")
	if !ok || every <= 1 {
		return rec
	}
	nextn, _ := m.ArchInt("nextn_predict_layers")
	for i := 0; i < n-int(nextn); i++ {
		rec[i] = int64(i)%every < every-1
	}
	return rec
}

func intList(v any, n int) []int64 {
	switch x := v.(type) {
	case int64:
		return fill(x, n)
	case uint64:
		return fill(int64(x), n)
	case float64:
		return fill(int64(x), n)
	case []any:
		out := make([]int64, n)
		for i := 0; i < n && i < len(x); i++ {
			switch e := x[i].(type) {
			case int64:
				out[i] = e
			case uint64:
				out[i] = int64(e)
			case float64:
				out[i] = int64(e)
			}
		}
		return out
	}
	return nil
}

func fill(v int64, n int) []int64 {
	out := make([]int64, n)
	for i := range out {
		out[i] = v
	}
	return out
}

// KVGeometry derives the KV layout from metadata (best effort).
//   - n_layer = <arch>.block_count
//   - n_head_kv = <arch>.attention.head_count_kv (scalar or per-layer array;
//     missing -> head_count, i.e. MHA). Layers with 0 kv heads (hybrid/SSM
//     layers) contribute nothing.
//   - head dims = attention.key_length / value_length, else embedding_length/head_count.
//   - MLA models (attention.kv_lora_rank present): lora_rank + rope.dimension_count
//     elements per layer, independent of heads.
//   - Hybrid models (qwen35, qwen35moe, qwen4exp, ...): recurrent layers have no KV cache (recurrentLayers).
//   - Sparse-attention models also cache one indexer key per token (attention.indexer.key_length).
//   - Sliding window: attention.sliding_window with attention.sliding_window_pattern, either a number (every
//     Nth layer is global; gemma3-style) or a per-layer array (true = sliding); if no pattern is exposed all
//     layers are treated as full attention. Window-attention layers cap their KV at `Window` tokens.
func KVGeometry(m *Metadata) (*KVSpec, error) {
	nl, ok := m.ArchInt("block_count")
	if !ok || nl <= 0 || nl > 1<<14 {
		return nil, fmt.Errorf("gguf: missing or invalid %s.block_count", m.Arch)
	}
	n := int(nl)
	spec := &KVSpec{ElemsPerLayer: make([]int64, n), Sliding: make([]bool, n)}
	p := m.Arch + "."
	if lora, ok := m.Int(p + "attention.kv_lora_rank"); ok && lora > 0 {
		rope, _ := m.Int(p + "rope.dimension_count")
		for i := range spec.ElemsPerLayer {
			spec.ElemsPerLayer[i] = lora + rope
		}
	} else {
		heads := intList(m.KV[p+"attention.head_count"], n)
		kvh := intList(m.KV[p+"attention.head_count_kv"], n)
		if kvh == nil {
			kvh = heads
		}
		if kvh == nil {
			return nil, fmt.Errorf("gguf: missing %sattention.head_count", p)
		}
		emb, _ := m.Int(p + "embedding_length")
		kl, kok := m.Int(p + "attention.key_length")
		vl, vok := m.Int(p + "attention.value_length")
		for i := 0; i < n; i++ {
			k, v := kl, vl
			if !kok || !vok {
				if heads == nil || heads[i] <= 0 || emb <= 0 {
					if kvh[i] == 0 {
						continue
					}
					return nil, fmt.Errorf("gguf: cannot derive head dimension")
				}
				hd := emb / heads[i]
				if !kok {
					k = hd
				}
				if !vok {
					v = hd
				}
			}
			spec.ElemsPerLayer[i] = kvh[i] * (k + v)
		}
	}
	idx, _ := m.Int(p + "attention.indexer.key_length")
	for i, rec := range recurrentLayers(m, n) {
		if rec {
			spec.ElemsPerLayer[i] = 0
		} else if spec.ElemsPerLayer[i] > 0 && idx > 0 {
			spec.ElemsPerLayer[i] += idx
		}
	}
	if w, ok := m.Int(p + "attention.sliding_window"); ok && w > 0 {
		if flags, ok := boolList(m.KV[p+"attention.sliding_window_pattern"], n); ok {
			spec.Window, spec.Sliding = w, flags
		} else if pat, ok := m.Int(p + "attention.sliding_window_pattern"); ok && pat > 0 {
			spec.Window = w
			for i := 0; i < n; i++ {
				spec.Sliding[i] = (int64(i)+1)%pat != 0
			}
		}
	}
	return spec, nil
}

// BytesAtDepth returns KV bytes read per decoded token with `depth` tokens in context.
func (s *KVSpec) BytesAtDepth(kvTypeBytes float64, depth int64) int64 {
	if kvTypeBytes <= 0 {
		kvTypeBytes = DefaultKVTypeBytes
	}
	var elems float64
	for i, e := range s.ElemsPerLayer {
		d := depth
		if s.Sliding[i] && s.Window > 0 && d > s.Window {
			d = s.Window
		}
		elems += float64(e) * float64(d)
	}
	return int64(math.Round(elems * kvTypeBytes))
}

// KVBytesPerToken returns KV-cache bytes stored per context token summed over
// all layers, as if every layer were full attention (the size of the cache
// grows at this rate; sliding layers stop growing past the window, see
// KVSpec.BytesAtDepth). kvTypeBytes <= 0 means f16 (2 bytes). Returns 0 if
// the metadata lacks the needed fields.
func KVBytesPerToken(m *Metadata, kvTypeBytes float64) int64 {
	s, err := KVGeometry(m)
	if err != nil {
		return 0
	}
	return s.BytesAtDepth(kvTypeBytes, 1) // at depth 1 sliding == full
}

// FillKV records the f16 KV geometry of m on info: bytes per context token, and the share of it that stops
// growing at the sliding window. It leaves the fields alone when the metadata is insufficient.
func FillKV(info *schema.GGUFInfo, m *Metadata) {
	s, err := KVGeometry(m)
	if err != nil {
		return
	}
	info.KVBytesPerToken = s.BytesAtDepth(0, 1)
	full := *s
	full.ElemsPerLayer = append([]int64(nil), s.ElemsPerLayer...)
	for i, sliding := range s.Sliding {
		if sliding {
			full.ElemsPerLayer[i] = 0
		}
	}
	info.KVSlidingBytesPerToken, info.KVSlidingWindow = 0, 0
	if sl := info.KVBytesPerToken - full.BytesAtDepth(0, 1); sl > 0 {
		info.KVSlidingBytesPerToken, info.KVSlidingWindow = sl, int(s.Window)
	}
}

// KVBytesAtDepth returns KV bytes read for one decode step at the given depth,
// honouring sliding-window layers. 0 if metadata is insufficient.
func KVBytesAtDepth(m *Metadata, kvTypeBytes float64, depth int64) int64 {
	s, err := KVGeometry(m)
	if err != nil {
		return 0
	}
	return s.BytesAtDepth(kvTypeBytes, depth)
}
