package gguf

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// Synthetic GGUF writer used by the tests. Tensor data is never written
// except a few padding bytes: the parser must not need it.

type kv struct {
	key string
	typ uint32
	val any
}

type tens struct {
	name string
	dims []uint64
	typ  GGMLType
}

type w struct{ bytes.Buffer }

func (b *w) u32(v uint32) { binary.Write(b, binary.LittleEndian, v) }
func (b *w) u64(v uint64) { binary.Write(b, binary.LittleEndian, v) }
func (b *w) str(s string) { b.u64(uint64(len(s))); b.WriteString(s) }

func (b *w) value(t uint32, v any) {
	switch t {
	case vString:
		b.str(v.(string))
	case vUint32:
		b.u32(v.(uint32))
	case vInt32:
		b.u32(uint32(v.(int32)))
	case vUint64:
		b.u64(v.(uint64))
	case vFloat32:
		b.u32(0x3f800000)
	case vBool:
		b.WriteByte(1)
	case vUint8:
		b.WriteByte(v.(byte))
	}
}

func str(k, v string) kv     { return kv{k, vString, v} }
func u32(k string, v int) kv { return kv{k, vUint32, uint32(v)} }

func buildGGUF(version uint32, kvs []kv, ts []tens) []byte {
	var b w
	b.WriteString("GGUF")
	b.u32(version)
	b.u64(uint64(len(ts)))
	b.u64(uint64(len(kvs)))
	for _, e := range kvs {
		b.str(e.key)
		b.u32(e.typ)
		b.value(e.typ, e.val)
	}
	var off uint64
	for _, t := range ts {
		b.str(t.name)
		b.u32(uint32(len(t.dims)))
		for _, d := range t.dims {
			b.u64(d)
		}
		b.u32(uint32(t.typ))
		b.u64(off)
		off += 32
	}
	b.Write(make([]byte, 64)) // token of "tensor data"
	return b.Bytes()
}

func denseFixture() []byte {
	return buildGGUF(3, []kv{
		str("general.architecture", "llama"),
		str("general.basename", "Tiny"),
		str("general.size_label", "1B"),
		u32("general.file_type", 15),
		u32("llama.context_length", 8192),
		u32("llama.block_count", 4),
		u32("llama.embedding_length", 512),
		u32("llama.attention.head_count", 8),
		u32("llama.attention.head_count_kv", 2),
	}, []tens{
		{"token_embd.weight", []uint64{512, 1000}, 12},
		{"blk.0.attn_norm.weight", []uint64{512}, 0},
		{"blk.0.ffn_down.weight", []uint64{1024, 512}, 14},
	})
}

func moeFixture() []byte {
	return buildGGUF(3, []kv{
		str("general.architecture", "qwen3moe"),
		u32("general.file_type", 15),
		u32("qwen3moe.context_length", 40960),
		u32("qwen3moe.expert_count", 8),
		u32("qwen3moe.expert_used_count", 2),
	}, []tens{
		{"token_embd.weight", []uint64{256, 100}, 1},
		{"blk.0.ffn_gate_inp.weight", []uint64{256, 8}, 0},
		{"blk.0.ffn_gate_exps.weight", []uint64{256, 64, 8}, 12},
		{"blk.0.ffn_down_exps.weight", []uint64{64, 256, 8}, 12},
	})
}

// hugeStringArrayFixture has a 2M-entry tokenizer array (~16+ MB of header).
func hugeStringArrayFixture(n int) []byte {
	var b w
	b.WriteString("GGUF")
	b.u32(3)
	b.u64(1)
	b.u64(2)
	b.str("general.architecture")
	b.u32(vString)
	b.str("llama")
	b.str("tokenizer.ggml.tokens")
	b.u32(vArray)
	b.u32(vString)
	b.u64(uint64(n))
	for i := 0; i < n; i++ {
		b.str("tok-abcdefgh")
	}
	b.str("x.w")
	b.u32(1)
	b.u64(32)
	b.u32(0)
	b.u64(0)
	return b.Bytes()
}

func writeTemp(t *testing.T, name string, data []byte) string {
	p := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(p, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}
