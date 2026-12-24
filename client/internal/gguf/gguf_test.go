package gguf

import (
	"bytes"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/inferometer/inferometer/schema"
	"time"
)

func TestDense(t *testing.T) {
	d := denseFixture()
	info, m, err := ReadInfo(bytes.NewReader(d), int64(len(d)))
	if err != nil {
		t.Fatal(err)
	}
	q4k := int64(512 / 256 * 144 * 1000)
	f32 := int64(512 * 4)
	q6k := int64(1024 / 256 * 210 * 512)
	if info.WeightBytes != q4k+f32+q6k {
		t.Fatalf("weight bytes %d", info.WeightBytes)
	}
	if info.ParamsTotal != 512*1000+512+1024*512 || info.ParamsActive != info.ParamsTotal {
		t.Fatalf("params %d %d", info.ParamsTotal, info.ParamsActive)
	}
	if info.FileType != "Q4_K_M" || info.Architecture != "llama" || info.ContextLength != 8192 ||
		info.Basename != "Tiny" || info.SizeLabel != "1B" || info.BlockCount != 4 {
		t.Fatalf("%+v", info)
	}
	if info.TensorTypes["Q4_K"] != q4k || info.TensorTypes["F32"] != f32 || info.TensorTypes["Q6_K"] != q6k {
		t.Fatalf("%v", info.TensorTypes)
	}
	if info.ExpertsTotal != nil {
		t.Fatal("dense has experts")
	}
	// KV: 4 layers, 2 kv heads, head_dim 64 -> 4*2*128 elems *2B = 2048/token
	if got := KVBytesPerToken(m, 0); got != 2048 {
		t.Fatalf("kv/token %d", got)
	}
	if got := BytesPerDecodeToken(info, 1000); got != info.WeightBytes+1000 {
		t.Fatalf("decode bytes %d", got)
	}
}

func TestMoE(t *testing.T) {
	d := moeFixture()
	info, m, err := ReadInfo(bytes.NewReader(d), int64(len(d)))
	if err != nil {
		t.Fatal(err)
	}
	exp := int64(256 * 64 * 8 * 2)
	other := int64(256*100 + 256*8)
	if info.ParamsTotal != exp+other {
		t.Fatalf("total %d", info.ParamsTotal)
	}
	if want := other + exp*2/8; info.ParamsActive != want {
		t.Fatalf("active %d want %d", info.ParamsActive, want)
	}
	if *info.ExpertsTotal != 8 || *info.ExpertsActive != 2 || info.ContextLength != 40960 {
		t.Fatalf("%+v", info)
	}
	if m.ExpertWeightBytes == 0 || m.ActiveWeightBytes >= info.WeightBytes {
		t.Fatalf("expert bytes %d active %d total %d", m.ExpertWeightBytes, m.ActiveWeightBytes, info.WeightBytes)
	}
	if b := BytesPerDecodeToken(info, 0); b >= info.WeightBytes || b <= 0 {
		t.Fatalf("decode bytes %d", b)
	}
	if KVBytesPerToken(m, 0) != 0 {
		t.Fatal("missing block_count should give 0")
	}
}

func TestHugeStringArray(t *testing.T) {
	d := hugeStringArrayFixture(2_000_000)
	info, m, err := ReadInfo(bytes.NewReader(d), int64(len(d)))
	if err != nil {
		t.Fatal(err)
	}
	s, ok := m.KV["tokenizer.ggml.tokens"].(ArraySummary)
	if !ok || s.Len != 2_000_000 {
		t.Fatalf("%v", m.KV["tokenizer.ggml.tokens"])
	}
	if info.WeightBytes != 128 || info.Architecture != "llama" {
		t.Fatalf("%+v", info)
	}
}

type countingRA struct {
	b    []byte
	read int64
}

func (c *countingRA) ReadAt(p []byte, off int64) (int, error) {
	n := copy(p, c.b[off:])
	c.read += int64(n)
	return n, nil
}

func TestSkipsNumericArrays(t *testing.T) {
	var b w
	b.WriteString("GGUF")
	b.u32(3)
	b.u64(0)
	b.u64(2)
	b.str("tokenizer.ggml.scores")
	b.u32(vArray)
	b.u32(vFloat32)
	b.u64(10_000_000)
	b.Write(make([]byte, 40_000_000))
	b.str("general.architecture")
	b.u32(vString)
	b.str("llama")
	c := &countingRA{b: b.Bytes()}
	info, _, err := ReadInfo(c, int64(len(c.b)))
	if err != nil || info.Architecture != "llama" {
		t.Fatal(err, info)
	}
	if c.read > 1<<20 {
		t.Fatalf("read %d bytes; should seek past array", c.read)
	}
}

func TestLargeFileSparse(t *testing.T) {
	d := denseFixture()
	p := filepath.Join(t.TempDir(), "big.gguf")
	if err := os.WriteFile(p, d, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(p, 21<<30); err != nil { // 21 GiB sparse
		t.Skip("cannot create sparse file:", err)
	}
	start := time.Now()
	info, _, err := ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	if el := time.Since(start); el > 200*time.Millisecond {
		t.Fatalf("took %v", el)
	}
	if info.Architecture != "llama" {
		t.Fatal("arch")
	}
}

func TestReadFile(t *testing.T) {
	p := writeTemp(t, "m.gguf", denseFixture())
	if _, _, err := ReadFile(p); err != nil {
		t.Fatal(err)
	}
	if _, _, err := ReadFile(p + ".nope"); err == nil {
		t.Fatal("want error")
	}
}

func TestTruncatedEverywhere(t *testing.T) {
	for _, d := range [][]byte{denseFixture(), moeFixture(), hugeStringArrayFixture(50)} {
		for n := 0; n < len(d)-64; n += 7 {
			_, _, err := ReadInfo(bytes.NewReader(d[:n]), int64(n))
			if err == nil {
				t.Fatalf("truncation at %d succeeded", n)
			}
			if !errors.Is(err, ErrFormat) {
				t.Fatalf("truncation at %d: %v", n, err)
			}
		}
	}
}

func TestMalicious(t *testing.T) {
	hdr := func(ver uint32, nT, nKV uint64) []byte {
		var b w
		b.WriteString("GGUF")
		b.u32(ver)
		b.u64(nT)
		b.u64(nKV)
		return b.Bytes()
	}
	cases := map[string][]byte{
		"magic":     append([]byte("GGUX"), make([]byte, 40)...),
		"v1":        hdr(1, 0, 0),
		"v99":       hdr(99, 0, 0),
		"bigendian": hdr(0x03000000, 0, 0),
		"huge kv":   hdr(3, 0, 1<<60),
		"huge tens": hdr(3, 1<<60, 0),
		"short":     []byte("GGU"),
		"empty":     {},
	}
	// huge string length
	{
		var b w
		b.Write(hdr(3, 0, 1))
		b.u64(1 << 62)
		cases["huge key"] = b.Bytes()
	}
	// huge array
	{
		var b w
		b.Write(hdr(3, 0, 1))
		b.str("k")
		b.u32(vArray)
		b.u32(vUint32)
		b.u64(1 << 62)
		cases["huge array"] = b.Bytes()
	}
	// array of unknown elem type; unknown value type
	{
		var b w
		b.Write(hdr(3, 0, 1))
		b.str("k")
		b.u32(77)
		cases["bad vtype"] = b.Bytes()
	}
	// nested array bomb
	{
		var b w
		b.Write(hdr(3, 0, 1))
		b.str("k")
		for i := 0; i < 50; i++ {
			b.u32(vArray)
			b.u32(vArray)
			b.u64(1)
		}
		b.Write(make([]byte, 64))
		cases["nested"] = b.Bytes()
	}
	// tensor with dims overflow, too many dims, 0 dims
	for name, dims := range map[string][]uint64{
		"overflow": {1 << 40, 1 << 40},
		"f32wrap":  {1 << 62, 1},
		"zero":     {},
		"many":     {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
	} {
		d := buildGGUF(3, nil, []tens{{"t", dims, 0}})
		cases["dims "+name] = d
	}
	for name, d := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("%s: panic %v", name, r)
				}
			}()
			if _, _, err := ReadInfo(bytes.NewReader(d), int64(len(d))); err == nil {
				t.Errorf("%s: expected error", name)
			}
		}()
	}
}

func TestUnknownTensorType(t *testing.T) {
	d := buildGGUF(3, []kv{str("general.architecture", "x")}, []tens{{"t", []uint64{32}, 4}})
	info, m, err := ReadInfo(bytes.NewReader(d), int64(len(d)))
	if err != nil {
		t.Fatal(err)
	}
	// An unknown type has no block size, so the weight total is the tensor-data section.
	if len(m.UnknownTypes) != 1 || m.FileBytes != int64(len(d)) || m.DataOffset <= 0 {
		t.Fatalf("%+v %+v", info, m)
	}
	if want := m.FileBytes - m.DataOffset; info.WeightBytes != want || info.WeightBytes <= 0 {
		t.Fatalf("weight bytes %d want tensor data %d", info.WeightBytes, want)
	}
	if info.ParamsTotal != 32 || m.ActiveWeightBytes != info.WeightBytes {
		t.Fatalf("%+v active %d", info, m.ActiveWeightBytes)
	}
}

// TestPrismTernaryTypes checks the PrismML Q1_0/Q2_0 block layout: Q1_0 packs 128
// elements into 18 bytes, Q2_0 packs 64 into 18.
func TestPrismTernaryTypes(t *testing.T) {
	for _, tc := range []struct {
		typ       GGMLType
		name      string
		elements  uint64
		wantBytes int64
		wantBPW   float64
	}{
		{41, "Q1_0", 128, 18, 1.125},
		{42, "Q2_0", 64, 18, 2.25},
	} {
		d := buildGGUF(3, []kv{str("general.architecture", "x")}, []tens{{"t", []uint64{tc.elements}, tc.typ}})
		info, m, err := ReadInfo(bytes.NewReader(d), int64(len(d)))
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if info.WeightBytes != tc.wantBytes || info.TensorTypes[tc.name] != tc.wantBytes {
			t.Errorf("%s: weight %d types %v, want %d", tc.name, info.WeightBytes, info.TensorTypes, tc.wantBytes)
		}
		if info.ParamsTotal != int64(tc.elements) {
			t.Errorf("%s: params %d", tc.name, info.ParamsTotal)
		}
		if len(m.UnknownTypes) != 0 {
			t.Errorf("%s: still unknown: %v", tc.name, m.UnknownTypes)
		}
		if tt, ok := tc.typ.Lookup(); !ok || tt.BytesPerElement()*8 != tc.wantBPW {
			t.Errorf("%s: lookup %+v ok %v, want bpw %v", tc.name, tt, ok, tc.wantBPW)
		}
	}
}

// TestUnknownTypeUsesTensorDataSize is the Ternary-Bonsai regression: with a custom
// type id the known-only sum is just the F32 norms, so the weight total must come from
// the tensor-data section (FileBytes-DataOffset), not from the known types.
func TestUnknownTypeUsesTensorDataSize(t *testing.T) {
	const params = 64 * 1000
	data := make([]byte, params*18/64) // a 2.25-bpw-sized data section
	d := buildGGUF(3, []kv{str("general.architecture", "x")}, []tens{{"t", []uint64{64, 1000}, 143}})
	d = append(d, data...)
	info, m, err := ReadInfo(bytes.NewReader(d), int64(len(d)))
	if err != nil {
		t.Fatal(err)
	}
	if len(m.UnknownTypes) != 1 || m.UnknownTypes[0] != 143 {
		t.Fatalf("unknown types %v", m.UnknownTypes)
	}
	if m.FileBytes != int64(len(d)) || m.DataOffset%32 != 0 || m.DataOffset >= m.FileBytes {
		t.Fatalf("file %d data offset %d", m.FileBytes, m.DataOffset)
	}
	if want := m.FileBytes - m.DataOffset; info.WeightBytes != want {
		t.Fatalf("weight bytes %d want tensor data %d", info.WeightBytes, want)
	}
	if info.WeightBytes <= 0 || m.ActiveWeightBytes != info.WeightBytes {
		t.Fatalf("weight %d active %d", info.WeightBytes, m.ActiveWeightBytes)
	}
	if bpw := float64(info.WeightBytes) * 8 / float64(info.ParamsTotal); bpw < 2.2 || bpw > 2.4 {
		t.Fatalf("bpw %v is not a sane dense ternary value", bpw)
	}
}

// TestKnownTypesKeepExactSum pins the existing path: when every tensor type is known,
// the exact per-tensor sum is kept even though the file has extra data.
func TestKnownTypesKeepExactSum(t *testing.T) {
	d := append(denseFixture(), make([]byte, 4096)...)
	info, _, err := ReadInfo(bytes.NewReader(d), int64(len(d)))
	if err != nil {
		t.Fatal(err)
	}
	want := int64(512/256*144*1000 + 512*4 + 1024/256*210*512)
	if info.WeightBytes != want {
		t.Fatalf("weight bytes %d want exact sum %d", info.WeightBytes, want)
	}
}

func TestTypeTable(t *testing.T) {
	want := map[GGMLType]float64{ // bits per weight
		0: 32, 1: 16, 2: 4.5, 8: 8.5, 12: 4.5, 14: 6.5625, 10: 2.625, 30: 16,
		23: 4.25, 19: 1.5625, 34: 1.6875, 35: 2.0625, 39: 4.25, 20: 4.5,
		41: 1.125, 42: 2.25,
	}
	for ty, bpw := range want {
		tt, ok := ty.Lookup()
		if !ok || tt.BytesPerElement()*8 != bpw {
			t.Errorf("type %d (%v): bpw %v want %v", ty, tt.Name, tt.BytesPerElement()*8, bpw)
		}
	}
	if KVTypeBytes("q8_0") != 34.0/32 || KVTypeBytes("f16") != 2 || KVTypeBytes("zzz") != 2 {
		t.Fatal("KVTypeBytes")
	}
	if FileTypeName(15) != "Q4_K_M" || FileTypeName(38) != "MXFP4_MOE" || FileTypeName(5) != "" {
		t.Fatal("file type")
	}
}

func TestKVSlidingWindow(t *testing.T) {
	d := buildGGUF(3, []kv{
		str("general.architecture", "gemma3"),
		u32("gemma3.block_count", 6),
		u32("gemma3.embedding_length", 512),
		u32("gemma3.attention.head_count", 4),
		u32("gemma3.attention.head_count_kv", 2),
		u32("gemma3.attention.key_length", 64),
		u32("gemma3.attention.value_length", 64),
		u32("gemma3.attention.sliding_window", 100),
		u32("gemma3.attention.sliding_window_pattern", 6),
	}, nil)
	_, m, err := ReadInfo(bytes.NewReader(d), int64(len(d)))
	if err != nil {
		t.Fatal(err)
	}
	per := int64(2 * 128 * 2) // per layer per token, f16
	if got := KVBytesPerToken(m, 0); got != 6*per {
		t.Fatalf("%d", got)
	}
	// depth 1000: 5 sliding layers capped at 100, 1 global at 1000
	if got := KVBytesAtDepth(m, 0, 1000); got != per*(5*100+1000) {
		t.Fatalf("%d", got)
	}
}

func TestKVMLAAndPerLayerHeads(t *testing.T) {
	var b w
	b.WriteString("GGUF")
	b.u32(3)
	b.u64(0)
	b.u64(5)
	for _, e := range []kv{str("general.architecture", "x"), u32("x.block_count", 3),
		u32("x.embedding_length", 128), u32("x.attention.head_count", 4)} {
		b.str(e.key)
		b.u32(e.typ)
		b.value(e.typ, e.val)
	}
	b.str("x.attention.head_count_kv")
	b.u32(vArray)
	b.u32(vUint32)
	b.u64(3)
	for _, v := range []uint32{2, 0, 2} {
		b.u32(v)
	}
	d := b.Bytes()
	_, m, err := ReadInfo(bytes.NewReader(d), int64(len(d)))
	if err != nil {
		t.Fatal(err)
	}
	// head_dim 32; layers: 2*64, 0, 2*64 elems -> 256 elems *2B
	if got := KVBytesPerToken(m, 0); got != 512 {
		t.Fatalf("%d", got)
	}
	m.KV["x.attention.kv_lora_rank"] = uint64(512)
	m.KV["x.rope.dimension_count"] = uint64(64)
	if got := KVBytesPerToken(m, 0); got != 3*576*2 {
		t.Fatalf("mla %d", got)
	}
	_ = binary.LittleEndian
}

// Hybrid models keep a KV cache only in their attention layers, and newer files give the sliding-window pattern per
// layer (both were charged as full attention before suite 2.0).
func TestKVHybridAndArrayPattern(t *testing.T) {
	base := func(arch string, blocks int64) *Metadata {
		p := arch + "."
		return &Metadata{Arch: arch, KV: map[string]any{p + "block_count": blocks, p + "attention.head_count": int64(24),
			p + "attention.head_count_kv": int64(4), p + "attention.key_length": int64(256), p + "attention.value_length": int64(256)}}
	}
	const layer = 4 * 512 * 2 // f16 bytes per token of one attention layer

	m := base("qwen35", 65) // 64 trunk layers, every 4th attention, plus one MTP attention layer
	m.KV["qwen35.full_attention_interval"], m.KV["qwen35.nextn_predict_layers"] = int64(4), int64(1)
	if got := KVBytesPerToken(m, 0); got != 17*layer {
		t.Errorf("interval: %d want %d", got, 17*layer)
	}

	m = base("qwen35moe", 8)
	rec := []any{true, true, true, false, true, true, true, false}
	m.KV["qwen35moe.attention.recurrent_layers"] = rec
	if got := KVBytesPerToken(m, 0); got != 2*layer {
		t.Errorf("recurrent_layers: %d want %d", got, 2*layer)
	}
	m.KV["qwen35moe.attention.indexer.key_length"] = int64(128)
	if got := KVBytesPerToken(m, 0); got != 2*(layer+256) {
		t.Errorf("indexer: %d want %d", got, 2*(layer+256))
	}

	m = base("muse-glimmer", 4)
	m.KV["muse-glimmer.attention.sliding_window"] = int64(2048)
	m.KV["muse-glimmer.attention.sliding_window_pattern"] = []any{true, true, true, false}
	if got := KVBytesAtDepth(m, 0, 100_000); got != layer*(3*2048+100_000) {
		t.Errorf("array pattern: %d", got)
	}
	var info schema.GGUFInfo
	FillKV(&info, m)
	if info.KVBytesPerToken != 4*layer || info.KVSlidingBytesPerToken != 3*layer || info.KVSlidingWindow != 2048 {
		t.Errorf("FillKV: %+v", info)
	}
}
