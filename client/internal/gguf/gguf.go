// Package gguf parses the header (metadata KVs and tensor infos) of GGUF files
// without ever reading tensor data. See docs/BENCHMARK_SPEC.md §2.3 and §9.
package gguf

import (
	"fmt"
	"os"
	"strings"

	"io"

	"github.com/inferometer/inferometer/schema"
)

// TensorInfo is one entry of the tensor-info section.
type TensorInfo struct {
	Name     string
	Dims     []uint64
	Type     GGMLType
	Offset   uint64
	Elements uint64
	Bytes    uint64 // 0 when the type is unknown (see Metadata.UnknownTypes)
	Expert   bool   // routed-expert tensor (ffn_*_exps)
}

// Metadata is the full parsed header.
type Metadata struct {
	Version int
	// KV values: integers are int64 (signed types) or uint64 (unsigned types),
	// floats float64, bools bool, strings string, short arrays []any, long
	// arrays ArraySummary.
	KV      map[string]any
	Tensors []TensorInfo
	Arch    string

	ExpertWeightBytes int64
	// ActiveWeightBytes = non-expert bytes + expert bytes x used/total.
	ActiveWeightBytes int64
	// UnknownTypes lists tensor type ids missing from the table (their bytes
	// are not counted individually).
	UnknownTypes []GGMLType
	// FileBytes is the size of the whole GGUF file.
	FileBytes int64
	// DataOffset is the file offset of the tensor-data section: the reader
	// position after the tensor-info section, aligned to general.alignment
	// (32 when absent). FileBytes-DataOffset is the total tensor-data size,
	// used as the weight total when a tensor type is unknown.
	DataOffset int64
}

// Int returns an integer metadata value (any int/uint/float-valued scalar).
func (m *Metadata) Int(key string) (int64, bool) {
	switch v := m.KV[key].(type) {
	case int64:
		return v, true
	case uint64:
		if v > 1<<63-1 {
			return 0, false
		}
		return int64(v), true
	case float64:
		return int64(v), true
	}
	return 0, false
}

// Float returns a numeric metadata value as float64.
func (m *Metadata) Float(key string) (float64, bool) {
	switch v := m.KV[key].(type) {
	case float64:
		return v, true
	case int64:
		return float64(v), true
	case uint64:
		return float64(v), true
	}
	return 0, false
}

// String returns a string metadata value.
func (m *Metadata) String(key string) string { s, _ := m.KV[key].(string); return s }

// ArchInt reads "<arch>.<suffix>" as an integer.
func (m *Metadata) ArchInt(suffix string) (int64, bool) { return m.Int(m.Arch + "." + suffix) }

// ReadFile parses the GGUF header of the file at path.
func ReadFile(path string) (*schema.GGUFInfo, *Metadata, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, nil, err
	}
	return ReadInfo(f, st.Size())
}

// ReadInfo parses a GGUF v2/v3 (little-endian) header from r. Only the header
// region is read; tensor data never is.
func ReadInfo(r io.ReaderAt, size int64) (*schema.GGUFInfo, *Metadata, error) {
	m, err := readHeader(r, size)
	if err != nil {
		return nil, nil, err
	}
	info, err := m.build()
	if err != nil {
		return nil, nil, err
	}
	FillKV(info, m)
	return info, m, nil
}

func readHeader(r io.ReaderAt, size int64) (*Metadata, error) {
	rd := &reader{ra: r, size: size}
	b, err := rd.peek(4)
	if err != nil {
		return nil, err
	}
	if string(b) != "GGUF" {
		return nil, bad("bad magic %q", b)
	}
	rd.pos = 4
	ver, err := rd.u32()
	if err != nil {
		return nil, err
	}
	if ver != 2 && ver != 3 {
		// v1 used 32-bit counts; a byte-swapped version means big-endian.
		return nil, bad("unsupported GGUF version %d (only v2/v3 little-endian)", ver)
	}
	nT, err := rd.u64()
	if err != nil {
		return nil, err
	}
	nKV, err := rd.u64()
	if err != nil {
		return nil, err
	}
	if nT > maxTensorCount || nKV > maxKVCount {
		return nil, bad("implausible counts: %d tensors, %d kv", nT, nKV)
	}
	if uint64(size) < 24+nKV*12+nT*24 {
		return nil, bad("file too small for declared counts")
	}
	m := &Metadata{Version: int(ver), KV: make(map[string]any, nKV)}
	for i := uint64(0); i < nKV; i++ {
		key, err := rd.str(true, maxNameLen)
		if err != nil {
			return nil, err
		}
		t, err := rd.u32()
		if err != nil {
			return nil, err
		}
		v, err := rd.value(t, 0)
		if err != nil {
			return nil, fmt.Errorf("key %q: %w", key, err)
		}
		m.KV[key] = v
	}
	m.Arch = m.String("general.architecture")

	m.Tensors = make([]TensorInfo, 0, nT)
	for i := uint64(0); i < nT; i++ {
		ti, err := readTensor(rd)
		if err != nil {
			return nil, fmt.Errorf("tensor %d: %w", i, err)
		}
		m.Tensors = append(m.Tensors, ti)
	}
	m.FileBytes = size
	align := int64(32) // GGUF default when general.alignment is absent
	if a, ok := m.Int("general.alignment"); ok && a > 0 && a <= 1<<20 {
		align = a
	}
	if rem := rd.pos % align; rem != 0 {
		rd.pos += align - rem
	}
	if rd.pos > size { // header claims padding past EOF; there is no data to count
		rd.pos = size
	}
	m.DataOffset = rd.pos
	return m, nil
}

func readTensor(rd *reader) (TensorInfo, error) {
	var ti TensorInfo
	name, err := rd.str(true, maxNameLen)
	if err != nil {
		return ti, err
	}
	ti.Name = name
	nd, err := rd.u32()
	if err != nil {
		return ti, err
	}
	if nd == 0 || nd > maxDims {
		return ti, bad("tensor %q has %d dims", name, nd)
	}
	ti.Elements = 1
	for d := uint32(0); d < nd; d++ {
		v, err := rd.u64()
		if err != nil {
			return ti, err
		}
		ti.Dims = append(ti.Dims, v)
		if v != 0 && ti.Elements > (1<<62)/v {
			return ti, bad("tensor %q element count overflows", name)
		}
		ti.Elements *= v
	}
	t, err := rd.u32()
	if err != nil {
		return ti, err
	}
	ti.Type = GGMLType(t)
	if ti.Offset, err = rd.u64(); err != nil {
		return ti, err
	}
	ti.Expert = strings.Contains(name, "_exps")
	if tt, ok := ti.Type.Lookup(); ok {
		rows := uint64(1)
		for _, d := range ti.Dims[1:] {
			rows *= d // bounded by Elements check above
		}
		bs, sz := uint64(tt.BlockSize), uint64(tt.TypeSize)
		n := ti.Dims[0]
		// A huge F32 dimension wraps either the block rounding or the row*rows product; both must be
		// rejected before the uint64 multiplication, not after it silently produced a small number.
		if bs == 0 || n > ^uint64(0)-(bs-1) || (n+bs-1)/bs > ^uint64(0)/sz {
			return ti, bad("tensor %q byte size overflows", name)
		}
		row := tt.RowBytes(n)
		if rows != 0 && (row > ^uint64(0)/rows || row*rows > 1<<63) {
			return ti, bad("tensor %q byte size overflows", name)
		}
		ti.Bytes = row * rows
	}
	return ti, nil
}

func (m *Metadata) build() (*schema.GGUFInfo, error) {
	info := &schema.GGUFInfo{
		Architecture: m.Arch,
		Name:         m.String("general.name"),
		Basename:     m.String("general.basename"),
		SizeLabel:    m.String("general.size_label"),
		TensorTypes:  map[string]int64{},
	}
	if ft, ok := m.Int("general.file_type"); ok {
		info.FileType = FileTypeName(ft)
	}
	if qv, ok := m.Int("general.quantization_version"); ok {
		info.QuantVersion = int(qv)
	}
	var expertParams, otherParams, otherBytes int64
	seenUnknown := map[GGMLType]bool{}
	for _, t := range m.Tensors {
		if _, ok := t.Type.Lookup(); !ok {
			if !seenUnknown[t.Type] {
				seenUnknown[t.Type] = true
				m.UnknownTypes = append(m.UnknownTypes, t.Type)
			}
		}
		b := int64(t.Bytes)
		if b < 0 {
			return nil, bad("tensor %q byte size overflows", t.Name)
		}
		info.WeightBytes += b
		info.ParamsTotal += int64(t.Elements)
		info.TensorTypes[t.Type.String()] += b
		if t.Expert {
			expertParams += int64(t.Elements)
			m.ExpertWeightBytes += b
		} else {
			otherParams += int64(t.Elements)
			otherBytes += b
		}
	}
	if info.WeightBytes < 0 || info.ParamsTotal < 0 {
		return nil, bad("totals overflow")
	}
	hasUnknown := len(m.UnknownTypes) > 0
	if hasUnknown {
		// Unknown/custom types (e.g. Prism PTQ1_0 = 143) have no per-type block
		// size, so the known-only sum would count just the F32 norms and report a
		// tiny model. The tensor-data section is exactly the bytes after the
		// aligned header: use it as the weight total.
		if total := m.FileBytes - m.DataOffset; total > 0 {
			info.WeightBytes = total
		} else {
			info.WeightBytes = 0
		}
	}
	info.ParamsActive = info.ParamsTotal
	m.ActiveWeightBytes = info.WeightBytes
	if n, ok := m.ArchInt("expert_count"); ok && n > 0 && n < 1<<20 {
		e := int(n)
		info.ExpertsTotal = &e
		if u, ok := m.ArchInt("expert_used_count"); ok && u > 0 && u <= n {
			a := int(u)
			info.ExpertsActive = &a
		}
		if info.ExpertsActive != nil && expertParams > 0 {
			u := int64(*info.ExpertsActive)
			info.ParamsActive = otherParams + mulDiv(expertParams, u, n)
			if !hasUnknown { // with unknown types the split is unknowable: keep the total
				m.ActiveWeightBytes = otherBytes + mulDiv(m.ExpertWeightBytes, u, n)
			}
		}
	}
	if c, ok := m.ArchInt("context_length"); ok && c > 0 && c < 1<<31 {
		info.ContextLength = int(c)
	}
	if n, ok := m.ArchInt("block_count"); ok && n > 0 && n < 1<<20 {
		info.BlockCount = int(n)
	}
	return info, nil
}

// mulDiv computes a*b/c without overflow for a up to ~2^62 and b,c < 2^20.
func mulDiv(a, b, c int64) int64 {
	q, r := a/c, a%c
	return q*b + r*b/c
}
