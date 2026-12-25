package gguf

import (
	"iter"
	"strings"
)

// The engram table is a lookup table of n-gram embeddings, stored per layer. It can be larger than the rest of the
// model and is read a few rows at a time, so its size is kept apart from the weights. GGUF stores it under the same
// tensor name as Gemma 3n's per-layer embeddings, which belong to the weights; only the header keys tell them apart.
const engramTensor = "per_layer_token_embd."

// DeclaresEngram reports whether a GGUF header (or the same keys from another source) describes an engram table.
func DeclaresEngram(kv map[string]any) bool {
	for k := range kv {
		if strings.HasSuffix(k, ".ple.ngram_size") || strings.Contains(k, ".engram.") {
			return true
		}
	}
	return false
}

// IsEngramTensor reports whether name is the table, or its scales, in a file that has an engram table.
func IsEngramTensor(name string) bool { return strings.HasPrefix(name, engramTensor) }

// DraftBlocks returns the prefixes ("blk.40.") of the layers that only serve drafting. llama.cpp keeps such a next-token
// layer as an ordinary block with extra "nextn" tensors, so the names decide, not the layer count.
func DraftBlocks(names iter.Seq[string]) map[string]bool {
	out := map[string]bool{}
	for n := range names {
		if i := strings.Index(n, ".nextn."); i > 0 && strings.HasPrefix(n, "blk.") {
			out[n[:i+1]] = true
		}
	}
	return out
}

// InBlocks reports whether a tensor belongs to one of the blocks.
func InBlocks(blocks map[string]bool, name string) bool {
	p := strings.SplitN(name, ".", 3)
	return len(p) == 3 && blocks[p[0]+"."+p[1]+"."]
}

// DraftBytes is the size of the built-in draft layers in this file.
func (m *Metadata) DraftBytes() int64 {
	blocks := DraftBlocks(func(yield func(string) bool) {
		for _, t := range m.Tensors {
			if !yield(t.Name) {
				return
			}
		}
	})
	var n int64
	for i, t := range m.Tensors {
		if len(blocks) > 0 && InBlocks(blocks, t.Name) {
			n += m.tensorSpan(i)
		}
	}
	return n
}

// TableOnly reports whether the file holds nothing but the table: the last part of a split model, or a table that is
// passed to the engine as its own file.
func (m *Metadata) TableOnly() bool {
	for _, t := range m.Tensors {
		if !IsEngramTensor(t.Name) {
			return false
		}
	}
	return len(m.Tensors) > 0
}

// tensorSpan is the size of tensor i: from its type, or up to the next tensor when the type is unknown.
func (m *Metadata) tensorSpan(i int) int64 {
	t := m.Tensors[i]
	if t.Bytes > 0 {
		return int64(t.Bytes)
	}
	end := uint64(max(m.FileBytes-m.DataOffset, 0))
	for _, o := range m.Tensors {
		if o.Offset > t.Offset && o.Offset < end {
			end = o.Offset
		}
	}
	if end < t.Offset {
		return 0
	}
	return int64(end - t.Offset)
}

// TableBytes is the size of the table's tensors in this file.
func (m *Metadata) TableBytes() int64 {
	var n int64
	for i, t := range m.Tensors {
		if IsEngramTensor(t.Name) {
			n += m.tensorSpan(i)
		}
	}
	return n
}

// Truncated reports whether the file ends before its tensors do, for example during a download.
func (m *Metadata) Truncated() bool {
	room := uint64(max(m.FileBytes-m.DataOffset, 0))
	for _, t := range m.Tensors {
		if t.Offset > room || t.Bytes > room-t.Offset {
			return true
		}
	}
	return false
}
