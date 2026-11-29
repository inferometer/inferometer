package gguf

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
)

// Limits guarding against malicious headers.
const (
	maxKVCount     = 1 << 20
	maxTensorCount = 1 << 20
	maxStringLen   = 1 << 28 // 256 MiB: longest string we will even skip
	maxKeepString  = 1 << 20 // longest string we keep in memory
	maxKeepArray   = 1024    // arrays longer than this are summarised, not stored
	maxDims        = 8
	maxNameLen     = 1 << 16
	maxArrayDepth  = 4
	windowSize     = 64 << 10
)

// ErrFormat is wrapped by all parse errors caused by bad file content.
var ErrFormat = errors.New("gguf: invalid file")

func bad(format string, a ...any) error {
	return fmt.Errorf("%w: %s", ErrFormat, fmt.Sprintf(format, a...))
}

// reader is a windowed sequential reader over an io.ReaderAt that can skip
// arbitrarily far without touching the skipped bytes.
type reader struct {
	ra   io.ReaderAt
	size int64
	pos  int64
	win  []byte
	base int64 // file offset of win[0]
}

func (r *reader) peek(n int) ([]byte, error) {
	if n > windowSize {
		return nil, bad("internal: peek too large")
	}
	if r.pos < 0 || r.pos+int64(n) > r.size {
		return nil, bad("truncated file (need %d bytes at offset %d, size %d)", n, r.pos, r.size)
	}
	off := r.pos - r.base
	if r.win != nil && off >= 0 && off+int64(n) <= int64(len(r.win)) {
		return r.win[off : off+int64(n)], nil
	}
	want := int64(windowSize)
	if r.pos+want > r.size {
		want = r.size - r.pos
	}
	if r.win == nil {
		r.win = make([]byte, windowSize)
	}
	buf := r.win[:want]
	got, err := r.ra.ReadAt(buf, r.pos)
	if int64(got) < int64(n) {
		if err == nil || err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		r.win = nil
		return nil, fmt.Errorf("%w: read: %v", ErrFormat, err)
	}
	r.win = buf[:got]
	r.base = r.pos
	return r.win[:n], nil
}

func (r *reader) skip(n uint64) error {
	if n > uint64(r.size) || r.pos+int64(n) > r.size {
		return bad("skip past end of file")
	}
	r.pos += int64(n)
	return nil
}

func (r *reader) u32() (uint32, error) {
	b, err := r.peek(4)
	if err != nil {
		return 0, err
	}
	r.pos += 4
	return binary.LittleEndian.Uint32(b), nil
}

func (r *reader) u64() (uint64, error) {
	b, err := r.peek(8)
	if err != nil {
		return 0, err
	}
	r.pos += 8
	return binary.LittleEndian.Uint64(b), nil
}

// str reads a GGUF string. If keep is false the bytes are skipped and "" returned.
func (r *reader) str(keep bool, limit uint64) (string, error) {
	n, err := r.u64()
	if err != nil {
		return "", err
	}
	if n > maxStringLen || n > limit && keep {
		return "", bad("string length %d exceeds limit", n)
	}
	if !keep {
		return "", r.skip(n)
	}
	if r.pos+int64(n) > r.size {
		return "", bad("truncated string")
	}
	if n <= windowSize {
		b, err := r.peek(int(n))
		if err != nil {
			return "", err
		}
		r.pos += int64(n)
		return string(b), nil
	}
	b := make([]byte, n)
	if _, err := r.ra.ReadAt(b, r.pos); err != nil && !(err == io.EOF) {
		return "", fmt.Errorf("%w: read: %v", ErrFormat, err)
	}
	r.pos += int64(n)
	return string(b), nil
}

// GGUF metadata value types.
const (
	vUint8 = iota
	vInt8
	vUint16
	vInt16
	vUint32
	vInt32
	vFloat32
	vBool
	vString
	vArray
	vUint64
	vInt64
	vFloat64
)

func scalarSize(t uint32) int {
	switch t {
	case vUint8, vInt8, vBool:
		return 1
	case vUint16, vInt16:
		return 2
	case vUint32, vInt32, vFloat32:
		return 4
	case vUint64, vInt64, vFloat64:
		return 8
	}
	return 0
}

// ArraySummary stands in for arrays too long to store (e.g. tokenizer vocab).
type ArraySummary struct {
	ElemType uint32
	Len      uint64
}

func (r *reader) scalar(t uint32) (any, error) {
	n := scalarSize(t)
	b, err := r.peek(n)
	if err != nil {
		return nil, err
	}
	r.pos += int64(n)
	switch t {
	case vUint8:
		return uint64(b[0]), nil
	case vInt8:
		return int64(int8(b[0])), nil
	case vBool:
		return b[0] != 0, nil
	case vUint16:
		return uint64(binary.LittleEndian.Uint16(b)), nil
	case vInt16:
		return int64(int16(binary.LittleEndian.Uint16(b))), nil
	case vUint32:
		return uint64(binary.LittleEndian.Uint32(b)), nil
	case vInt32:
		return int64(int32(binary.LittleEndian.Uint32(b))), nil
	case vFloat32:
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(b))), nil
	case vUint64:
		return binary.LittleEndian.Uint64(b), nil
	case vInt64:
		return int64(binary.LittleEndian.Uint64(b)), nil
	default: // vFloat64
		return math.Float64frombits(binary.LittleEndian.Uint64(b)), nil
	}
}

func (r *reader) value(t uint32, depth int) (any, error) {
	switch {
	case t == vString:
		return r.str(true, maxKeepString)
	case t == vArray:
		if depth >= maxArrayDepth {
			return nil, bad("arrays nested too deeply")
		}
		et, err := r.u32()
		if err != nil {
			return nil, err
		}
		n, err := r.u64()
		if err != nil {
			return nil, err
		}
		return r.array(et, n, depth+1)
	case t <= vFloat64 && scalarSize(t) > 0:
		return r.scalar(t)
	}
	return nil, bad("unknown value type %d", t)
}

func (r *reader) array(et uint32, n uint64, depth int) (any, error) {
	if n > uint64(r.size) { // every element needs >= 1 byte (strings >= 8)
		return nil, bad("array length %d exceeds file size", n)
	}
	if sz := scalarSize(et); sz > 0 {
		if n > maxKeepArray {
			if err := r.skip(n * uint64(sz)); err != nil { // n<=size so no overflow into negative
				return nil, err
			}
			return ArraySummary{et, n}, nil
		}
	} else if et != vString && et != vArray {
		return nil, bad("unknown array element type %d", et)
	}
	if n <= maxKeepArray {
		out := make([]any, 0, n)
		for i := uint64(0); i < n; i++ {
			v, err := r.value(et, depth)
			if err != nil {
				return nil, err
			}
			out = append(out, v)
		}
		return out, nil
	}
	// Large string/array-of-array: walk (reading only length prefixes), keep nothing.
	for i := uint64(0); i < n; i++ {
		switch et {
		case vString:
			if _, err := r.str(false, 0); err != nil {
				return nil, err
			}
		default:
			if _, err := r.value(et, depth); err != nil {
				return nil, err
			}
		}
	}
	return ArraySummary{et, n}, nil
}
