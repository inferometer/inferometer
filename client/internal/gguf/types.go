package gguf

// GGMLType is the ggml tensor type enum as stored in GGUF tensor infos.
type GGMLType uint32

// Type is one row of the ggml type table.
type Type struct {
	Name      string
	BlockSize int64 // elements per block
	TypeSize  int64 // bytes per block
	// Unsure marks entries whose enum number or layout could not be verified
	// against ggml.h with certainty.
	Unsure bool
}

// Enum numbers follow ggml.h (enum ggml_type). Removed legacy types (Q4_2=4,
// Q4_3=5, Q4_0_4_4..Q4_0_8_8=31..33, IQ4_NL_4_4..8_8=36..38) are intentionally
// absent: files containing them yield an "unknown type" error.
var typeTable = map[GGMLType]Type{
	0:  {"F32", 1, 4, false},
	1:  {"F16", 1, 2, false},
	2:  {"Q4_0", 32, 18, false},
	3:  {"Q4_1", 32, 20, false},
	6:  {"Q5_0", 32, 22, false},
	7:  {"Q5_1", 32, 24, false},
	8:  {"Q8_0", 32, 34, false},
	9:  {"Q8_1", 32, 36, false},
	10: {"Q2_K", 256, 84, false},
	11: {"Q3_K", 256, 110, false},
	12: {"Q4_K", 256, 144, false},
	13: {"Q5_K", 256, 176, false},
	14: {"Q6_K", 256, 210, false},
	15: {"Q8_K", 256, 292, false},
	16: {"IQ2_XXS", 256, 66, false},
	17: {"IQ2_XS", 256, 74, false},
	18: {"IQ3_XXS", 256, 98, false},
	19: {"IQ1_S", 256, 50, false},
	20: {"IQ4_NL", 32, 18, false},
	21: {"IQ3_S", 256, 110, false},
	22: {"IQ2_S", 256, 82, false},
	23: {"IQ4_XS", 256, 136, false},
	24: {"I8", 1, 1, false},
	25: {"I16", 1, 2, false},
	26: {"I32", 1, 4, false},
	27: {"I64", 1, 8, false},
	28: {"F64", 1, 8, false},
	29: {"IQ1_M", 256, 56, false},
	30: {"BF16", 1, 2, false},
	34: {"TQ1_0", 256, 54, false},
	35: {"TQ2_0", 256, 66, false},
	39: {"MXFP4", 32, 17, false},
	// NVFP4: enum 40 and the 64-element/36-byte block (4x UE4M3 scales + 32
	// bytes of nibbles) are from memory of recent ggml; verify before relying.
	40: {"NVFP4", 64, 36, true},
	// PrismML ternary types (ggml.h in the PrismML fork): Q1_0 packs 128
	// ternary weights into 16 bytes plus a 2-byte scale; Q2_0 packs 64 into
	// 16 bytes plus a 2-byte scale.
	41: {"Q1_0", 128, 18, false},
	42: {"Q2_0", 64, 18, false},
}

// Lookup returns the type table entry.
func (t GGMLType) Lookup() (Type, bool) { v, ok := typeTable[t]; return v, ok }

// String returns the ggml type name, or "UNKNOWN(n)".
func (t GGMLType) String() string {
	if v, ok := typeTable[t]; ok {
		return v.Name
	}
	return "UNKNOWN(" + itoa(int64(t)) + ")"
}

func itoa(n int64) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}

// BytesPerElement returns the average bytes per element for the type.
func (t Type) BytesPerElement() float64 { return float64(t.TypeSize) / float64(t.BlockSize) }

// RowBytes returns the byte size of a row of n elements (n rounded up to whole blocks).
func (t Type) RowBytes(n uint64) uint64 {
	bs := uint64(t.BlockSize)
	return (n + bs - 1) / bs * uint64(t.TypeSize)
}

// KVTypeBytes returns bytes per element for a KV cache type name such as
// "f16", "q8_0", "q4_0" (case-insensitive). Unknown names return 2 (f16).
func KVTypeBytes(name string) float64 {
	up := []byte(name)
	for i, c := range up {
		if c >= 'a' && c <= 'z' {
			up[i] = c - 32
		}
	}
	for _, t := range typeTable {
		if t.Name == string(up) {
			return t.BytesPerElement()
		}
	}
	return 2
}

// fileTypes maps general.file_type (enum llama_ftype) to the quant name
// (the "MOSTLY_" prefix stripped). Removed values (5, 6, 33-35) are absent.
var fileTypes = map[int64]string{
	0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_1_SOME_F16",
	7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M",
	13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M",
	18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
	23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
	28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
	36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE",
}

// FileTypeName returns the quant label for a general.file_type value, or "".
func FileTypeName(v int64) string { return fileTypes[v] }
