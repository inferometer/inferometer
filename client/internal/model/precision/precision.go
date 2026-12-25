// Package precision determines the weight precision of a local safetensors model
// directory without reading any tensor data. It reads config.json (torch_dtype /
// quantization_config) and the JSON header of a safetensors shard, then maps the
// result to the catalog's quant strings (data/quant_classes.yaml).
//
// The mapping is deliberately conservative: an unrecognized or under-specified
// quantization configuration yields "" instead of a guess, so a run lands in
// "precision not recorded" rather than in the wrong weighted lane.
package precision

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Result is what the reader could establish. Empty Quant/Class mean unknown.
type Result struct {
	Quant  string // catalog quant string, e.g. BF16, FP16, FP8, AWQ, GPTQ-INT4
	Class  string // catalog quant class: bf16, fp16, fp8, q8, 4bit, ...
	Source string // where Quant came from: config.quantization_config, config.torch_dtype, header
	Tensor string // representative tensor used for a header-derived result
}

// Limits guarding against malformed or malicious files.
const (
	maxConfigBytes = 16 << 20 // config.json is normally a few KiB
	maxHeaderBytes = 128 << 20
)

type config struct {
	TorchDtype string       `json:"torch_dtype"`
	Dtype      string       `json:"dtype"`
	TextConfig *config      `json:"text_config"`
	Quant      *quantConfig `json:"quantization_config"`
}

type quantConfig struct {
	QuantMethod string `json:"quant_method"`
	Bits        int    `json:"bits"`
	Fmt         string `json:"fmt"`
	QuantAlgo   string `json:"quant_algo"`
	LoadIn8bit  bool   `json:"load_in_8bit"` // bitsandbytes
	// Format is compressed-tensors' packing label, e.g. "pack-quantized".
	Format string `json:"format"`
	// ConfigGroups is compressed-tensors' per-group scheme.
	ConfigGroups map[string]struct {
		Weights struct {
			NumBits  int    `json:"num_bits"`
			Type     string `json:"type"`
			Strategy string `json:"strategy"`
		} `json:"weights"`
	} `json:"config_groups"`
}

type tensorInfo struct {
	Dtype       string  `json:"dtype"`
	Shape       []int64 `json:"shape"`
	DataOffsets []int64 `json:"data_offsets"`
}

type strEntry struct {
	Rank int
	Name string
}

// IsSafetensorsDir reports whether dir is a directory containing at least one
// safetensors shard. It is the cheap shape check callers should do before
// treating a probe-reported path as a local model directory.
func IsSafetensorsDir(dir string) bool {
	if dir == "" {
		return false
	}
	fi, err := os.Stat(dir)
	if err != nil || !fi.IsDir() {
		return false
	}
	m, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	return len(m) > 0
}

// Detect inspects dir (a safetensors model directory) and returns its precision.
// An error is returned only when dir cannot be read; unknown precision is not an error.
func Detect(dir string) (Result, error) {
	fi, err := os.Stat(dir)
	if err != nil {
		return Result{}, err
	}
	if !fi.IsDir() {
		return Result{}, fmt.Errorf("precision: %s is not a directory", dir)
	}
	cfg, cfgErr := readConfig(dir)
	if cfgErr != nil && !os.IsNotExist(cfgErr) {
		return Result{}, cfgErr
	}
	if firstQuant(cfg) == nil {
		if qc := sidecarQuant(dir); qc != nil {
			if cfg == nil {
				cfg, cfgErr = &config{}, nil
			}
			cfg.Quant = qc
		}
	}
	if r, ok := fromConfig(cfg); ok {
		return r, nil
	}
	if cfgErr != nil {
		// config.json missing is fine: the header alone can identify plain bf16/fp16/fp8.
		cfg = nil
	}
	// A quantization_config that is present but not understood is ambiguous: the
	// header of a packed checkpoint describes storage (I32, U8, ...), not the
	// effective precision, so do not fall through to it.
	if qc := firstQuant(cfg); qc != nil && strings.TrimSpace(qc.QuantMethod) != "" {
		return Result{}, nil
	}

	r, err := fromHeader(dir)
	if err != nil {
		return Result{}, err
	}
	if r.Quant == "" && cfg != nil {
		// Some configs carry only torch_dtype, with no shard header (or a header
		// whose representative tensor is not a floating-point weight).
		if q, class, ok := quantFromDtype(firstDtype(cfg)); ok {
			return Result{Quant: q, Class: class, Source: "config.torch_dtype"}, nil
		}
	}
	return r, nil
}

func readConfig(dir string) (*config, error) {
	p := filepath.Join(dir, "config.json")
	f, err := os.Open(p)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, maxConfigBytes+1))
	if err != nil {
		return nil, fmt.Errorf("precision: read config.json: %w", err)
	}
	if len(b) > maxConfigBytes {
		return nil, fmt.Errorf("precision: config.json exceeds %d bytes", maxConfigBytes)
	}
	var c config
	if err := json.Unmarshal(b, &c); err != nil {
		return nil, fmt.Errorf("precision: parse config.json: %w", err)
	}
	return &c, nil
}

// sidecarQuant reads the quantization from the files some tools write next to config.json instead of into it. In those
// folders torch_dtype still names the precision of the original weights. nil = no such file, or no quantized weights.
func sidecarQuant(dir string) *quantConfig {
	read := func(name string, v any) bool {
		f, err := os.Open(filepath.Join(dir, name))
		if err != nil {
			return false
		}
		defer f.Close()
		return json.NewDecoder(io.LimitReader(f, maxConfigBytes)).Decode(v) == nil
	}
	var modelopt struct {
		Quantization struct {
			QuantAlgo string `json:"quant_algo"`
		} `json:"quantization"`
	}
	if read("hf_quant_config.json", &modelopt) && modelopt.Quantization.QuantAlgo != "" {
		return &quantConfig{QuantMethod: "modelopt", QuantAlgo: modelopt.Quantization.QuantAlgo}
	}
	var gptq struct { // AutoGPTQ
		Bits int `json:"bits"`
	}
	if read("quantize_config.json", &gptq) && gptq.Bits > 0 {
		return &quantConfig{QuantMethod: "gptq", Bits: gptq.Bits}
	}
	return nil
}

func firstDtype(c *config) string {
	for c != nil {
		if s := strings.TrimSpace(c.TorchDtype); s != "" {
			return s
		}
		if s := strings.TrimSpace(c.Dtype); s != "" {
			return s
		}
		c = c.TextConfig
	}
	return ""
}

func firstQuant(c *config) *quantConfig {
	for c != nil {
		if c.Quant != nil {
			return c.Quant
		}
		c = c.TextConfig
	}
	return nil
}

// fromConfig maps an explicit quantization_config or dtype to a catalog string.
func fromConfig(c *config) (Result, bool) {
	if c == nil {
		return Result{}, false
	}
	qc := firstQuant(c)
	if qc == nil {
		q, class, ok := quantFromDtype(firstDtype(c))
		if !ok {
			return Result{}, false
		}
		return Result{Quant: q, Class: class, Source: "config.torch_dtype"}, true
	}
	q, ok := quantFromQuantConfig(qc)
	if !ok {
		return Result{}, false
	}
	class := classOf(q)
	if class == "" {
		return Result{}, false
	}
	return Result{Quant: q, Class: class, Source: "config.quantization_config"}, true
}

func quantFromQuantConfig(qc *quantConfig) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(qc.QuantMethod)) {
	case "awq":
		return "AWQ", true
	case "gptq":
		switch qc.Bits {
		case 0, 4:
			return "GPTQ", true
		case 8:
			return "GPTQ-INT8", true
		default:
			return "", false
		}
	case "bitsandbytes":
		// load_in_8bit is unambiguous; 4-bit NF4 has no catalog class, and guessing
		// "4bit" from a quant method alone would mislabel the weight format.
		if qc.Bits == 8 || qc.LoadIn8bit {
			return "INT8", true
		}
		return "", false
	case "fp8":
		return fp8Name(qc.Fmt), true
	case "modelopt":
		switch strings.ToLower(strings.TrimSpace(qc.QuantAlgo)) {
		case "fp8", "fp8_e5m2":
			return "FP8", true
		case "fp8_e4m3", "fp8_e4m3fn":
			return "FP8_E4M3", true
		case "nvfp4":
			return "NVFP4", true
		case "mxfp4", "mxfp4_block_scaling":
			return "MXFP4", true
		}
		return "", false
	case "mxfp4":
		return "MXFP4", true
	case "nvfp4":
		return "NVFP4", true
	case "compressed-tensors", "compressed_tensors":
		return compressedTensors(qc)
	default:
		return "", false
	}
}

func compressedTensors(qc *quantConfig) (string, bool) {
	f := strings.ToLower(qc.Format)
	switch {
	case strings.Contains(f, "nvfp4"):
		return "NVFP4", true
	case strings.Contains(f, "mxfp4"):
		return "MXFP4", true
	case strings.Contains(f, "fp8"):
		return fp8Name(f), true
	}
	// A uniform int8 group is INT8; any other packed int scheme is ambiguous
	// (there is no generic safetensors INT4 catalog entry).
	var bits int
	var typ string
	seen := false
	for _, g := range qc.ConfigGroups {
		if !seen {
			bits, typ, seen = g.Weights.NumBits, strings.ToLower(g.Weights.Type), true
		}
		if g.Weights.NumBits != bits || strings.ToLower(g.Weights.Type) != typ {
			return "", false
		}
	}
	if !seen {
		return "", false
	}
	switch {
	case bits == 8 && typ == "int":
		return "INT8", true
	case bits == 8 && typ == "float":
		// 8-bit float is FP8; the group does not usually name e4m3 vs e5m2.
		return fp8Name(f), true
	}
	return "", false
}

func fp8Name(s string) string {
	s = strings.ToLower(s)
	switch {
	case strings.Contains(s, "e4m3"):
		return "FP8_E4M3"
	default:
		// e5m2 and an unspecified FP8 scheme share the catalog's generic FP8.
		return "FP8"
	}
}

// quantFromDtype maps a torch/safetensors dtype name to a catalog quant string.
func quantFromDtype(dtype string) (quant, class string, ok bool) {
	switch strings.ToLower(strings.TrimSpace(dtype)) {
	case "bf16", "bfloat16":
		return "BF16", "bf16", true
	case "f16", "fp16", "float16", "half":
		return "FP16", "fp16", true
	case "f8_e4m3", "f8e4m3", "fp8_e4m3", "float8_e4m3fn", "float8_e4m3fnuz":
		return "FP8_E4M3", "fp8", true
	case "f8_e5m2", "f8e5m2", "fp8_e5m2", "float8_e5m2", "float8_e5m2fnuz", "fp8":
		return "FP8", "fp8", true
	case "i8", "int8":
		return "INT8", "q8", true
	default:
		// F32/F64, packed ints (I32/U8) and unknown names do not identify a
		// catalog quant class for safetensors.
		return "", "", false
	}
}

// classOf mirrors data/quant_classes.yaml for the safetensors entries this
// package can emit.
func classOf(q string) string {
	switch q {
	case "BF16":
		return "bf16"
	case "FP16":
		return "fp16"
	case "FP8", "FP8_E4M3":
		return "fp8"
	case "INT8", "GPTQ-INT8":
		return "q8"
	case "AWQ", "AWQ-INT4", "GPTQ", "GPTQ-INT4", "MXFP4", "NVFP4":
		return "4bit"
	}
	return ""
}

// fromHeader reads a representative tensor's storage dtype from a shard header.
func fromHeader(dir string) (Result, error) {
	shard, want := chooseShard(dir)
	if shard == "" {
		return Result{}, nil
	}
	header, err := readHeader(filepath.Join(dir, shard))
	if err != nil {
		return Result{}, err
	}
	// A packed checkpoint without a usable quantization_config cannot be
	// classified from the storage dtype of its embedding (often BF16/F16 while
	// the transformer weights are 4-bit). AWQ/GPTQ and friends are only reported
	// through the explicit config path above.
	if hasPackedWeights(header) {
		return Result{}, nil
	}
	name, dtype := representative(header, want)
	if dtype == "" {
		return Result{}, nil
	}
	q, class, ok := quantFromDtype(dtype)
	if !ok {
		return Result{}, nil
	}
	return Result{Quant: q, Class: class, Source: "header", Tensor: name}, nil
}

// chooseShard returns the shard to read and the tensor name to prefer, using
// model.safetensors.index.json when present. Without an index it returns the
// lexicographically first shard.
func chooseShard(dir string) (shard, prefer string) {
	files, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if len(files) == 0 {
		return "", ""
	}
	sort.Strings(files)
	// The index maps every tensor to its shard; use it to reach the embedding or
	// lm_head even when they are not in the first shard.
	if b, err := os.ReadFile(filepath.Join(dir, "model.safetensors.index.json")); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if json.Unmarshal(b, &idx) == nil {
			best := strEntry{Rank: 1 << 30}
			for name := range idx.WeightMap {
				if r := tensorRank(name); r < best.Rank || r == best.Rank && name < best.Name {
					best = strEntry{Rank: r, Name: name}
				}
			}
			if best.Name != "" {
				file := filepath.Base(idx.WeightMap[best.Name])
				if _, err := os.Stat(filepath.Join(dir, file)); err == nil {
					return file, best.Name
				}
			}
		}
	}
	return filepath.Base(files[0]), ""
}

func readHeader(path string) (map[string]tensorInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var n uint64
	if err := binary.Read(f, binary.LittleEndian, &n); err != nil {
		return nil, fmt.Errorf("precision: read %s header length: %w", filepath.Base(path), err)
	}
	if n == 0 || n > maxHeaderBytes {
		return nil, fmt.Errorf("precision: %s header length %d out of range", filepath.Base(path), n)
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(f, b); err != nil {
		return nil, fmt.Errorf("precision: read %s header: %w", filepath.Base(path), err)
	}
	var h map[string]tensorInfo
	if err := json.Unmarshal(b, &h); err != nil {
		return nil, fmt.Errorf("precision: parse %s header: %w", filepath.Base(path), err)
	}
	return h, nil
}

// representative picks the preferred tensor (embedding / lm_head when present)
// or the lexicographically first tensor with a dtype.
func representative(h map[string]tensorInfo, prefer string) (name, dtype string) {
	if ti, ok := h[prefer]; ok && ti.Dtype != "" && prefer != "__metadata__" {
		return prefer, ti.Dtype
	}
	best := strEntry{Rank: 1 << 30, Name: "\xff"}
	for n, ti := range h {
		if n == "__metadata__" || ti.Dtype == "" {
			continue
		}
		r := tensorRank(n)
		if r < best.Rank || r == best.Rank && n < best.Name {
			best = strEntry{Rank: r, Name: n}
		}
	}
	if best.Name == "\xff" {
		return "", ""
	}
	return best.Name, h[best.Name].Dtype
}

func tensorRank(name string) int {
	l := strings.ToLower(name)
	switch {
	case strings.Contains(l, "embed_tokens"):
		return 0
	case strings.Contains(l, "lm_head"):
		return 1
	case strings.Contains(l, "tok_embeddings"), strings.Contains(l, "word_embeddings"), strings.Contains(l, ".wte."):
		return 2
	default:
		return 100
	}
}

// hasPackedWeights reports tensor names or dtypes that identify a packed quant
// checkpoint (AWQ/GPTQ/compressed-tensors/HF bitsandbytes).
func hasPackedWeights(h map[string]tensorInfo) bool {
	for name, ti := range h {
		l := strings.ToLower(name)
		for _, suffix := range []string{".qweight", ".qzeros", ".scales", ".weight_packed", ".weight_zero_point", ".weight_scale", ".weight_scale_inv", ".absmax"} {
			if strings.HasSuffix(l, suffix) {
				return true
			}
		}
		switch strings.ToUpper(ti.Dtype) {
		case "I32", "U32":
			// Packed sub-byte weights or zero-points. Plain models store integer
			// tensors as I64 in tokenizer/position metadata, not as I32 weights.
			return true
		}
	}
	return false
}
