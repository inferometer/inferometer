package modelsize

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/inferometer/inferometer/client/internal/gguf"
	"github.com/inferometer/inferometer/client/internal/maker"
)

var (
	errNotModel = errors.New("not a model file this client can measure")
	errPartial  = errors.New("the model is not complete on this disk")
)

// tableFile is an engram table that the engine was given as its own file.
type tableFile struct {
	path    string
	bytes   int64
	tensors int
}

// Measure returns the exact size of the model at path: a GGUF file (with every part of a split), a .strata or .basalt
// pack, or a folder with one safetensors or GGUF model. table, when not nil, is the engram table the engine was given
// as its own file; it replaces the one that belongs to the model.
func Measure(path string, table *tableFile) (Size, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return Size{}, err
	}
	if fi.IsDir() {
		p, gerr := onlyGGUF(path)
		s, err := measureSafetensors(path)
		switch {
		case gerr == nil && errors.Is(err, errNotModel):
			return measureGGUF(p, table)
		case gerr == nil:
			return Size{}, errNotModel // both kinds: nothing says which one was loaded
		}
		return s, err
	}
	magic, err := readHead(path, 8)
	if err != nil {
		return Size{}, err
	}
	switch {
	case string(magic[:4]) == "GGUF":
		return measureGGUF(path, table)
	case string(magic) == strataMagic:
		return measureStrata(path, table)
	case string(magic) == basaltMagic:
		return measureBasalt(path, table)
	}
	return Size{}, errNotModel
}

// readHead reads the first n bytes of a regular file. It refuses devices and pipes, which could block.
func readHead(path string, n int) ([]byte, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() || fi.Size() < int64(n) {
		return nil, errNotModel
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b := make([]byte, n)
	_, err = io.ReadFull(f, b)
	return b, err
}

// readTable returns the file as an engram table, or nil when it is something else.
func readTable(path string) (*tableFile, error) {
	head, err := readHead(path, 16)
	if err != nil {
		return nil, err
	}
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	switch {
	case string(head[:4]) == "GGUF":
		_, m, err := gguf.ReadFile(path)
		if err != nil || !m.TableOnly() || m.Truncated() {
			return nil, err
		}
		return &tableFile{path: path, bytes: fi.Size(), tensors: len(m.Tensors)}, nil
	case string(head[:8]) == strataMagic && binary.LittleEndian.Uint16(head[12:]) == strataEngramShard:
		return &tableFile{path: path, bytes: fi.Size()}, nil
	}
	return nil, nil
}

// ---- GGUF ----

var partRE = regexp.MustCompile(`^(.*)-(\d{5})-of-(\d{5})(\.gguf)$`)

// ggufParts lists the files of the model that path belongs to, in order.
func ggufParts(path string) ([]string, error) {
	m := partRE.FindStringSubmatch(filepath.Base(path))
	if m == nil {
		return []string{path}, nil
	}
	n, err := strconv.Atoi(m[3])
	if err != nil || n < 1 || n > 10000 {
		return nil, errNotModel
	}
	out := make([]string, n)
	for i := range out {
		out[i] = filepath.Join(filepath.Dir(path), fmt.Sprintf("%s-%05d-of-%s%s", m[1], i+1, m[3], m[4]))
	}
	return out, nil
}

func measureGGUF(path string, table *tableFile) (Size, error) {
	parts, err := ggufParts(path)
	if err != nil {
		return Size{}, err
	}
	var weights, engram int64
	tensors, declared := 0, int64(0)
	hasEngram, missing := false, false
	var metas []*gguf.Metadata
	var files []string // as the engine loaded them: with the separate table in the place of the model's own
	placed := false
	for i, p := range parts {
		_, m, err := gguf.ReadFile(p)
		if errors.Is(err, os.ErrNotExist) && i > 0 && table != nil {
			missing = true // fine only if the separate table is all that this part held; checked below
			files, placed = append(files, table.path), true
			continue
		}
		if errors.Is(err, os.ErrNotExist) && i > 0 {
			return Size{}, errPartial
		}
		if err != nil {
			return Size{}, err
		}
		if m.Truncated() {
			return Size{}, errPartial
		}
		if i == 0 {
			// Vision projectors, adapters and importance matrices are GGUF files too, but not the model.
			if t := m.String("general.type"); m.Arch == "" || m.Arch == "clip" || t != "" && t != "model" {
				return Size{}, errNotModel
			}
			hasEngram = gguf.DeclaresEngram(m.KV)
			declared, _ = m.Int("split.tensors.count")
			if n, ok := m.Int("split.count"); ok && n > 1 && int(n) != len(parts) && table == nil {
				return Size{}, errPartial // a part that was renamed: the others cannot be found
			}
		}
		if table != nil && m.TableOnly() {
			p, placed = table.path, true
		}
		files = append(files, p)
		tensors += len(m.Tensors)
		metas = append(metas, m)
	}
	if table != nil && !placed {
		files = append(files, table.path)
	}
	hasTable := false
	for _, m := range metas {
		switch {
		case !hasEngram:
			weights += m.FileBytes - m.DraftBytes()
		case m.TableOnly():
			hasTable = true
			engram += m.FileBytes
		default:
			n := m.TableBytes()
			hasTable = hasTable || n > 0
			engram += n
			weights += m.FileBytes - n - m.DraftBytes()
		}
	}
	if table != nil {
		if !hasTable {
			tensors += table.tensors
		}
		hasEngram, hasTable, engram = true, true, table.bytes
	}
	switch {
	case hasEngram && !hasTable:
		return Size{}, errPartial
	case declared > 0 && int64(tensors) != declared && (missing || len(parts) > 1):
		return Size{}, errPartial
	case missing && declared == 0:
		return Size{}, errPartial
	}
	return Size{WeightBytes: weights, EngramBytes: engram, FileName: fileName(parts[0]), Maker: maker.FromGGUF(metas[0].KV), files: &files}, nil
}

// blobRE matches the content-addressed names of the Ollama and Hugging Face stores, which name no model.
var blobRE = regexp.MustCompile(`^(sha256-)?[0-9a-f]{40,64}$`)

func fileName(path string) string {
	b := filepath.Base(path)
	if blobRE.MatchString(b) {
		return ""
	}
	return b
}

// onlyGGUF returns the one model in a folder. Several models are an error: nothing says which one was loaded.
func onlyGGUF(dir string) (string, error) {
	files, _ := filepath.Glob(filepath.Join(escape(dir), "*.gguf"))
	found := ""
	for _, f := range files {
		if m := partRE.FindStringSubmatch(filepath.Base(f)); m != nil && m[2] != "00001" {
			continue
		}
		_, meta, err := gguf.ReadFile(f)
		if err != nil {
			return "", err
		}
		if t := meta.String("general.type"); meta.Arch == "" || meta.Arch == "clip" || t != "" && t != "model" {
			continue
		}
		if found != "" {
			return "", errNotModel
		}
		found = f
	}
	if found == "" {
		return "", errNotModel
	}
	return found, nil
}

func escape(dir string) string {
	return strings.NewReplacer(`\`, `\\`, `*`, `\*`, `?`, `\?`, `[`, `\[`).Replace(dir)
}

// ---- .strata ----

// A .strata file starts with a magic, u32 flags, u16 profile and u16 section count. The engram table and the vision
// tower are files of their own with the same header and another profile (Strata, strata_layout.hpp).
const (
	strataMagic       = "STRATA\x00\x01"
	strataEngramShard = 2
	strataSections    = 6
	strataHeadBytes   = 0x20 + strataSections*64 + 32
)

func measureStrata(path string, table *tableFile) (Size, error) {
	h, err := readHead(path, strataHeadBytes)
	if err != nil {
		return Size{}, err
	}
	if profile := binary.LittleEndian.Uint16(h[12:]); profile > 1 || binary.LittleEndian.Uint16(h[14:]) != strataSections {
		return Size{}, errNotModel
	}
	fi, err := os.Stat(path)
	if err != nil {
		return Size{}, err
	}
	// The section table starts at 0x10, or at 0x20 in the 16 KiB layout. Each entry carries its own index, which tells
	// the two apart. The hash of the engram file follows the table; it is zero when the model has none.
	at := 0
	for _, off := range []int{0x10, 0x20} {
		good := true
		for i := range strataSections {
			e := h[off+i*64:]
			start, n := binary.LittleEndian.Uint64(e), binary.LittleEndian.Uint64(e[8:])
			good = good && binary.LittleEndian.Uint32(e[48:]) == uint32(i) &&
				(n == 0 || start <= uint64(fi.Size()) && n <= uint64(fi.Size())-start)
		}
		if good {
			at = off
			break
		}
	}
	if at == 0 {
		return Size{}, errPartial
	}
	needsTable := false
	for _, b := range h[at+strataSections*64:][:32] {
		needsTable = needsTable || b != 0
	}
	s := Size{WeightBytes: fi.Size(), FileName: fileName(path)}
	if table != nil {
		s.EngramBytes = table.bytes
	} else if needsTable {
		return Size{}, errPartial
	}
	return s, nil
}

// ---- .basalt ----

// A .basalt pack (Basalt, Tegel) is a table of named sections, optionally spread over NAME-01.basalt, NAME-02.basalt
// and so on (model_format.hpp). The weights are the tensors that the "meta" section lists plus the "experts" section.
// Everything else is left out: the engram table, a draft head ("mtp" and "dspark" tensors or sections), a vision projector, the tokenizer, and second copies of
// some weights in another layout ("dense", "hc8"), which would make the same quant look bigger than in other engines.
const (
	basaltMagic     = "BASALTMF"
	basaltHeader    = 64
	basaltEntry     = 128
	basaltPartEntry = 40
	basaltTable     = 64 << 10
	maxBasaltMeta   = 256 << 20
)

func measureBasalt(path string, table *tableFile) (Size, error) {
	h, err := readHead(path, basaltTable)
	if err != nil {
		return Size{}, err
	}
	le := binary.LittleEndian
	version, sections, part, extra := le.Uint32(h[8:]), int(le.Uint32(h[12:])), h[24], int(h[25])
	if version != 2 && version != 3 || part != 0 || basaltHeader+sections*basaltEntry+extra*basaltPartEntry > basaltTable {
		return Size{}, errNotModel
	}
	fi, err := os.Stat(path)
	if err != nil {
		return Size{}, err
	}
	if fi.Size() != int64(le.Uint64(h[16:])) {
		return Size{}, errPartial
	}
	files := []string{path}
	for i := range extra {
		stem, ok := strings.CutSuffix(path, "-01.basalt")
		if !ok {
			return Size{}, errPartial
		}
		p := fmt.Sprintf("%s-%02d.basalt", stem, i+2)
		fi, err := os.Stat(p)
		if err != nil || fi.Size() != int64(le.Uint64(h[basaltHeader+sections*basaltEntry+i*basaltPartEntry:])) {
			return Size{}, errPartial
		}
		files = append(files, p)
	}
	var engram, weights int64
	var meta struct {
		KV      map[string]any `json:"gguf_kv"`
		Tensors map[string]struct {
			Bytes int64 `json:"bytes"`
		} `json:"tensors"`
	}
	for i := range sections {
		e := h[basaltHeader+i*basaltEntry:][:basaltEntry]
		name, _, _ := strings.Cut(string(e[:64]), "\x00")
		off, n, in := int64(le.Uint64(e[64:])), int64(le.Uint64(e[72:])), int(e[112])
		if off < 0 || n < 0 || in >= len(files) {
			return Size{}, errNotModel
		}
		switch name {
		case "engram":
			engram += n
		case "experts":
			weights += n
		case "meta":
			if n > maxBasaltMeta {
				return Size{}, errNotModel
			}
			if err := readJSON(files[in], off, n, &meta); err != nil {
				return Size{}, err
			}
		}
	}
	declared := gguf.DeclaresEngram(meta.KV)
	draft := gguf.DraftBlocks(maps.Keys(meta.Tensors))
	var tensors, listed int64
	for name, t := range meta.Tensors {
		switch {
		case t.Bytes < 0:
			return Size{}, errNotModel
		case declared && gguf.IsEngramTensor(name):
			listed += t.Bytes
		case !gguf.InBlocks(draft, name) && !strings.HasPrefix(name, "mtp.") && !strings.HasPrefix(name, "dspark."):
			tensors += t.Bytes
		}
	}
	if tensors == 0 {
		return Size{}, errNotModel // a pack that holds only a draft head, or one without a tensor list
	}
	weights += tensors
	if engram == 0 { // most packs keep the table among the other tensors
		engram = listed
	}
	if table != nil {
		engram = table.bytes
	} else if declared && engram == 0 {
		return Size{}, errPartial
	}
	if weights < 0 || engram < 0 {
		return Size{}, errNotModel
	}
	return Size{WeightBytes: weights, EngramBytes: engram, FileName: fileName(path)}, nil
}

func readJSON(path string, off, n int64, v any) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return json.NewDecoder(io.NewSectionReader(f, off, n)).Decode(v)
}

// ---- safetensors ----

const maxJSON = 256 << 20

var (
	seriesRE = regexp.MustCompile(`^(.*)-(\d{5})-of-(\d{5})\.safetensors$`)
	// stTableRE matches the engram tables in the checkpoints that have one: Qwen4 (ngram_embedding.shard_N), Hy4
	// (engram_layer.multi_head_embedding.embedding) and DeepSeek (engram.embed).
	stTableRE = regexp.MustCompile(`\.ngram_embedding\.|\.engram(_layer)?\.(multi_head_embedding\.)?embed(ding)?\.`)
	// stDeclaresRE matches the config.json keys of the same models.
	stDeclaresRE = regexp.MustCompile(`"(heads_per_ngram|split_ngram_parts|engram_\w+)"`)
)

// measureSafetensors adds up the shards that model.safetensors.index.json lists. Without an index the folder must hold
// model.safetensors or one complete numbered series; anything else could count a second copy or an unrelated file, such
// as an audio codec.
func measureSafetensors(dir string) (Size, error) {
	var idx struct {
		Map map[string]string `json:"weight_map"`
	}
	files := map[string]bool{} // file name -> has engram tensors, or may have
	b, err := readSmall(filepath.Join(dir, "model.safetensors.index.json"))
	switch {
	case err == nil:
		if err := json.Unmarshal(b, &idx); err != nil || len(idx.Map) == 0 {
			return Size{}, errNotModel
		}
		for tensor, f := range idx.Map {
			if f != filepath.Base(f) {
				return Size{}, errNotModel
			}
			files[f] = files[f] || stTableRE.MatchString(tensor)
		}
	case errors.Is(err, os.ErrNotExist):
		m, _ := filepath.Glob(filepath.Join(escape(dir), "*.safetensors"))
		for _, f := range m {
			files[filepath.Base(f)] = true
		}
		if !(len(m) == 1 && files["model.safetensors"]) && !completeSeries(files) {
			return Size{}, errNotModel
		}
	default:
		return Size{}, err
	}
	var total, engram int64
	for f, look := range files {
		p := filepath.Join(dir, f)
		fi, err := os.Stat(p)
		if err != nil {
			return Size{}, errPartial
		}
		total += fi.Size()
		if look {
			n, err := safetensorsTable(p, fi.Size())
			if err != nil {
				return Size{}, err
			}
			engram += n
		}
	}
	if engram == 0 {
		if cfg, err := readSmall(filepath.Join(dir, "config.json")); err == nil && stDeclaresRE.Match(cfg) {
			return Size{}, errPartial // the table exists but is not recognised here
		}
	}
	if total <= engram {
		return Size{}, errNotModel
	}
	return Size{WeightBytes: total - engram, EngramBytes: engram}, nil
}

func completeSeries(files map[string]bool) bool {
	stem, count := "", ""
	for f := range files {
		m := seriesRE.FindStringSubmatch(f)
		if m == nil || stem != "" && (m[1] != stem || m[3] != count) {
			return false
		}
		stem, count = m[1], m[3]
	}
	n, err := strconv.Atoi(count)
	return err == nil && n == len(files)
}

func readSmall(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, maxJSON+1))
	if err == nil && len(b) > maxJSON {
		return nil, errNotModel
	}
	return b, err
}

// safetensorsTable returns the bytes of the engram tensors in one shard, from its JSON header.
func safetensorsTable(path string, size int64) (int64, error) {
	b, err := readHead(path, 8)
	if err != nil {
		return 0, err
	}
	n := binary.LittleEndian.Uint64(b)
	if n > maxJSON || int64(n) > size-8 {
		return 0, errNotModel
	}
	var h map[string]struct {
		Offsets []int64 `json:"data_offsets"`
	}
	if err := readJSON(path, 8, int64(n), &h); err != nil {
		return 0, err
	}
	var table, end int64
	for name, t := range h {
		if len(t.Offsets) != 2 || t.Offsets[1] < t.Offsets[0] || t.Offsets[0] < 0 {
			if name == "__metadata__" {
				continue
			}
			return 0, errNotModel
		}
		end = max(end, t.Offsets[1])
		if stTableRE.MatchString(name) {
			table += t.Offsets[1] - t.Offsets[0]
		}
	}
	if 8+int64(n)+end > size {
		return 0, errPartial
	}
	return table, nil
}
