package modelsize

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/gguf"
)

type tensor struct {
	name string
	n    uint64 // F32 elements
}

// ggufFile builds a GGUF v3 file with F32 tensors and their data. Values are strings or uint32.
func ggufFile(kv map[string]any, ts ...tensor) []byte {
	var b bytes.Buffer
	le := func(v any) { _ = binary.Write(&b, binary.LittleEndian, v) }
	str := func(s string) { le(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	le(uint32(3))
	le(uint64(len(ts)))
	le(uint64(len(kv)))
	for k, v := range kv {
		str(k)
		switch v := v.(type) {
		case string:
			le(uint32(8))
			str(v)
		case int:
			le(uint32(4))
			le(uint32(v))
		}
	}
	var off uint64
	for _, t := range ts {
		str(t.name)
		le(uint32(1))
		le(t.n)
		le(uint32(0))
		le(off)
		off += (t.n*4 + 31) / 32 * 32
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(make([]byte, off))
	return b.Bytes()
}

func strataFile(profile uint16, tableHash byte, extra int) []byte {
	b := make([]byte, 4096+extra)
	copy(b, strataMagic)
	binary.LittleEndian.PutUint16(b[12:], profile)
	binary.LittleEndian.PutUint16(b[14:], strataSections)
	for i := range strataSections {
		binary.LittleEndian.PutUint32(b[0x10+i*64+48:], uint32(i))
	}
	binary.LittleEndian.PutUint64(b[0x10:], 4096)
	binary.LittleEndian.PutUint64(b[0x18:], uint64(extra))
	b[0x10+strataSections*64] = tableHash
	return b
}

type section struct {
	name string
	data []byte
}

func basaltFile(secs ...section) []byte {
	b := make([]byte, basaltTable)
	copy(b, basaltMagic)
	le := binary.LittleEndian
	le.PutUint32(b[8:], 2)
	le.PutUint32(b[12:], uint32(len(secs)))
	for i, s := range secs {
		e := b[basaltHeader+i*basaltEntry:]
		copy(e, s.name)
		le.PutUint64(e[64:], uint64(len(b)))
		le.PutUint64(e[72:], uint64(len(s.data)))
		b = append(b, s.data...)
	}
	le.PutUint64(b[16:], uint64(len(b)))
	return b
}

func shard(tensors map[string]int64) []byte {
	h, off := map[string]any{"__metadata__": map[string]string{"format": "pt"}}, int64(0)
	for name, n := range tensors {
		h[name] = map[string]any{"dtype": "U8", "shape": []int64{n}, "data_offsets": []int64{off, off + n}}
		off += n
	}
	j, _ := json.Marshal(h)
	return append(append(binary.LittleEndian.AppendUint64(nil, uint64(len(j))), j...), make([]byte, off)...)
}

func write(t *testing.T, dir, name string, b []byte) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func bytesOf(t *testing.T, paths ...string) int64 {
	t.Helper()
	var n int64
	for _, p := range paths {
		fi, err := os.Stat(p)
		if err != nil {
			t.Fatal(err)
		}
		n += fi.Size()
	}
	return n
}

var (
	plain  = map[string]any{"general.architecture": "llama", "general.type": "model"}
	engram = map[string]any{"general.architecture": "qwen4exp", "qwen4exp.ple.ngram_size": 3}
	table  = tensor{"per_layer_token_embd.weight", 1000}
)

func with(m map[string]any, kv ...any) map[string]any {
	out := map[string]any{}
	for k, v := range m {
		out[k] = v
	}
	for i := 0; i < len(kv); i += 2 {
		out[kv[i].(string)] = kv[i+1]
	}
	return out
}

func TestMeasure(t *testing.T) {
	w := tensor{"blk.0.ffn_up.weight", 500}
	cases := []struct {
		name  string
		build func(t *testing.T, dir string) (path string, tab *tableFile, want Size)
		fails bool
	}{
		{name: "one GGUF", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			p := write(t, d, "m-Q4_K_M.gguf", ggufFile(plain, w))
			return p, nil, Size{WeightBytes: bytesOf(t, p), FileName: "m-Q4_K_M.gguf"}
		}},
		{name: "split GGUF counts every part, whichever part is named", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			a := write(t, d, "m-00001-of-00003.gguf", ggufFile(with(plain, "split.count", 3, "split.tensors.count", 4), w))
			b := write(t, d, "m-00002-of-00003.gguf", ggufFile(nil, w, w))
			c := write(t, d, "m-00003-of-00003.gguf", ggufFile(nil, w))
			return b, nil, Size{WeightBytes: bytesOf(t, a, b, c), FileName: "m-00001-of-00003.gguf"}
		}},
		{name: "engram table in the second part", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			a := write(t, d, "m-00001-of-00002.gguf", ggufFile(with(engram, "split.count", 2, "split.tensors.count", 2), w))
			b := write(t, d, "m-00002-of-00002.gguf", ggufFile(nil, table))
			return a, nil, Size{WeightBytes: bytesOf(t, a), EngramBytes: bytesOf(t, b), FileName: "m-00001-of-00002.gguf"}
		}},
		{name: "engram table inside the only file", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			p := write(t, d, "m.gguf", ggufFile(engram, table, w))
			return p, nil, Size{WeightBytes: bytesOf(t, p) - 4000, EngramBytes: 4000, FileName: "m.gguf"}
		}},
		{name: "per-layer embeddings without n-grams are weights (Gemma 3n)", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			p := write(t, d, "m.gguf", ggufFile(with(plain, "general.architecture", "gemma3n"), table, w))
			return p, nil, Size{WeightBytes: bytesOf(t, p), FileName: "m.gguf"}
		}},
		{name: "separate table replaces the missing part", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			a := write(t, d, "m-00001-of-00002.gguf", ggufFile(with(engram, "split.count", 2, "split.tensors.count", 2), w))
			return a, &tableFile{bytes: 77, tensors: 1}, Size{WeightBytes: bytesOf(t, a), EngramBytes: 77, FileName: "m-00001-of-00002.gguf"}
		}},
		{name: "separate table replaces the one on disk", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			a := write(t, d, "m-00001-of-00002.gguf", ggufFile(with(engram, "split.count", 2, "split.tensors.count", 2), w))
			write(t, d, "m-00002-of-00002.gguf", ggufFile(nil, table))
			return a, &tableFile{bytes: 77, tensors: 1}, Size{WeightBytes: bytesOf(t, a), EngramBytes: 77, FileName: "m-00001-of-00002.gguf"}
		}},
		{name: "missing part", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			return write(t, d, "m-00001-of-00002.gguf", ggufFile(with(plain, "split.count", 2), w)), nil, Size{}
		}},
		{name: "a separate table does not stand in for missing weights", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			return write(t, d, "m-00001-of-00002.gguf", ggufFile(with(engram, "split.tensors.count", 9), w)), &tableFile{bytes: 77, tensors: 1}, Size{}
		}},
		{name: "renamed first part", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			return write(t, d, "m.gguf", ggufFile(with(plain, "split.count", 2), w)), nil, Size{}
		}},
		{name: "engram table that is nowhere", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			return write(t, d, "m.gguf", ggufFile(engram, w)), nil, Size{}
		}},
		{name: "unfinished download", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			b := ggufFile(plain, w)
			return write(t, d, "m.gguf", b[:len(b)-100]), nil, Size{}
		}},
		{name: "vision projector is not the model", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			return write(t, d, "mmproj.gguf", ggufFile(map[string]any{"general.architecture": "clip", "general.type": "mmproj"}, w)), nil, Size{}
		}},
		{name: "unknown container", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			return write(t, d, "m.weights", make([]byte, 1000)), nil, Size{}
		}},
		{name: "blob store name is not a file name", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			p := write(t, d, "sha256-"+strings.Repeat("ab", 32), ggufFile(plain, w))
			return p, nil, Size{WeightBytes: bytesOf(t, p)}
		}},
		{name: "strata pack", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			p := write(t, d, "m-SQ-20.strata", strataFile(0, 0, 500))
			return p, nil, Size{WeightBytes: 4596, FileName: "m-SQ-20.strata"}
		}},
		{name: "strata pack with its table", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			return write(t, d, "m.strata", strataFile(1, 9, 500)), &tableFile{bytes: 77}, Size{WeightBytes: 4596, EngramBytes: 77, FileName: "m.strata"}
		}},
		{name: "strata pack whose table is not known", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			return write(t, d, "m.strata", strataFile(0, 9, 500)), nil, Size{}
		}},
		{name: "strata vision file is not the model", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			return write(t, d, "v.strata", strataFile(3, 0, 500)), nil, Size{}
		}},
		{name: "unfinished strata pack", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			return write(t, d, "m.strata", strataFile(0, 0, 500)[:4200]), nil, Size{}
		}},
		{name: "basalt pack: only listed tensors and experts are weights", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			meta := `{"gguf_kv":{"qwen4exp.ple.ngram_size":3},"tensors":{"per_layer_token_embd.weight":{"bytes":300},"blk.0.a":{"bytes":100},
				"blk.1.a":{"bytes":7},"blk.1.nextn.hnorm.weight":{"bytes":3},"mtp.fc.weight":{"bytes":20},"dspark.a":{"bytes":30}}}`
			p := write(t, d, "m.basalt", basaltFile(section{"gguf", make([]byte, 460)}, section{"experts", make([]byte, 900)},
				section{"dense", make([]byte, 80)}, section{"hc8", make([]byte, 40)}, section{"mtp/dense", make([]byte, 50)},
				section{"vision/mmproj", make([]byte, 60)}, section{"meta", []byte(meta)}))
			return p, nil, Size{WeightBytes: 1000, EngramBytes: 300, FileName: "m.basalt"}
		}},
		{name: "basalt pack with only a draft head", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			return write(t, d, "m.basalt", basaltFile(section{"mtp/experts", make([]byte, 50)}, section{"meta", []byte(`{"tensors":{"mtp.a":{"bytes":9}}}`)})), nil, Size{}
		}},
		{name: "a draft layer inside the GGUF is not part of the weights", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			p := write(t, d, "m.gguf", ggufFile(plain, tensor{"blk.0.a", 64}, tensor{"blk.1.a", 32}, tensor{"blk.1.nextn.hnorm.weight", 32}))
			return p, nil, Size{WeightBytes: bytesOf(t, p) - 4*64, FileName: "m.gguf"}
		}},
		{name: "unfinished basalt pack", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			b := basaltFile(section{"gguf", make([]byte, 400)})
			return write(t, d, "m.basalt", b[:len(b)-1]), nil, Size{}
		}},
		{name: "safetensors folder: the index decides", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			a := write(t, d, "model-00001-of-00002.safetensors", shard(map[string]int64{"a": 100}))
			b := write(t, d, "model-00002-of-00002.safetensors", shard(map[string]int64{"b": 50}))
			write(t, d, "consolidated.safetensors", make([]byte, 999))
			write(t, d, "model.safetensors.index.json", []byte(`{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}`))
			return d, nil, Size{WeightBytes: bytesOf(t, a, b)}
		}},
		{name: "safetensors folder with an engram table", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			p := write(t, d, "model.safetensors", shard(map[string]int64{"model.a": 100, "model.ple_embedding.ngram_embedding.shard_0": 700}))
			return d, nil, Size{WeightBytes: bytesOf(t, p) - 700, EngramBytes: 700}
		}},
		{name: "safetensors series without an index", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			a := write(t, d, "model-00001-of-00002.safetensors", shard(map[string]int64{"a": 100}))
			b := write(t, d, "model-00002-of-00002.safetensors", shard(map[string]int64{"b": 50}))
			return d, nil, Size{WeightBytes: bytesOf(t, a, b)}
		}},
		{name: "safetensors shard missing", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			write(t, d, "model-00001-of-00002.safetensors", shard(map[string]int64{"a": 100}))
			return d, nil, Size{}
		}},
		{name: "indexed shard missing", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			write(t, d, "model.safetensors.index.json", []byte(`{"weight_map":{"a":"x.safetensors"}}`))
			return d, nil, Size{}
		}},
		{name: "index that points outside the folder", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			write(t, d, "model.safetensors.index.json", []byte(`{"weight_map":{"a":"../x.safetensors"}}`))
			return d, nil, Size{}
		}},
		{name: "folder with one GGUF, its projector and an audio codec", build: func(t *testing.T, d string) (string, *tableFile, Size) {
			p := write(t, d, "m.gguf", ggufFile(plain, w))
			write(t, d, "mmproj.gguf", ggufFile(map[string]any{"general.architecture": "clip"}, w))
			write(t, d, "m-audio.safetensors", shard(map[string]int64{"a": 100}))
			return d, nil, Size{WeightBytes: bytesOf(t, p), FileName: "m.gguf"}
		}},
		{name: "folder with two GGUF models", fails: true, build: func(t *testing.T, d string) (string, *tableFile, Size) {
			write(t, d, "a.gguf", ggufFile(plain, w))
			write(t, d, "b.gguf", ggufFile(plain, w))
			return d, nil, Size{}
		}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			path, tab, want := c.build(t, t.TempDir())
			got, err := Measure(path, tab)
			got.files = nil // see TestFingerprint
			if (err != nil) != c.fails || got != want {
				t.Fatalf("got %+v, %v; want %+v, fails=%v", got, err, want, c.fails)
			}
		})
	}
}

func TestFindSources(t *testing.T) {
	t.Setenv("HF_HUB_CACHE", filepath.Join(t.TempDir(), "hub"))
	t.Setenv("HOME", t.TempDir())
	dir := t.TempDir()
	w := tensor{"blk.0.ffn_up.weight", 500}
	model := write(t, dir, "m.gguf", ggufFile(plain, w))
	other := write(t, dir, "other.gguf", ggufFile(plain, w, w))
	split := write(t, dir, "q-00001-of-00002.gguf", ggufFile(with(engram, "split.count", 2, "split.tensors.count", 2), w))
	tab := write(t, dir, "ngram-Q8_0.gguf", ggufFile(nil, table))
	tab2 := write(t, dir, "ngram-Q4.gguf", ggufFile(nil, tensor{table.name, 10}))
	draft := write(t, dir, "mtp.gguf", ggufFile(plain, tensor{"x", 5}))
	mmproj := write(t, dir, "mmproj.gguf", ggufFile(map[string]any{"general.architecture": "clip"}, w))
	pack := write(t, dir, "m.basalt", basaltFile(section{"gguf", make([]byte, 400)}, section{"meta", []byte(`{"tensors":{"a":{"bytes":400}}}`)}))
	cached := write(t, os.Getenv("HF_HUB_CACHE"), "models--org--name/snapshots/abc/model.safetensors", shard(map[string]int64{"a": 100}))
	cachedGGUF := write(t, os.Getenv("HF_HUB_CACHE"), "models--unsloth--X-GGUF/snapshots/abc/X.gguf", ggufFile(plain, w))
	for _, r := range []string{"r1", "r2"} {
		write(t, os.Getenv("HF_HUB_CACHE"), "models--org--two/snapshots/"+r+"/model.safetensors", shard(map[string]int64{"a": 100}))
	}
	m := Size{WeightBytes: bytesOf(t, model), FileName: "m.gguf"}
	for _, c := range []struct {
		name string
		q    Request
		want Size
	}{
		{"nothing known", Request{}, Size{}},
		{"compare mode", Request{Launched: model, EnginePath: other}, m},
		{"path from the engine", Request{EnginePath: model}, m},
		{"path from the engine wins over the command", Request{EnginePath: model, Cmdline: "llama-server -m " + other, Engine: "llama.cpp"}, m},
		{"path inside a container falls back to the command", Request{EnginePath: "/nope/m.gguf", Cmdline: "llama-server -m " + model, Engine: "llama.cpp"}, m},
		{"koboldcpp positional", Request{EnginePath: "m", Cmdline: "koboldcpp " + model + " 5001", Engine: "koboldcpp"}, m},
		{"relative path from the process", Request{Cmdline: "./llama-server -m ./m.gguf", Engine: "llama.cpp", Cwd: dir}, m},
		{"rustingstrata", Request{Cmdline: "rustingstrata serve --model " + model + " --gpu --ctx 4096", Engine: "rustingstrata"}, m},
		{"engine without a catalog entry", Request{Cmdline: "tegel serve --model " + pack + " --port 1", Engine: "tegel"},
			Size{WeightBytes: 400, FileName: "m.basalt"}},
		{"strata: native trunk, separate table, draft head and projector", Request{Engine: "strata",
			Cmdline: "strata --pack " + dir + " --native " + split + " --native-dense-gguf " + split + " --ple-gguf " + tab + " --mtp " + draft + " --mmproj " + mmproj},
			Size{WeightBytes: bytesOf(t, split), EngramBytes: bytesOf(t, tab), FileName: "q-00001-of-00002.gguf"}},
		{"engine path plus a table from the command", Request{EnginePath: split, Cmdline: "llama-server -m x --ple " + tab, Engine: "llama.cpp"},
			Size{WeightBytes: bytesOf(t, split), EngramBytes: bytesOf(t, tab), FileName: "q-00001-of-00002.gguf"}},
		{"two tables", Request{EnginePath: split, Cmdline: "strata --ple-gguf " + tab + " --x " + tab2, Engine: "strata"}, Size{}},
		{"incomplete model is not replaced by another source", Request{EnginePath: split, Cmdline: "llama-server -m " + model, Engine: "llama.cpp"}, Size{}},
		{"template command", Request{Cmdline: "llama-server -m {model}", Engine: "llama.cpp"}, Size{}},
		{"draft model only", Request{Cmdline: "llama-server -hf org/name -md " + draft, Engine: "llama.cpp"}, Size{}},
		{"repo in the local cache", Request{EnginePath: "", HFRepo: "org/name"}, Size{WeightBytes: bytesOf(t, cached)}},
		{"repo with two cached revisions", Request{HFRepo: "org/two"}, Size{}},
		{"repo that is not cached", Request{HFRepo: "org/none"}, Size{}},
		{"repo id cannot leave the cache", Request{HFRepo: "../.."}, Size{}},
		{"engine loaded a file from the cache", Request{EnginePath: cachedGGUF},
			Size{WeightBytes: bytesOf(t, cachedGGUF), FileName: "X.gguf", HFRepo: "unsloth/X-GGUF"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			got, ok := Find(context.Background(), c.q)
			got.files = nil
			if got != c.want || ok != (c.want.WeightBytes > 0) {
				t.Fatalf("got %+v, %v; want %+v", got, ok, c.want)
			}
			if strings.ContainsAny(got.FileName, `/\`) || strings.Contains(got.HFRepo, dir) {
				t.Fatalf("a path left the package: %+v", got)
			}
		})
	}
}

func TestFindStopsWithTheContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	// Either outcome is right here; it must return.
	Find(ctx, Request{EnginePath: t.TempDir()})
}

// The fingerprint covers every part, and the table that the engine was given in place of the model's own.
func TestFingerprint(t *testing.T) {
	d := t.TempDir()
	w, tab := tensor{"blk.0.ffn_up.weight", 500}, tensor{"per_layer_token_embd.weight", 700}
	first := write(t, d, "m-00001-of-00002.gguf", ggufFile(with(engram, "general.quantized_by", "Unsloth", "split.count", 2, "split.tensors.count", 2), w))
	second := write(t, d, "m-00002-of-00002.gguf", ggufFile(nil, tab))
	table := write(t, d, "table.gguf", ggufFile(nil, tensor{tab.name, 900}))
	ctx := context.Background()
	find := func(q Request) string {
		t.Helper()
		s, ok := Find(ctx, q)
		if !ok || s.Maker != "Unsloth" {
			t.Fatalf("%+v, %v", s, ok)
		}
		return s.Fingerprint(ctx)
	}
	files := func(paths ...string) string {
		t.Helper()
		fp, err := gguf.Fingerprint(ctx, paths)
		if err != nil {
			t.Fatal(err)
		}
		return fp
	}
	whole := files(first, second)
	if got := find(Request{EnginePath: first}); got != whole {
		t.Errorf("both parts: %s", got)
	}
	if got := find(Request{Cmdline: "x --native " + first + " --ple-gguf " + second}); got != whole {
		t.Errorf("the second part named on its own: %s", got)
	}
	if got := find(Request{Cmdline: "x --native " + first + " --ple-gguf " + table}); got != files(first, table) {
		t.Errorf("another table: %s", got)
	}
	if err := os.Remove(second); err != nil {
		t.Fatal(err)
	}
	if got := find(Request{Cmdline: "x --native " + first + " --ple-gguf " + table}); got != files(first, table) {
		t.Errorf("another table, and the model's own is not there: %s", got)
	}
	if s, ok := Find(ctx, Request{EnginePath: first}); ok || s.Fingerprint(ctx) != "" {
		t.Errorf("a missing part: %+v", s)
	}
	if s, ok := Find(ctx, Request{EnginePath: write(t, d, "m.strata", strataFile(0, 0, 500))}); !ok || s.Fingerprint(ctx) != "" || s.Maker != "" {
		t.Errorf("no GGUF: %+v, %v", s, ok)
	}
}
