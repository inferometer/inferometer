package main

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/schema"
)

// writeGGUF writes a header-only GGUF of the given size (sparse).
func writeGGUF(t *testing.T, name string, size int64, kv map[string]uint32) string {
	t.Helper()
	var b bytes.Buffer
	le := func(v any) { _ = binary.Write(&b, binary.LittleEndian, v) }
	str := func(s string) { le(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	le(uint32(3))
	le(uint64(0))
	le(uint64(len(kv) + 1))
	str("general.architecture")
	le(uint32(8))
	str("m")
	for k, v := range kv {
		str("m." + k)
		le(uint32(4))
		le(v)
	}
	p := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(p, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(p, size); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestChooseLaunchContext(t *testing.T) {
	geom := func(ctx, kvHeads uint32) map[string]uint32 { // 32 layers x kvHeads x 256 x 2 bytes
		return map[string]uint32{"block_count": 32, "context_length": ctx, "attention.head_count": 32,
			"attention.head_count_kv": kvHeads, "attention.key_length": 128, "attention.value_length": 128}
	}
	gpu := func(gb float64) []schema.GPU { return []schema.GPU{{Vendor: "nvidia", VRAMGB: gb}} }
	small := writeGGUF(t, "small.gguf", 5e9, geom(262144, 2)) // 32 KiB/token: 8.6 GB at 256k
	big := writeGGUF(t, "big.gguf", 20e9, geom(262144, 2))
	short := writeGGUF(t, "short.gguf", 5e9, geom(40960, 2))
	none := writeGGUF(t, "none.gguf", 5e9, nil)
	for _, c := range []struct {
		name    string
		profile schema.Profile
		model   string
		depths  []int
		max     int
		gpus    []schema.GPU
		want    int
		reason  string
	}{
		{"fits at 256k", schema.ProfileStandard, small, nil, 0, gpu(24), 262144, "raised"},
		{"fits only at 64k", schema.ProfileStandard, small, nil, 0, gpu(12), 65536, "raised"},
		{"does not fit: today's value", schema.ProfileStandard, big, nil, 0, gpu(24), 36864, "kept"},
		{"model limit", schema.ProfileStandard, short, nil, 0, gpu(24), 36864, "trained"},
		{"unknown geometry", schema.ProfileStandard, none, nil, 0, gpu(24), 36864, "not known"},
		{"no GPU", schema.ProfileStandard, small, nil, 0, nil, 36864, "no GPU"},
		{"quick stays short", schema.ProfileQuick, small, nil, 0, gpu(24), 8192, "already covers"},
		{"--max-context", schema.ProfileStandard, small, nil, 16384, gpu(24), 16384, "--max-context"},
		{"--depths", schema.ProfileStandard, small, []int{65536}, 0, gpu(24), 65536, "raised"},
	} {
		lc := chooseLaunchContext(c.profile, c.model, c.depths, c.max, c.gpus)
		if lc.Tokens != c.want || !strings.Contains(lc.Reason, c.reason) {
			t.Errorf("%s: %+v, want %d (%s)", c.name, lc, c.want, c.reason)
		}
	}
}

func TestModelWeightBytesCountsShards(t *testing.T) {
	dir := t.TempDir()
	for i, n := range []int{10, 20} {
		_ = os.WriteFile(filepath.Join(dir, []string{"m-00001-of-00002.gguf", "m-00002-of-00002.gguf"}[i]), make([]byte, n), 0o644)
	}
	first := filepath.Join(dir, "m-00001-of-00002.gguf")
	if got := modelWeightBytes(first); got != 30 {
		t.Fatalf("%d, want 30", got)
	}
	os.Remove(filepath.Join(dir, "m-00002-of-00002.gguf"))
	if got := modelWeightBytes(first); got != 0 {
		t.Fatalf("missing shard: %d, want 0 (unknown)", got)
	}
}

func TestContextHint(t *testing.T) {
	for _, c := range []struct {
		engine             string
		launched, n, slots int
		want               string
	}{
		{"llama.cpp", 0, 8192, 4, "--ctx-size 262144"},
		{"llama.cpp", 32768, 8192, 4, "--ctx-size 1048576, shared by 4 slots"}, // -c is the total with an explicit -np
		{"ollama", 0, 4096, 1, "OLLAMA_CONTEXT_LENGTH=262144"},
		{"vllm", 0, 8192, 0, "--max-model-len 262144"},
		{"strata", 0, 8192, 0, "--max-context 262144"},
		{"rustingstrata", 0, 8192, 1, "--ctx 262144"},
	} {
		if got := contextHintFor(c.engine, c.launched)(c.n, c.slots, 262144); !strings.HasSuffix(got, c.want) {
			t.Errorf("%s: %q, want ...%q", c.engine, got, c.want)
		}
	}
	if got := contextHintFor("no-such-engine", 0)(4096, 1, 262144); got != "" {
		t.Errorf("unknown engine: %q", got)
	}
}
