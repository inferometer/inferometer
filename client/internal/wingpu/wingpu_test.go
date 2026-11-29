package wingpu

import (
	"bufio"
	"os"
	"strings"
	"testing"
)

func feedFile(t *testing.T, p *Parser, path string) []Tick {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var ticks []Tick
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if tk, ok := p.Feed(sc.Text()); ok {
			ticks = append(ticks, tk)
		}
	}
	return ticks
}

const (
	rx9070 = "luid_0x00000000_0x00019d18"
	igpu   = "luid_0x00000000_0x0001e9e1"
	basic  = "luid_0x00000000_0x0001e96a"
)

func TestParseRecordedStream(t *testing.T) {
	p := NewParser()
	ticks := feedFile(t, p, "testdata/stream_loaded_vulkan.txt")
	if len(ticks) < 5 {
		t.Fatalf("ticks = %d", len(ticks))
	}
	if a := p.Adapters[rx9070]; a.PCIID != "1002:7550" || a.MemBytes < 16e9 {
		t.Errorf("adapter table: %+v", a)
	}
	var peak float64
	for _, tk := range ticks[1:] {
		r := tk[rx9070]
		if !r.HasMem || r.MemBytes < 2e9 {
			t.Errorf("vram: %+v", r)
		}
		peak = max(peak, r.UtilPct)
		if r.UtilPct > 100 {
			t.Errorf("util over 100: %v", r.UtilPct)
		}
	}
	if peak < 60 {
		t.Errorf("Vulkan compute load not seen, peak %v", peak)
	}
	if tk := ticks[len(ticks)-1]; tk[igpu].UtilPct > 5 {
		t.Errorf("iGPU should be idle: %+v", tk[igpu])
	}
}

func TestParseSnapshotCIM(t *testing.T) {
	ticks := feedFile(t, NewParser(), "testdata/snapshot_idle.txt")
	if len(ticks) != 1 {
		t.Fatalf("ticks = %d", len(ticks))
	}
	if v, ok := Busiest(ticks[0]); !ok || v != 0 {
		t.Errorf("busiest = %v %v", v, ok)
	}
}

func TestAggregation(t *testing.T) {
	p := NewParser()
	in := strings.Join([]string{
		"S\tpid_1_" + rx9070 + "_phys_0_eng_0_engtype_3D\t30",
		"S\tpid_2_" + rx9070 + "_phys_0_eng_0_engtype_3D\t25", // same engine, other process: sums to 55
		"S\tpid_2_" + rx9070 + "_phys_0_eng_2_engtype_Compute 0\t40",
		"S\tpid_2_" + rx9070 + "_phys_0_eng_1_engtype_Copy\t99", // ignored
		"S\t" + rx9070 + "_phys_0\t1048576",
		"S\tpid_3_" + igpu + "_phys_0_eng_0_engtype_3D\tnot-a-number",
		"garbage", "T",
	}, "\r\n")
	var tk Tick
	for _, l := range strings.Split(in, "\r\n") {
		if x, ok := p.Feed(l); ok {
			tk = x
		}
	}
	if r := tk[rx9070]; r.UtilPct != 55 || r.MemBytes != 1048576 {
		t.Errorf("got %+v", r)
	}
	if _, ok := tk[igpu]; ok {
		t.Error("bad value must be skipped")
	}
}

func TestMap(t *testing.T) {
	ads := map[string]Adapter{
		igpu:   {Key: igpu, PCIID: "1002:164e", MemBytes: 509374464},
		rx9070: {Key: rx9070, PCIID: "1002:7550", MemBytes: 16977985536},
		basic:  {Key: basic, PCIID: "1414:008c"},
	}
	hw := []HWGPU{{Index: 0, PCIID: "1002:7550", VRAMGB: 15.8}, {Index: 1, PCIID: "1002:164e", VRAMGB: 0.47}}
	got := Map(ads, nil, hw)
	if len(got) != 2 || got[rx9070] != 0 || got[igpu] != 1 {
		t.Errorf("pci mapping: %v", got)
	}
	// Two identical cards pair in LUID order.
	a := map[string]Adapter{"luid_0x0_0x1": {PCIID: "10de:1"}, "luid_0x0_0x2": {PCIID: "10de:1"}}
	if g := Map(a, nil, []HWGPU{{0, "10de:1", 8}, {1, "10de:1", 8}}); g["luid_0x0_0x1"] != 0 || g["luid_0x0_0x2"] != 1 {
		t.Errorf("twins: %v", g)
	}
	// Unknown PCI id in the hw list: fall back to dedicated memory size.
	g := Map(ads, nil, []HWGPU{{Index: 3, PCIID: "", VRAMGB: 15.81}})
	if g[rx9070] != 3 || len(g) != 1 {
		t.Errorf("memory mapping: %v", g)
	}
	// No registry table: order fallback only when counts match.
	if g := Map(map[string]Adapter{}, []string{"luid_0x0_0x9"}, []HWGPU{{Index: 0}}); g["luid_0x0_0x9"] != 0 {
		t.Errorf("order mapping: %v", g)
	}
	if g := Map(map[string]Adapter{}, []string{"luid_0x0_0x9", "luid_0x0_0xa"}, []HWGPU{{Index: 0}}); len(g) != 0 {
		t.Errorf("ambiguous order must not map: %v", g)
	}
}
