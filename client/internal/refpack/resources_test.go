package refpack

import (
	"math"
	"testing"

	"github.com/inferometer/inferometer/schema"
)

func TestMapFreeVRAM(t *testing.T) {
	gpu := func(vendor string, vram float64) schema.GPU {
		return schema.GPU{Vendor: vendor, VRAMGB: vram}
	}
	for _, tc := range []struct {
		name string
		gpus []schema.GPU
		free []float64
		want []float64
	}{
		{"amd listed first still maps nvidia slot zero", []schema.GPU{gpu("amd", 16), gpu("nvidia", 80)}, []float64{70000}, []float64{70000.0 / 1024 * 0.95}},
		{"non-nvidia devices do not consume slots", []schema.GPU{gpu("nvidia", 80), gpu("amd", 16), gpu("nvidia", 40)}, []float64{70000, 20000}, []float64{70000.0 / 1024 * 0.95, 20000.0 / 1024 * 0.95}},
		{"no nvidia-smi data falls back to catalog vram", []schema.GPU{gpu("nvidia", 80), gpu("nvidia", 40)}, nil, []float64{80 * 0.92, 40 * 0.92}},
		{"nonpositive reading falls back for that slot", []schema.GPU{gpu("nvidia", 80), gpu("nvidia", 40)}, []float64{0, 20000}, []float64{80 * 0.92, 20000.0 / 1024 * 0.95}},
		{"non-nvidia only", []schema.GPU{gpu("amd", 16)}, []float64{70000}, nil},
		{"no gpus", nil, []float64{70000}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := mapFreeVRAM(schema.Hardware{GPUs: tc.gpus}, tc.free)
			if len(got) != len(tc.want) {
				t.Fatalf("got %v, want %v", got, tc.want)
			}
			for i := range got {
				if math.Abs(got[i]-tc.want[i]) > 1e-9 {
					t.Errorf("[%d] = %.4f, want %.4f", i, got[i], tc.want[i])
				}
			}
		})
	}
}
