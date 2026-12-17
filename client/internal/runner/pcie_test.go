package runner

import (
	"context"
	"testing"

	"github.com/inferometer/inferometer/schema"
)

// The runner re-samples the live PCIe link after every phase while the engine is active, so a card detected in
// an idle power state gets the link generation the benchmark actually ran on before the run is returned/uploaded.
func TestPCIeRefreshRunsAfterPhasesAndKeepsActiveLink(t *testing.T) {
	f, clk := newFake(3000, 80, 65536, 8)
	f.native = true
	f.jsonOK = true
	hw := schema.Hardware{Source: schema.HardwareLocal, GPUs: []schema.GPU{{
		Index: 0, Vendor: "nvidia", Name: "NVIDIA GeForce RTX 3070",
		PCIe: &schema.PCIeLink{GenCur: 2, WidthCur: 16, GenMax: 3, WidthMax: 16},
	}}}
	calls := 0
	r := New(Config{
		Adapter: f, Profile: schema.ProfileStandard, Clock: clk, RunID: "test", Hardware: hw,
		PCIeRefresh: func(_ context.Context, h *schema.Hardware) {
			calls++
			// The link wakes after the first active phase; later samples (idle again) must not lower it.
			if calls == 2 {
				h.GPUs[0].PCIe.GenCur = 3
			}
		},
	})
	run, err := r.Run(context.Background())
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	wantCalls := len(Profiles(schema.ProfileStandard).Phases)
	if calls != wantCalls {
		t.Fatalf("PCIeRefresh calls = %d, want %d (one after each phase)", calls, wantCalls)
	}
	if got := *run.Hardware.GPUs[0].PCIe; got != (schema.PCIeLink{GenCur: 3, WidthCur: 16, GenMax: 3, WidthMax: 16}) {
		t.Fatalf("recorded link = %+v, want the active gen 3 sample", got)
	}
}
