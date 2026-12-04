package hwinfo

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/schema"
)

// pnpRunner answers the PCIe PnP query and delegates everything else to an empty fake.
type pnpRunner struct {
	execx.Fake
	payload []byte
	calls   []string
}

func (r *pnpRunner) Run(ctx context.Context, name string, args ...string) ([]byte, error) {
	key := execx.Key(name, args...)
	r.calls = append(r.calls, key)
	if strings.Contains(key, "Get-PnpDeviceProperty") {
		return r.payload, nil
	}
	return r.Fake.Run(ctx, name, args...)
}

func TestWindowsPCIeFromPnPProperties(t *testing.T) {
	const amdID = `PCI\VEN_1002&DEV_7550&SUBSYS_54031849&REV_C0\6&7B314D6&0&00000009`
	const nvID = `PCI\VEN_10DE&DEV_2702&SUBSYS_16201043&REV_A1\4&1234`
	const igpuID = `PCI\VEN_1002&DEV_164E&SUBSYS_D0001458&REV_CB\4&16012499&0&0041`
	payload, err := json.Marshal([]map[string]any{
		{"id": amdID, "speed": 5, "width": 16, "max_speed": 5, "max_width": 16},
		{"id": nvID}, // no link properties: must stay unset
		{"id": igpuID, "speed": 4, "width": 16, "max_speed": 4, "max_width": 16},
	})
	if err != nil {
		t.Fatal(err)
	}
	runner := &pnpRunner{payload: payload}
	d := &detector{ctx: context.Background(), r: runner}
	d.hw.GPUs = []schema.GPU{{Vendor: "amd"}, {Vendor: "nvidia"}, {Vendor: "amd", Integrated: true}}
	d.winPCIe([]winGPUInstance{{idx: 0, id: amdID}, {idx: 1, id: nvID}, {idx: 2, id: igpuID}})

	if d.hw.GPUs[0].PCIe == nil {
		t.Fatal("AMD PCIe link not populated")
	}
	if got := *d.hw.GPUs[0].PCIe; got != (schema.PCIeLink{GenCur: 5, WidthCur: 16, GenMax: 5, WidthMax: 16}) {
		t.Fatalf("AMD PCIe link = %+v", got)
	}
	if d.hw.GPUs[1].PCIe != nil {
		t.Fatalf("NVIDIA PCIe should not be set from PnP, got %+v", *d.hw.GPUs[1].PCIe)
	}
	if d.hw.GPUs[2].PCIe != nil {
		t.Fatalf("integrated GPU should not get an add-in-card link, got %+v", *d.hw.GPUs[2].PCIe)
	}
	if strings.Contains(strings.Join(runner.calls, " "), igpuID) {
		t.Fatal("integrated GPU instance was sent to the PnP query; it is discarded and only slows the probe")
	}
}
