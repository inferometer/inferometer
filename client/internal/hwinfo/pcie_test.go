package hwinfo

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/schema"
)

func nvidiaPCIeOutput(s string) *execx.Fake {
	return &execx.Fake{Outputs: map[string]string{
		execx.Key("nvidia-smi", "--query-gpu="+nvidiaPCIeQuery, "--format=csv,noheader,nounits"): s,
	}}
}

// A card sampled in an idle power state reports a downgraded link (gen 1 x8 on a gen 3 x16-capable card in the
// GTX 1080 case). Sampling while it is active raises the current gen to what the benchmark ran on, and a later
// idle sample must not lower it again.
func TestRefreshPCIeKeepsHighestObservedLink(t *testing.T) {
	hw := schema.Hardware{GPUs: []schema.GPU{{
		Index: 0, Vendor: "nvidia", Name: "NVIDIA GeForce GTX 1080",
		PCIe: &schema.PCIeLink{GenCur: 1, WidthCur: 8, GenMax: 3, WidthMax: 16},
	}}}
	fsys := os.DirFS(t.TempDir()) // no sysfs: only nvidia-smi is read

	r := nvidiaPCIeOutput("0, 3, 8\n")
	RefreshPCIe(context.Background(), r, fsys, &hw)
	if got := *hw.GPUs[0].PCIe; got != (schema.PCIeLink{GenCur: 3, WidthCur: 8, GenMax: 3, WidthMax: 16}) {
		t.Fatalf("after active sample = %+v, want gen 3 width 8 (max unchanged)", got)
	}

	// The link drops back to gen 1 when the GPU goes idle; the recorded value must stay at the active link.
	r = nvidiaPCIeOutput("0, 1, 8\n")
	RefreshPCIe(context.Background(), r, fsys, &hw)
	if got := *hw.GPUs[0].PCIe; got != (schema.PCIeLink{GenCur: 3, WidthCur: 8, GenMax: 3, WidthMax: 16}) {
		t.Fatalf("after idle sample = %+v, want the active link kept", got)
	}
}

// The width is never raised to width_max on its own: a 2.0 x4 slot reports width_max 16 on the card, and the
// current width 4 is the real link width. A wider active observation is recorded, clamped to the detected max.
func TestRefreshPCIeKeepsSlotWidthAndClampsToMax(t *testing.T) {
	hw := schema.Hardware{GPUs: []schema.GPU{{
		Index: 0, Vendor: "nvidia", Name: "NVIDIA GeForce RTX 2070 SUPER",
		PCIe: &schema.PCIeLink{GenCur: 2, WidthCur: 4, GenMax: 2, WidthMax: 16},
	}}}
	// Sample reports gen 2 width 16: clamped to gen_max 2, width raised to the sampled 16.
	r := nvidiaPCIeOutput("0, 2, 16\n")
	RefreshPCIe(context.Background(), r, os.DirFS(t.TempDir()), &hw)
	if got := *hw.GPUs[0].PCIe; got != (schema.PCIeLink{GenCur: 2, WidthCur: 16, GenMax: 2, WidthMax: 16}) {
		t.Fatalf("clamped sample = %+v", got)
	}

	// A sample higher than the detected maximum is clamped, never stored out of range.
	hw2 := schema.Hardware{GPUs: []schema.GPU{{
		Index: 0, Vendor: "nvidia",
		PCIe: &schema.PCIeLink{GenCur: 1, WidthCur: 8, GenMax: 3, WidthMax: 16},
	}}}
	RefreshPCIe(context.Background(), nvidiaPCIeOutput("0, 9, 32\n"), os.DirFS(t.TempDir()), &hw2)
	if got := *hw2.GPUs[0].PCIe; got != (schema.PCIeLink{GenCur: 3, WidthCur: 16, GenMax: 3, WidthMax: 16}) {
		t.Fatalf("over-max sample = %+v, want clamped to gen 3 width 16", got)
	}
}

// Two NVIDIA cards are matched to their rows in nvidia-smi index order even when another vendor's adapter is
// present in the machine.
func TestRefreshPCIeMatchesNvidiaRowsInOrder(t *testing.T) {
	hw := schema.Hardware{GPUs: []schema.GPU{
		{Vendor: "amd", Name: "AMD Radeon iGPU"},
		{Index: 1, Vendor: "nvidia", Name: "RTX 2070 SUPER", PCIe: &schema.PCIeLink{GenCur: 2, WidthCur: 4, GenMax: 2, WidthMax: 16}},
		{Index: 2, Vendor: "nvidia", Name: "RTX 3070", PCIe: &schema.PCIeLink{GenCur: 2, WidthCur: 16, GenMax: 3, WidthMax: 16}},
	}}
	// nvidia-smi rows are not guaranteed to be sorted by index in the fake; the parser sorts them.
	r := nvidiaPCIeOutput("1, 3, 16\n0, 2, 4\n")
	RefreshPCIe(context.Background(), r, os.DirFS(t.TempDir()), &hw)
	if got := *hw.GPUs[1].PCIe; got.GenCur != 2 || got.WidthCur != 4 {
		t.Fatalf("first NVIDIA card = %+v", got)
	}
	if got := *hw.GPUs[2].PCIe; got.GenCur != 3 || got.WidthCur != 16 {
		t.Fatalf("second NVIDIA card = %+v", got)
	}
}

// Linux AMD/Intel cards are refreshed from the DRM sysfs link files while the engine is active.
func TestRefreshPCIeReadsSysfsForNonNvidia(t *testing.T) {
	root := t.TempDir()
	dev := filepath.Join(root, "sys/class/drm/card0/device")
	if err := os.MkdirAll(dev, 0o755); err != nil {
		t.Fatal(err)
	}
	write := func(name, val string) {
		if err := os.WriteFile(filepath.Join(dev, name), []byte(val+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("vendor", "0x1002")
	write("device", "0x7550")
	write("current_link_speed", "8.0 GT/s PCIe")
	write("current_link_width", "16")

	hw := schema.Hardware{GPUs: []schema.GPU{{
		Vendor: "amd", PCIID: "1002:7550", Name: "AMD Radeon RX 9070 XT",
		PCIe: &schema.PCIeLink{GenCur: 1, WidthCur: 8, GenMax: 5, WidthMax: 16},
	}}}
	RefreshPCIe(context.Background(), nvidiaPCIeOutput(""), os.DirFS(root), &hw)
	if got := *hw.GPUs[0].PCIe; got != (schema.PCIeLink{GenCur: 3, WidthCur: 16, GenMax: 5, WidthMax: 16}) {
		t.Fatalf("sysfs refresh = %+v, want gen 3 width 16", got)
	}

	// Back to idle: the stored active link stays.
	write("current_link_speed", "2.5 GT/s PCIe")
	write("current_link_width", "1")
	RefreshPCIe(context.Background(), nvidiaPCIeOutput(""), os.DirFS(root), &hw)
	if got := *hw.GPUs[0].PCIe; got.GenCur != 3 || got.WidthCur != 16 {
		t.Fatalf("after idle sysfs sample = %+v, want active link kept", got)
	}
}
