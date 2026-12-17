package hwinfo

import (
	"context"
	"encoding/csv"
	"io/fs"
	"os"
	"path"
	"sort"
	"strings"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/schema"
)

// nvidiaPCIeQuery asks nvidia-smi for only the live link state. The GPU index is included so rows can be
// matched in enumeration order even when another vendor's adapter sits in the same machine.
const nvidiaPCIeQuery = "index,pcie.link.gen.current,pcie.link.width.current"

// RefreshPCIe re-samples the live PCIe link of every GPU and keeps the highest current gen/width observed.
// NVIDIA cards drop the PCIe link to a lower generation (and some cards also narrow the width) in idle power
// states, so a probe taken before the engine warms up can record a downgraded link (e.g. gen 1 x8 on a gen 3
// card). Calling this while the engine is active and merging upward records the link the benchmark actually
// ran on without assuming the card's maximum, which would overstate narrow slots (a 2.0 x4 slot has width_max
// 16). The maximum fields are left as detected. Failures are ignored: the previous values stay.
func RefreshPCIe(ctx context.Context, r execx.Runner, fsys fs.FS, hw *schema.Hardware) {
	if hw == nil || len(hw.GPUs) == 0 {
		return
	}
	if fsys == nil {
		fsys = os.DirFS("/")
	}
	if r != nil {
		refreshNVIDIA(ctx, r, hw)
	}
	refreshSysfs(fsys, hw)
}

func refreshNVIDIA(ctx context.Context, r execx.Runner, hw *schema.Hardware) {
	var nvIdx []int
	for i := range hw.GPUs {
		if hw.GPUs[i].Vendor == "nvidia" {
			nvIdx = append(nvIdx, i)
		}
	}
	if len(nvIdx) == 0 {
		return
	}
	out, err := r.Run(ctx, "nvidia-smi", "--query-gpu="+nvidiaPCIeQuery, "--format=csv,noheader,nounits")
	if err != nil {
		return
	}
	rows, err := parseNvidiaPCIeCSV(string(out))
	if err != nil && len(rows) == 0 {
		return
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].idx < rows[j].idx })
	for k, row := range rows {
		if k >= len(nvIdx) {
			break
		}
		mergePCIe(&hw.GPUs[nvIdx[k]].PCIe, row.gen, row.width)
	}
}

type nvidiaPCIeRow struct{ idx, gen, width int }

func parseNvidiaPCIeCSV(s string) ([]nvidiaPCIeRow, error) {
	cr := csv.NewReader(strings.NewReader(s))
	cr.TrimLeadingSpace = true
	cr.FieldsPerRecord = -1
	rows, err := cr.ReadAll()
	var out []nvidiaPCIeRow
	for _, f := range rows {
		if len(f) < 3 {
			continue
		}
		out = append(out, nvidiaPCIeRow{idx: atoi(na(f[0])), gen: atoi(na(f[1])), width: atoi(na(f[2]))})
	}
	return out, err
}

// refreshSysfs updates AMD/Intel GPUs from the Linux DRM link files. NVIDIA cards are read through nvidia-smi
// (sysfs carries the same values but the vendor/device match is less direct); Windows PnP link values are static.
func refreshSysfs(fsys fs.FS, hw *schema.Hardware) {
	ents, err := fs.ReadDir(fsys, "sys/class/drm")
	if err != nil {
		return
	}
	var names []string
	for _, e := range ents {
		if cardRe.MatchString(e.Name()) {
			names = append(names, e.Name())
		}
	}
	sort.Slice(names, func(i, j int) bool {
		return len(names[i]) < len(names[j]) || (len(names[i]) == len(names[j]) && names[i] < names[j])
	})
	type card struct {
		pci        string
		gen, width int
	}
	var cards []card
	for _, n := range names {
		dev := path.Join("sys/class/drm", n, "device")
		ven, _ := readFS(fsys, path.Join(dev, "vendor"))
		did, _ := readFS(fsys, path.Join(dev, "device"))
		pci := pciID(ven, did)
		if pci == "" {
			continue
		}
		if hex4(ven) == "10de" {
			continue // NVIDIA is refreshed from nvidia-smi
		}
		speed, _ := readFS(fsys, path.Join(dev, "current_link_speed"))
		width, _ := readFS(fsys, path.Join(dev, "current_link_width"))
		cards = append(cards, card{pci: pci, gen: gtsToGen(speed), width: atoi(width)})
	}
	used := make([]bool, len(cards))
	for i := range hw.GPUs {
		g := &hw.GPUs[i]
		if g.Vendor == "nvidia" || g.PCIID == "" {
			continue
		}
		for j, c := range cards {
			if used[j] || c.pci != g.PCIID {
				continue
			}
			used[j] = true
			mergePCIe(&g.PCIe, c.gen, c.width)
			break
		}
	}
}

func readFS(fsys fs.FS, p string) (string, bool) {
	b, err := fs.ReadFile(fsys, p)
	if err != nil {
		return "", false
	}
	return strings.TrimSpace(string(b)), true
}

// mergePCIe records an observed live link, never lowering the stored current values and never exceeding the
// detected maximums. A zero/unknown observation is ignored.
func mergePCIe(dst **schema.PCIeLink, gen, width int) {
	if gen <= 0 && width <= 0 {
		return
	}
	if *dst == nil {
		*dst = &schema.PCIeLink{}
	}
	pl := *dst
	if pl.GenMax > 0 && gen > pl.GenMax {
		gen = pl.GenMax
	}
	if pl.WidthMax > 0 && width > pl.WidthMax {
		width = pl.WidthMax
	}
	if gen > pl.GenCur {
		pl.GenCur = gen
	}
	if width > pl.WidthCur {
		pl.WidthCur = width
	}
}
