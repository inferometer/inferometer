package hwinfo

import (
	"encoding/json"
	"fmt"
	"io/fs"
	"path"
	"regexp"
	"sort"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

var cardRe = regexp.MustCompile(`^card\d+$`)

// sysfsGPUs enumerates AMD and Intel GPUs from /sys/class/drm/card*/device.
// NVIDIA cards are reported only through nvidia-smi (nvCount>0), otherwise a warning is added.
func (d *detector) sysfsGPUs(nvCount int) {
	ents, err := fs.ReadDir(d.o.FS, "sys/class/drm")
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
	amdStart := len(d.hw.GPUs)
	for _, n := range names {
		dev := path.Join("sys/class/drm", n, "device")
		ven, _ := d.readFile(path.Join(dev, "vendor"))
		did, _ := d.readFile(path.Join(dev, "device"))
		sv, _ := d.readFile(path.Join(dev, "subsystem_vendor"))
		sd, _ := d.readFile(path.Join(dev, "subsystem_device"))
		var vendor string
		switch hex4(ven) {
		case "1002":
			vendor = "amd"
		case "8086":
			vendor = "intel"
		case "10de":
			if nvCount == 0 {
				d.warn("NVIDIA GPU %s present in sysfs but nvidia-smi unavailable", pciID(ven, did))
			}
			continue
		default:
			continue
		}
		g := schema.GPU{Vendor: vendor, PCIID: pciID(ven, did), SubsysID: pciID(sv, sd)}
		if b, ok := d.readFile(path.Join(dev, "mem_info_vram_total")); ok {
			g.VRAMGB = round2(atof(b) / (1 << 30))
		}
		pl := schema.PCIeLink{
			GenCur: gtsToGen(d.readStr(path.Join(dev, "current_link_speed"))), WidthCur: atoi(d.readStr(path.Join(dev, "current_link_width"))),
			GenMax: gtsToGen(d.readStr(path.Join(dev, "max_link_speed"))), WidthMax: atoi(d.readStr(path.Join(dev, "max_link_width"))),
		}
		if pl != (schema.PCIeLink{}) {
			g.PCIe = &pl
		}
		if hw, err := fs.Glob(d.o.FS, path.Join(dev, "hwmon/hwmon*/power1_cap")); err == nil && len(hw) > 0 {
			if v, ok := d.readFile(hw[0]); ok {
				g.PowerLimitW = round2(atof(v) / 1e6)
			}
		}
		if vendor == "intel" {
			if u, ok := d.readFile(path.Join(dev, "uevent")); ok && strings.Contains(u, "PCI_SLOT_NAME=0000:00:02.0") {
				g.Integrated = true
			}
		}
		if v, ok := d.readFile("sys/module/amdgpu/version"); ok && vendor == "amd" {
			g.Driver = v
		}
		d.hw.GPUs = append(d.hw.GPUs, g)
	}
	if len(d.hw.GPUs) == amdStart {
		return
	}
	d.amdSMI(amdStart)
	d.linuxROCm()
}

// linuxROCm finds the ROCm version: /opt/rocm/.info/version, then versioned installs (/opt/rocm-6.4.1), then hipconfig.
func (d *detector) linuxROCm() {
	if v, ok := d.readFile("opt/rocm/.info/version"); ok && strings.TrimSpace(v) != "" {
		d.setRuntime("rocm", strings.SplitN(strings.TrimSpace(v), "-", 2)[0])
		return
	}
	if dirs, err := fs.Glob(d.o.FS, "opt/rocm-*"); err == nil && len(dirs) > 0 {
		best := ""
		for _, dir := range dirs {
			if v := strings.TrimPrefix(path.Base(dir), "rocm-"); versionLess(best, v) {
				best = v
			}
		}
		if best != "" {
			d.setRuntime("rocm", best)
			return
		}
	}
	if d.has("hipconfig") {
		if out, err := d.r.Run(d.ctx, "hipconfig", "--version"); err == nil {
			if v := strings.TrimSpace(string(out)); v != "" {
				d.setRuntime("hip", strings.SplitN(v, "-", 2)[0])
			}
		}
	}
}

// versionLess compares dotted numeric versions ("6.4.1" < "6.10").
func versionLess(a, b string) bool {
	if a == "" {
		return b != ""
	}
	as, bs := strings.Split(a, "."), strings.Split(b, ".")
	for i := 0; i < len(as) || i < len(bs); i++ {
		var x, y int
		if i < len(as) {
			x = atoi(as[i])
		}
		if i < len(bs) {
			y = atoi(bs[i])
		}
		if x != y {
			return x < y
		}
	}
	return false
}

func (d *detector) readStr(p string) string { s, _ := d.readFile(p); return s }

func gtsToGen(s string) int {
	f := strings.Fields(s)
	if len(f) == 0 {
		return 0
	}
	switch f[0] {
	case "2.5":
		return 1
	case "5.0", "5":
		return 2
	case "8.0", "8":
		return 3
	case "16.0", "16":
		return 4
	case "32.0", "32":
		return 5
	case "64.0", "64":
		return 6
	}
	return 0
}

// amdSMI enriches AMD GPUs (those at index >= from) with names, gfx targets, driver, power cap.
func (d *detector) amdSMI(from int) {
	if !d.has("amd-smi") {
		return
	}
	out, err := d.r.Run(d.ctx, "amd-smi", "static", "--json")
	if err != nil {
		d.warn("amd-smi static failed: %v", err)
		return
	}
	var root any
	if err := json.Unmarshal(out, &root); err != nil {
		d.warn("amd-smi output unparsable: %v", err)
		return
	}
	var list []any
	switch v := root.(type) {
	case []any:
		list = v
	case map[string]any:
		if g, ok := v["gpu_data"].([]any); ok {
			list = g
		}
	}
	for _, it := range list {
		m, _ := it.(map[string]any)
		asic, _ := m["asic"].(map[string]any)
		id := hex4(str(asic["device_id"]))
		for i := from; i < len(d.hw.GPUs); i++ {
			g := &d.hw.GPUs[i]
			if g.Vendor != "amd" || !strings.HasSuffix(g.PCIID, ":"+id) || id == "" || g.Name != "" {
				continue
			}
			g.Name = str(asic["market_name"])
			g.Compute = str(asic["target_graphics_version"])
			if drv, _ := m["driver"].(map[string]any); drv != nil && str(drv["version"]) != "" {
				g.Driver = str(drv["version"])
			}
			if lim, _ := m["limit"].(map[string]any); lim != nil && g.PowerLimitW == 0 {
				g.PowerLimitW = num(lim["max_power"])
			}
			break
		}
	}
}

func str(v any) string {
	switch x := v.(type) {
	case string:
		if strings.EqualFold(x, "n/a") {
			return ""
		}
		return x
	case float64:
		return fmt.Sprint(x)
	}
	return ""
}

func num(v any) float64 {
	switch x := v.(type) {
	case float64:
		return x
	case map[string]any:
		return num(x["value"])
	case string:
		return atof(x)
	}
	return 0
}
