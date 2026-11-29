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

// amdSMIDevice is the subset of `amd-smi static --json` this package reads. vram/max_power are `any`
// because amd-smi emits a bare number, a string, or {"value":..,"unit":..} depending on the version.
type amdSMIDevice struct {
	GPU  int `json:"gpu"`
	ASIC struct {
		MarketName string `json:"market_name"`
		VendorID   string `json:"vendor_id"`
		DeviceID   string `json:"device_id"`
		Target     string `json:"target_graphics_version"`
	} `json:"asic"`
	Driver struct {
		Version string `json:"version"`
	} `json:"driver"`
	Limit struct {
		MaxPower any `json:"max_power"`
	} `json:"limit"`
	VRAM *struct {
		Size struct {
			Value any    `json:"value"`
			Unit  string `json:"unit"`
		} `json:"size"`
	} `json:"vram"`
}

// amdSMIGPUs adds AMD GPUs reported by amd-smi when /sys/class/drm has no card. This is the WSL2 path used by
// SaladCloud's AMD nodes: the host injects /dev/dxg and librocdxg, but no /dev/dri and no amdgpu sysfs. It is a
// fallback only; sysfs stays authoritative because it also carries PCIe link, subsystem IDs and the driver version.
func (d *detector) amdSMIGPUs() {
	if !d.has("amd-smi") {
		return
	}
	out, err := d.r.Run(d.ctx, "amd-smi", "static", "--json")
	if err != nil {
		d.warn("amd-smi static failed: %v", err)
		return
	}
	gpus, err := parseAMDSMIStatic(out)
	if err != nil {
		d.warn("amd-smi output unparsable: %v", err)
		return
	}
	if len(gpus) == 0 {
		return
	}
	d.hw.GPUs = append(d.hw.GPUs, gpus...)
	d.linuxROCm()
}

// parseAMDSMIStatic reads `amd-smi static --json`: a list, or {"gpu_data": [...]}.
func parseAMDSMIStatic(b []byte) ([]schema.GPU, error) {
	var wrapped struct {
		GPUData []amdSMIDevice `json:"gpu_data"`
	}
	var devs []amdSMIDevice
	if err := json.Unmarshal(b, &wrapped); err == nil && wrapped.GPUData != nil {
		devs = wrapped.GPUData
	} else if err := json.Unmarshal(b, &devs); err != nil {
		return nil, err
	}
	gpus := make([]schema.GPU, 0, len(devs))
	for _, dev := range devs {
		g := schema.GPU{
			Vendor:      "amd",
			PCIID:       pciID(dev.ASIC.VendorID, dev.ASIC.DeviceID),
			Name:        strings.TrimSpace(dev.ASIC.MarketName),
			Compute:     strings.TrimSpace(dev.ASIC.Target),
			Driver:      strings.TrimSpace(dev.Driver.Version),
			PowerLimitW: num(dev.Limit.MaxPower),
		}
		if dev.VRAM != nil {
			v := num(dev.VRAM.Size.Value)
			switch strings.ToUpper(strings.TrimSpace(dev.VRAM.Size.Unit)) {
			case "GB":
				g.VRAMGB = round2(v)
			case "KB":
				g.VRAMGB = round2(v / (1 << 20))
			default: // MB, amd-smi's unit
				g.VRAMGB = round2(v / 1024)
			}
		}
		gpus = append(gpus, g)
	}
	return gpus, nil
}

var (
	ansiRe  = regexp.MustCompile(`\x1b\[[0-9;]*m`)
	agentRe = regexp.MustCompile(`^Agent \d+$`)
	chipRe  = regexp.MustCompile(`\(0x([0-9a-fA-F]+)\)`)
	sizeRe  = regexp.MustCompile(`^Size:\s+(\d+)`)
)

// rocmInfoGPUs is the last-resort AMD probe: rocminfo is the one tool Salad guarantees in the image and it
// speaks to the HSA runtime directly. It runs only when sysfs and amd-smi both found nothing.
func (d *detector) rocmInfoGPUs() {
	if !d.has("rocminfo") {
		return
	}
	out, err := d.r.Run(d.ctx, "rocminfo")
	if err != nil {
		d.warn("rocminfo failed: %v", err)
		return
	}
	gpus := parseROCmInfo(string(out))
	if len(gpus) == 0 {
		return
	}
	d.hw.GPUs = append(d.hw.GPUs, gpus...)
	d.linuxROCm()
}

// parseROCmInfo reads the GPU agents from `rocminfo`: Name (gfxXXXX), Marketing Name, Chip ID (0xDDDD) and
// the first GLOBAL pool size (VRAM). It never guesses: an agent without Device Type GPU is skipped.
func parseROCmInfo(s string) []schema.GPU {
	s = ansiRe.ReplaceAllString(s, "")
	var blocks [][]string
	var cur []string
	inAgent := false
	for _, ln := range strings.Split(s, "\n") {
		t := strings.TrimSpace(ln)
		if agentRe.MatchString(t) {
			if len(cur) > 0 {
				blocks = append(blocks, cur)
			}
			cur, inAgent = nil, true
			continue
		}
		if inAgent {
			cur = append(cur, t)
		}
	}
	if len(cur) > 0 {
		blocks = append(blocks, cur)
	}
	var gpus []schema.GPU
	for _, block := range blocks {
		var devType, name, market, chip string
		vramKB := 0
		seenPool := false
		for _, t := range block {
			switch {
			case strings.HasPrefix(t, "Device Type:"):
				devType = strings.TrimSpace(strings.TrimPrefix(t, "Device Type:"))
			case strings.HasPrefix(t, "Name:") && name == "":
				name = strings.TrimSpace(strings.TrimPrefix(t, "Name:"))
			case strings.HasPrefix(t, "Marketing Name:"):
				market = strings.TrimSpace(strings.TrimPrefix(t, "Marketing Name:"))
			case strings.HasPrefix(t, "Chip ID:"):
				chip = strings.TrimSpace(strings.TrimPrefix(t, "Chip ID:"))
			case strings.HasPrefix(t, "Pool Info:"):
				seenPool = true
			case seenPool && vramKB == 0 && strings.HasPrefix(t, "Size:"):
				if m := sizeRe.FindStringSubmatch(t); m != nil {
					vramKB = atoi(m[1])
				}
			}
		}
		if !strings.EqualFold(devType, "GPU") {
			continue
		}
		g := schema.GPU{Vendor: "amd", Name: market, Compute: name}
		if m := chipRe.FindStringSubmatch(chip); m != nil {
			g.PCIID = pciID("1002", m[1])
		}
		g.VRAMGB = round2(float64(vramKB) / (1 << 20))
		gpus = append(gpus, g)
	}
	return gpus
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
