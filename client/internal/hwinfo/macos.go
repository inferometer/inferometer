package hwinfo

import (
	"encoding/json"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

func schemaGPU(vendorID, name string) schema.GPU {
	g := schema.GPU{Name: name}
	switch vendorID {
	case "10de":
		g.Vendor = "nvidia"
	case "1002":
		g.Vendor = "amd"
	case "8086":
		g.Vendor = "intel"
		g.Integrated = !strings.Contains(strings.ToLower(name), "arc")
	}
	return g
}

func (d *detector) sysctl(key string) string {
	out, err := d.r.Run(d.ctx, "sysctl", "-n", key)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

// profiler returns the array under the data type key of `system_profiler <type> -json`.
func (d *detector) profiler(typ string) []map[string]any {
	out, err := d.r.Run(d.ctx, "system_profiler", typ, "-json")
	if err != nil {
		d.warn("system_profiler %s failed: %v", typ, err)
		return nil
	}
	var root map[string][]map[string]any
	if err := json.Unmarshal(out, &root); err != nil {
		d.warn("system_profiler %s unparsable: %v", typ, err)
		return nil
	}
	return root[typ]
}

// macVRAMGB reads a system_profiler size such as "4 GB" or "1536 MB".
func macVRAMGB(s string) float64 {
	f := strings.Fields(s)
	if len(f) == 0 {
		return 0
	}
	v := atof(f[0])
	if len(f) > 1 && strings.EqualFold(f[1], "MB") {
		v = round2(v / 1024)
	}
	return v
}

func (d *detector) macos() {
	c := &d.hw.CPU
	c.Model = d.sysctl("machdep.cpu.brand_string")
	c.Cores = atoi(d.sysctl("hw.physicalcpu"))
	c.Threads = atoi(d.sysctl("hw.logicalcpu"))
	c.Sockets = 1
	if p, e := atoi(d.sysctl("hw.perflevel0.physicalcpu")), atoi(d.sysctl("hw.perflevel1.physicalcpu")); p > 0 && e > 0 {
		c.PCores, c.ECores = p, e
	}
	hwp := d.profiler("SPHardwareDataType")
	if c.Model == "" && len(hwp) > 0 {
		c.Model = str(hwp[0]["chip_type"])
	}
	apple := strings.HasPrefix(c.Model, "Apple")
	if apple {
		c.Vendor = "Apple"
		c.ISA = []string{"neon"}
	} else if strings.Contains(c.Model, "Intel") {
		c.Vendor = "Intel"
	}
	d.liveCPU()
	if mem := atof(d.sysctl("hw.memsize")); mem > 0 {
		d.hw.RAM.TotalGB = round2(mem / (1 << 30))
	} else {
		d.warn("hw.memsize unavailable")
	}
	if apple {
		d.hw.RAM.Type = "unified"
	} else {
		for _, it := range d.profiler("SPMemoryDataType") {
			items, _ := it["_items"].([]any)
			for _, x := range items {
				if m, ok := x.(map[string]any); ok {
					d.hw.RAM.DIMMs++
					d.hw.RAM.Type = str(m["dimm_type"])
					if sp := atoi(strings.Fields(str(m["dimm_speed"]) + " 0")[0]); sp > d.hw.RAM.SpeedMTs {
						d.hw.RAM.SpeedMTs = sp
					}
				}
			}
		}
	}
	for _, g := range d.profiler("SPDisplaysDataType") {
		name := str(g["sppci_model"])
		if name == "" {
			name = str(g["_name"])
		}
		gpu := schema.GPU{Name: name}
		fam := strings.TrimPrefix(str(g["spdisplays_mtlgpufamilysupport"]), "spdisplays_")
		if apple {
			gpu.Vendor, gpu.Integrated, gpu.VRAMGB, gpu.Compute = "apple", true, d.hw.RAM.TotalGB, fam
		} else {
			gpu.Vendor = strings.ToLower(strings.TrimPrefix(str(g["spdisplays_vendor"]), "sppci_vendor_"))
			gpu.VRAMGB = macVRAMGB(str(g["spdisplays_vram"]))
			if shared := macVRAMGB(str(g["spdisplays_vram_shared"])); gpu.VRAMGB == 0 && shared > 0 {
				gpu.VRAMGB, gpu.Integrated = shared, true // an Intel GPU without memory of its own
			}
		}
		d.hw.GPUs = append(d.hw.GPUs, gpu)
		if fam != "" {
			d.setRuntime("metal", fam)
		}
	}
	d.hw.OS.Name = "macOS"
	if out, err := d.r.Run(d.ctx, "sw_vers"); err == nil {
		for _, ln := range strings.Split(string(out), "\n") {
			if k, v, ok := strings.Cut(ln, ":"); ok && strings.TrimSpace(k) == "ProductVersion" {
				d.hw.OS.Version = strings.TrimSpace(v)
			}
		}
	} else {
		d.warn("sw_vers failed: %v", err)
	}
	if out, err := d.r.Run(d.ctx, "uname", "-r"); err == nil {
		d.hw.OS.Kernel = strings.TrimSpace(string(out))
	}
	if out, err := d.r.Run(d.ctx, "pmset", "-g", "batt"); err == nil {
		l := strings.Contains(string(out), "InternalBattery")
		d.hw.Laptop = &l
	}
}
