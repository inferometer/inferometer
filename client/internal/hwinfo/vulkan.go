package hwinfo

import (
	"regexp"
	"strings"
)

var vkInstRe = regexp.MustCompile(`Vulkan Instance Version:\s*([0-9.]+)`)

// vulkan records the Vulkan instance version and names any GPU still lacking a name
// (matched by vendorID:deviceID) from `vulkaninfo --summary`.
func (d *detector) vulkan() {
	if !d.has("vulkaninfo") {
		return
	}
	out, err := d.r.Run(d.ctx, "vulkaninfo", "--summary")
	if err != nil {
		d.warn("vulkaninfo failed: %v", err)
		return
	}
	s := string(out)
	if m := vkInstRe.FindStringSubmatch(s); m != nil {
		d.setRuntime("vulkan", m[1])
	}
	names := map[string]string{}
	integrated := map[string]bool{}
	drivers := map[string]string{}
	var ven, dev, name, typ, drv string
	flush := func() {
		if ven != "" && dev != "" && name != "" {
			names[pciID(ven, dev)] = name
		}
		if ven != "" && dev != "" && strings.Contains(typ, "INTEGRATED") {
			integrated[pciID(ven, dev)] = true
		}
		if ven != "" && dev != "" && drv != "" {
			drivers[pciID(ven, dev)] = drv
		}
		ven, dev, name, typ, drv = "", "", "", "", ""
	}
	for _, ln := range strings.Split(s, "\n") {
		ln = strings.TrimSpace(ln)
		if strings.HasPrefix(ln, "GPU") && strings.HasSuffix(ln, ":") {
			flush()
			continue
		}
		k, v, ok := strings.Cut(ln, "=")
		if !ok {
			continue
		}
		switch strings.TrimSpace(k) {
		case "vendorID":
			ven = strings.TrimSpace(v)
		case "deviceID":
			dev = strings.TrimSpace(v)
		case "deviceName":
			name = strings.TrimSpace(v)
		case "deviceType":
			typ = strings.TrimSpace(v)
		case "driverInfo":
			drv = strings.TrimSpace(v)
		}
	}
	flush()
	for i := range d.hw.GPUs {
		g := &d.hw.GPUs[i]
		if integrated[g.PCIID] {
			g.Integrated = true
		}
		// AMD on Windows: WMI reports the internal driver build (32.0.x); vulkaninfo's driverInfo carries the
		// user-facing Adrenalin version (e.g. "26.11.2 (LLPC)"). Prefer it, keeping the build in parentheses.
		if dv, ok := drivers[g.PCIID]; ok && g.Vendor == "amd" {
			ver := strings.TrimSpace(strings.SplitN(dv, "(", 2)[0])
			if ver != "" && !strings.HasPrefix(g.Driver, ver) {
				if g.Driver != "" {
					g.Driver = ver + " (" + g.Driver + ")"
				} else {
					g.Driver = ver
				}
			}
		}
		if g.Name == "" && g.PCIID != "" {
			if n, ok := names[g.PCIID]; ok {
				g.Name = n
			}
		}
	}
}
