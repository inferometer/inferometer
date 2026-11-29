package hwinfo

import (
	"io/fs"
	"path"
	"regexp"
	"sort"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

func (d *detector) linux() {
	d.linuxCPU()
	d.linuxRAM()
	n := d.nvidia()
	d.sysfsGPUs(n)
	if len(d.hw.GPUs) == 0 {
		// WSL2 (Salad AMD nodes) and some containers expose /dev/dxg but no /sys/class/drm card, so the
		// sysfs path finds nothing even though amd-smi or rocminfo can see the GPU.
		d.amdSMIGPUs()
	}
	if len(d.hw.GPUs) == 0 {
		d.rocmInfoGPUs()
	}
	d.vulkan()
	d.linuxOS()
	d.linuxLaptop()
	for _, g := range d.hw.GPUs {
		if g.Name == "" {
			d.warn("GPU %s: name unknown", g.PCIID)
		}
	}
}

func vendorName(v string) string {
	switch v {
	case "AuthenticAMD":
		return "AMD"
	case "GenuineIntel":
		return "Intel"
	}
	return v
}

var isaMap = map[string]string{
	"sse4_2": "sse4.2", "avx": "avx", "avx2": "avx2", "fma": "fma", "f16c": "f16c",
	"avx512f": "avx512f", "avx512bw": "avx512bw", "avx512vl": "avx512vl", "avx512_vnni": "avx512vnni",
	"avx512_bf16": "avx512bf16", "avx_vnni": "avxvnni", "amx_tile": "amx", "amx_bf16": "amx_bf16", "amx_int8": "amx_int8",
	"asimd": "neon", "sve": "sve", "sve2": "sve2", "i8mm": "i8mm", "bf16": "bf16", "asimddp": "dotprod",
}

func (d *detector) linuxCPU() {
	c := &d.hw.CPU
	txt, ok := d.readFile("proc/cpuinfo")
	if !ok {
		d.warn("cannot read /proc/cpuinfo")
	}
	type core struct{ pkg, id string }
	cores := map[core]bool{}
	pkgs := map[string]bool{}
	var curPkg, curCore string
	threads := 0
	var cpuCores, siblings int
	isa := map[string]bool{}
	for _, ln := range strings.Split(txt, "\n") {
		k, v, found := strings.Cut(ln, ":")
		if !found {
			continue
		}
		k, v = strings.TrimSpace(k), strings.TrimSpace(v)
		switch k {
		case "processor":
			threads++
			curPkg, curCore = "", ""
		case "vendor_id":
			if c.Vendor == "" {
				c.Vendor = vendorName(v)
			}
		case "model name", "Model Name":
			if c.Model == "" {
				c.Model = v
			}
		case "cpu family":
			if c.CPUID == nil {
				c.CPUID = &schema.CPUID{}
			}
			if c.CPUID.Family == 0 {
				c.CPUID.Family = atoi(v)
			}
		case "model":
			if c.CPUID == nil {
				c.CPUID = &schema.CPUID{}
			}
			if c.CPUID.Model == 0 {
				c.CPUID.Model = atoi(v)
			}
		case "stepping":
			if c.CPUID == nil {
				c.CPUID = &schema.CPUID{}
			}
			if c.CPUID.Stepping == 0 {
				c.CPUID.Stepping = atoi(v)
			}
		case "physical id":
			curPkg = v
			pkgs[v] = true
		case "core id":
			curCore = v
			cores[core{curPkg, curCore}] = true
		case "cpu cores":
			cpuCores = atoi(v)
		case "siblings":
			siblings = atoi(v)
		case "flags", "Features":
			for _, f := range strings.Fields(v) {
				if n, ok := isaMap[f]; ok {
					isa[n] = true
				}
			}
		}
	}
	c.Threads = threads
	c.Cores = len(cores)
	if c.Cores == 0 && cpuCores > 0 {
		c.Cores = cpuCores
		if siblings > 0 && threads > siblings {
			c.Cores = cpuCores * (threads / siblings)
		}
	}
	c.Sockets = max(1, len(pkgs))
	if nodes, err := fs.Glob(d.o.FS, "sys/devices/system/node/node[0-9]*"); err == nil && len(nodes) > 0 {
		c.NUMANodes = len(nodes)
	}
	// Intel hybrid: logical CPUs per core type (E cores have no SMT; P cores usually 2 threads).
	if pl, ok := d.readFile("sys/devices/cpu_core/cpus"); ok {
		if el, ok := d.readFile("sys/devices/cpu_atom/cpus"); ok {
			p, e := cpuListLen(pl), cpuListLen(el)
			if p > 0 && e > 0 {
				c.ECores = e
				c.PCores = p
				if c.Threads > c.Cores && p%2 == 0 {
					c.PCores = p / 2
				}
			}
		}
	}
	for k := range isa {
		c.ISA = append(c.ISA, k)
	}
	sort.Strings(c.ISA)
	// frequency + L3 from sysfs
	if v, ok := d.readFile("sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"); ok {
		c.BoostMHz = atoi(v) / 1000
	}
	if v, ok := d.readFile("sys/devices/system/cpu/cpu0/cpufreq/base_frequency"); ok {
		c.BaseMHz = atoi(v) / 1000
	}
	c.L3MB = d.linuxL3()
	d.liveCPU()
	if c.Model == "" {
		d.warn("CPU model unknown")
	}
}

// linuxL3 sums L3 size over distinct sharing domains.
func (d *detector) linuxL3() float64 {
	ents, err := fs.ReadDir(d.o.FS, "sys/devices/system/cpu")
	if err != nil {
		return 0
	}
	seen := map[string]bool{}
	var total float64
	for _, e := range ents {
		n := e.Name()
		if !strings.HasPrefix(n, "cpu") || len(n) < 4 || n[3] < '0' || n[3] > '9' {
			continue
		}
		base := path.Join("sys/devices/system/cpu", n, "cache")
		idx, _ := fs.ReadDir(d.o.FS, base)
		for _, i := range idx {
			p := path.Join(base, i.Name())
			if lv, _ := d.readFile(path.Join(p, "level")); lv != "3" {
				continue
			}
			shared, _ := d.readFile(path.Join(p, "shared_cpu_list"))
			if seen[shared] {
				continue
			}
			seen[shared] = true
			sz, _ := d.readFile(path.Join(p, "size"))
			switch {
			case strings.HasSuffix(sz, "K"):
				total += atof(strings.TrimSuffix(sz, "K")) / 1024
			case strings.HasSuffix(sz, "M"):
				total += atof(strings.TrimSuffix(sz, "M"))
			}
		}
	}
	return total
}

func (d *detector) linuxRAM() {
	txt, ok := d.readFile("proc/meminfo")
	if !ok {
		d.warn("cannot read /proc/meminfo")
		return
	}
	for _, ln := range strings.Split(txt, "\n") {
		if strings.HasPrefix(ln, "MemTotal:") {
			f := strings.Fields(ln)
			if len(f) >= 2 {
				d.hw.RAM.TotalGB = round2(atof(f[1]) / (1 << 20))
			}
		}
	}
	if d.hw.RAM.TotalGB == 0 {
		d.warn("MemTotal not found")
	}
	// systemd-udev exposes SMBIOS memory devices to unprivileged users (systemd >= 248).
	if d.has("udevadm") {
		if out, err := d.r.Run(d.ctx, "udevadm", "info", "/sys/devices/virtual/dmi/id"); err == nil {
			parseUdevMemory(string(out), &d.hw.RAM)
		}
	}
	// dmidecode only if readable without privileges; never sudo. Absence is not a warning.
	if d.has("dmidecode") {
		if out, err := d.r.Run(d.ctx, "dmidecode", "-t", "17"); err == nil {
			parseDMI(string(out), &d.hw.RAM)
		}
	}
}

// parseDMI fills type, speed and DIMM count from `dmidecode -t 17` output.
func parseDMI(s string, ram *schema.RAM) {
	dimms := 0
	for _, blk := range strings.Split(s, "Memory Device") {
		var size, typ string
		var speed int
		for _, ln := range strings.Split(blk, "\n") {
			k, v, ok := strings.Cut(strings.TrimSpace(ln), ":")
			if !ok {
				continue
			}
			v = strings.TrimSpace(v)
			switch strings.TrimSpace(k) {
			case "Size":
				size = v
			case "Type":
				typ = v
			case "Configured Memory Speed", "Configured Clock Speed":
				speed = atoi(strings.Fields(v + " 0")[0])
			case "Speed":
				if speed == 0 {
					speed = atoi(strings.Fields(v + " 0")[0])
				}
			}
		}
		if size == "" || strings.HasPrefix(size, "No Module") || strings.HasPrefix(size, "0") {
			continue
		}
		dimms++
		if strings.HasPrefix(typ, "DDR") || strings.HasPrefix(typ, "LPDDR") {
			ram.Type = typ
		}
		if speed > ram.SpeedMTs {
			ram.SpeedMTs = speed
		}
	}
	if dimms > 0 {
		ram.DIMMs = dimms
	}
}

func (d *detector) linuxOS() {
	o := &d.hw.OS
	o.Name = "Linux"
	if txt, ok := d.readFile("etc/os-release"); ok {
		kv := map[string]string{}
		for _, ln := range strings.Split(txt, "\n") {
			if k, v, ok := strings.Cut(ln, "="); ok {
				kv[k] = strings.Trim(v, `"'`)
			}
		}
		if kv["NAME"] != "" {
			o.Name = kv["NAME"]
		}
		o.Version = kv["VERSION_ID"]
	} else {
		d.warn("cannot read /etc/os-release")
	}
	ver, _ := d.readFile("proc/version")
	if k, ok := d.readFile("proc/sys/kernel/osrelease"); ok {
		o.Kernel = k
	} else if f := strings.Fields(ver); len(f) >= 3 {
		o.Kernel = f[2]
	}
	lv := strings.ToLower(ver)
	o.WSL = strings.Contains(lv, "microsoft")
	if _, err := fs.Stat(d.o.FS, ".dockerenv"); err == nil {
		o.Container = true
	} else if _, err := fs.Stat(d.o.FS, "run/.containerenv"); err == nil {
		o.Container = true
	} else if cg, ok := d.readFile("proc/1/cgroup"); ok {
		for _, w := range []string{"docker", "kubepods", "containerd", "lxc", "libpod"} {
			if strings.Contains(cg, w) {
				o.Container = true
			}
		}
	}
}

// linuxLaptop: a system battery (not a peripheral with scope=Device) means laptop.
// Unknown (nil) if /sys/class/power_supply is unreadable or in WSL.
func (d *detector) linuxLaptop() {
	if d.hw.OS.WSL {
		return
	}
	ents, err := fs.ReadDir(d.o.FS, "sys/class/power_supply")
	if err != nil {
		return
	}
	laptop := false
	for _, e := range ents {
		p := path.Join("sys/class/power_supply", e.Name())
		if t, _ := d.readFile(path.Join(p, "type")); t == "Battery" {
			if sc, _ := d.readFile(path.Join(p, "scope")); sc != "Device" {
				laptop = true
			}
		}
	}
	d.hw.Laptop = &laptop
}

// cpuListLen counts CPUs in a sysfs list like "0-15,32-47".
func cpuListLen(s string) int {
	n := 0
	for _, part := range strings.Split(strings.TrimSpace(s), ",") {
		if part == "" {
			continue
		}
		a, b, rng := strings.Cut(part, "-")
		if !rng {
			n++
			continue
		}
		if x, y := atoi(a), atoi(b); y >= x {
			n += y - x + 1
		}
	}
	return n
}

var udevMemRe = regexp.MustCompile(`^E: MEMORY_DEVICE_(\d+)_([A-Z_]+)=(.*)$`)

// parseUdevMemory fills type, speed (configured, else rated), populated DIMMs and channel count
// (distinct "CHANNEL x" in bank locators) from `udevadm info /sys/devices/virtual/dmi/id`.
func parseUdevMemory(out string, ram *schema.RAM) {
	type dimm struct {
		size, speed, conf int
		typ, bank         string
	}
	ds := map[string]*dimm{}
	for _, ln := range strings.Split(out, "\n") {
		m := udevMemRe.FindStringSubmatch(strings.TrimSpace(ln))
		if m == nil {
			continue
		}
		dd := ds[m[1]]
		if dd == nil {
			dd = &dimm{}
			ds[m[1]] = dd
		}
		switch m[2] {
		case "SIZE":
			dd.size = atoi(m[3])
		case "SPEED_MTS":
			dd.speed = atoi(m[3])
		case "CONFIGURED_SPEED_MTS":
			dd.conf = atoi(m[3])
		case "TYPE":
			dd.typ = m[3]
		case "BANK_LOCATOR":
			dd.bank = m[3]
		}
	}
	chans := map[string]bool{}
	n := 0
	for _, dd := range ds {
		if dd.size <= 0 {
			continue // empty slot
		}
		n++
		sp := dd.conf
		if sp == 0 {
			sp = dd.speed
		}
		if sp > ram.SpeedMTs {
			ram.SpeedMTs = sp
		}
		if ram.Type == "" && dd.typ != "" && dd.typ != "Unknown" {
			ram.Type = dd.typ
		}
		if i := strings.Index(strings.ToUpper(dd.bank), "CHANNEL "); i >= 0 && len(dd.bank) > i+8 {
			chans[strings.ToUpper(dd.bank[i+8:i+9])] = true
		}
	}
	if n > 0 {
		ram.DIMMs = n
	}
	if len(chans) > 0 {
		ram.Channels = len(chans)
	}
}
