package hwinfo

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
)

// cim runs `Get-CimInstance <class> | Select-Object <props> | ConvertTo-Json -Compress` and
// returns the result as a list of objects (PowerShell emits a bare object for a single row, null for none).
func (d *detector) cim(class, props string) ([]map[string]any, error) {
	script := fmt.Sprintf("Get-CimInstance %s | Select-Object %s | ConvertTo-Json -Compress", class, props)
	out, err := d.r.Run(d.ctx, "powershell", "-NoProfile", "-NonInteractive", "-Command", script)
	if err != nil {
		return nil, err
	}
	return decodeObjs(out)
}

func decodeObjs(b []byte) ([]map[string]any, error) {
	b = bytes.TrimSpace(bytes.TrimPrefix(bytes.TrimSpace(b), []byte("\xef\xbb\xbf")))
	if len(b) == 0 || string(b) == "null" {
		return nil, nil
	}
	if b[0] == '{' {
		var m map[string]any
		if err := json.Unmarshal(b, &m); err != nil {
			return nil, err
		}
		return []map[string]any{m}, nil
	}
	var l []map[string]any
	return l, json.Unmarshal(b, &l)
}

var smbiosMem = map[int]string{20: "DDR", 21: "DDR2", 24: "DDR3", 26: "DDR4", 27: "LPDDR", 28: "LPDDR2", 29: "LPDDR3", 30: "LPDDR4", 34: "DDR5", 35: "LPDDR5"}

var pnpRe = regexp.MustCompile(`VEN_([0-9A-Fa-f]{4})&DEV_([0-9A-Fa-f]{4})(?:&SUBSYS_([0-9A-Fa-f]{4})([0-9A-Fa-f]{4}))?`)

func (d *detector) windows() {
	d.winCPU()
	d.winRAM()
	n := d.nvidia()
	d.winGPUs(n)
	d.winRegistryVRAM()
	d.vulkan()
	d.winROCm()
	d.winOS()
	if rows, err := d.cim("Win32_Battery", "Name"); err != nil {
		d.warn("Win32_Battery query failed: %v", err)
	} else {
		l := len(rows) > 0
		d.hw.Laptop = &l
	}
}

func (d *detector) winCPU() {
	c := &d.hw.CPU
	rows, err := d.cim("Win32_Processor", "Name,Manufacturer,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,L3CacheSize")
	if err != nil || len(rows) == 0 {
		d.warn("Win32_Processor query failed: %v", err)
	}
	for i, r := range rows {
		if i == 0 {
			c.Model = strings.TrimSpace(str(r["Name"]))
			c.Vendor = vendorName(str(r["Manufacturer"]))
			c.BaseMHz = int(num(r["MaxClockSpeed"]))
		}
		c.Cores += int(num(r["NumberOfCores"]))
		c.Threads += int(num(r["NumberOfLogicalProcessors"]))
		c.L3MB += num(r["L3CacheSize"]) / 1024
	}
	c.Sockets = max(1, len(rows)) // Win32_Processor has one row per socket
	d.liveCPU()
}

func (d *detector) winRAM() {
	rows, err := d.cim("Win32_PhysicalMemory", "Capacity,Speed,ConfiguredClockSpeed,SMBIOSMemoryType")
	var total float64
	for _, r := range rows {
		total += num(r["Capacity"])
		d.hw.RAM.DIMMs++
		if t := smbiosMem[int(num(r["SMBIOSMemoryType"]))]; t != "" {
			d.hw.RAM.Type = t
		}
		sp := int(num(r["ConfiguredClockSpeed"]))
		if sp == 0 {
			sp = int(num(r["Speed"]))
		}
		if sp > d.hw.RAM.SpeedMTs {
			d.hw.RAM.SpeedMTs = sp
		}
	}
	if total > 0 {
		d.hw.RAM.TotalGB = round2(total / (1 << 30))
	} else {
		d.warn("Win32_PhysicalMemory unavailable: %v", err)
	}
}

func (d *detector) winOS() {
	d.hw.OS.Name = "Windows"
	rows, err := d.cim("Win32_OperatingSystem", "Caption,Version,BuildNumber,TotalVisibleMemorySize")
	if err != nil || len(rows) == 0 {
		d.warn("Win32_OperatingSystem query failed: %v", err)
		return
	}
	r := rows[0]
	d.hw.OS.Name = strings.TrimSpace(strings.TrimPrefix(str(r["Caption"]), "Microsoft "))
	d.hw.OS.Version = str(r["Version"])
	d.hw.OS.Kernel = "NT build " + str(r["BuildNumber"])
	if d.hw.RAM.TotalGB == 0 {
		if kb := num(r["TotalVisibleMemorySize"]); kb > 0 {
			d.hw.RAM.TotalGB = round2(kb / (1 << 20))
		}
	}
}

// winGPUs adds non-NVIDIA adapters from Win32_VideoController (NVIDIA comes from nvidia-smi,
// or from here with a warning if nvidia-smi was unavailable).
func (d *detector) winGPUs(nvCount int) {
	rows, err := d.cim("Win32_VideoController", "Name,PNPDeviceID,AdapterRAM,DriverVersion")
	if err != nil {
		d.warn("Win32_VideoController query failed: %v", err)
		return
	}
	for _, r := range rows {
		m := pnpRe.FindStringSubmatch(str(r["PNPDeviceID"]))
		if m == nil {
			continue // virtual / remote adapters
		}
		vendorID := strings.ToLower(m[1])
		g := schemaGPU(vendorID, str(r["Name"]))
		if g.Vendor == "" || (g.Vendor == "nvidia" && nvCount > 0) {
			continue
		}
		g.PCIID = pciID(m[1], m[2])
		if m[3] != "" {
			g.SubsysID = pciID(m[4], m[3]) // SUBSYS_<device><vendor>
		}
		g.Driver = str(r["DriverVersion"])
		g.VRAMGB = round2(num(r["AdapterRAM"]) / (1 << 30))
		if g.Vendor == "nvidia" {
			d.warn("NVIDIA GPU found via WMI but nvidia-smi unavailable; VRAM from WMI is capped at 4 GB")
		} else if num(r["AdapterRAM"]) >= 4293918720 {
			d.warn("GPU %s: WMI AdapterRAM is capped at 4 GB and may undercount VRAM", g.Name)
		}
		d.hw.GPUs = append(d.hw.GPUs, g)
	}
}

// winRegVRAMScript lists display adapters' 64-bit VRAM size from the driver registry keys; WMI's
// AdapterRAM is a 32-bit field capped at 4 GB.
const winRegVRAMScript = `$b='HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'; ` +
	`Get-ChildItem $b -ErrorAction SilentlyContinue | Where-Object { $_.PSChildName -match '^\d{4}$' } | ForEach-Object { ` +
	`$p=Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue; [pscustomobject]@{Match=$p.MatchingDeviceId; Mem=$p.'HardwareInformation.qwMemorySize'} } | ConvertTo-Json -Compress; exit 0`

var regDevRe = regexp.MustCompile(`(?i)VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})`)

// winRegistryVRAM replaces WMI's capped VRAM with the registry's qwMemorySize and marks small-VRAM
// AMD/Intel adapters that share system memory as integrated.
func (d *detector) winRegistryVRAM() {
	// Non-fatal registry errors can make PowerShell exit non-zero; use whatever JSON it printed.
	out, _ := d.r.Run(d.ctx, "powershell", "-NoProfile", "-NonInteractive", "-Command", winRegVRAMScript)
	if len(out) == 0 {
		return
	}
	rows, err := decodeObjs(out)
	if err != nil {
		return
	}
	mem := map[string]float64{}
	for _, r := range rows {
		if m := regDevRe.FindStringSubmatch(str(r["Match"])); m != nil && num(r["Mem"]) > 0 {
			mem[pciID(m[1], m[2])] = num(r["Mem"])
		}
	}
	kept := d.warnings[:0]
	fixed := map[string]bool{}
	for i := range d.hw.GPUs {
		g := &d.hw.GPUs[i]
		if b, ok := mem[g.PCIID]; ok && g.Vendor != "nvidia" {
			g.VRAMGB = round2(b / (1 << 30))
			fixed[g.Name] = true
		}
		if g.Vendor != "nvidia" && g.VRAMGB > 0 && g.VRAMGB <= 2 && strings.Contains(strings.ToLower(g.Name), "graphics") {
			g.Integrated = true
		}
	}
	for _, w := range d.warnings {
		drop := false
		for n := range fixed {
			if strings.Contains(w, n) && strings.Contains(w, "capped at 4 GB") {
				drop = true
			}
		}
		if !drop {
			kept = append(kept, w)
		}
	}
	d.warnings = kept
}

// winROCmScript reports the HIP SDK (ROCm for Windows) install: HIP_PATH and the versions under Program Files\AMD\ROCm.
const winROCmScript = `$r=@{hip_path=$env:HIP_PATH; versions=@()}; $d=Join-Path $env:ProgramFiles 'AMD\ROCm'; ` +
	`if (Test-Path $d) { $r.versions=@(Get-ChildItem $d -Directory | Select-Object -ExpandProperty Name) }; $r | ConvertTo-Json -Compress; exit 0`

var rocmVerRe = regexp.MustCompile(`(\d+\.\d+(?:\.\d+)?)`)

// winROCm records the newest installed HIP SDK version as runtime "rocm" (Windows ships ROCm as the HIP SDK).
func (d *detector) winROCm() {
	out, _ := d.r.Run(d.ctx, "powershell", "-NoProfile", "-NonInteractive", "-Command", winROCmScript)
	if len(out) == 0 {
		return
	}
	rows, err := decodeObjs(out)
	if err != nil || len(rows) == 0 {
		return
	}
	best := ""
	if vs, ok := rows[0]["versions"].([]any); ok {
		for _, v := range vs {
			if m := rocmVerRe.FindString(str(v)); m != "" && versionLess(best, m) {
				best = m
			}
		}
	}
	if best == "" {
		if m := rocmVerRe.FindString(str(rows[0]["hip_path"])); m != "" {
			best = m
		}
	}
	if best != "" {
		d.setRuntime("rocm", best)
	}
}
