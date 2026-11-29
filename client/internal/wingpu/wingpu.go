// Package wingpu reads Windows GPU load from the built-in "GPU Engine" / "GPU Adapter Memory"
// performance counters (the same data Task Manager shows). It works for every vendor, including
// AMD and Intel, which have no nvidia-smi equivalent on Windows. The package is pure Go (no build
// tags) so the parsing and LUID mapping are testable everywhere; only the PowerShell scripts
// below run on Windows.
//
// Limits: the counters expose utilization and dedicated-memory usage only. There is no power,
// clock or temperature (leave those unset), and utilization is the busiest 3D/Compute engine,
// the way Task Manager reports it, not a hardware "gpu_busy_percent".
//
// Wire format (tab separated, one record per line, emitted by StreamScript / SnapshotScript):
//
//	L <luid> <vendor hex4> <device hex4> <dedicated bytes>   adapter table from the DirectX registry (once)
//	S <instance> <value>                                      one counter sample (engine or adapter memory)
//	T                                                         end of one sampling tick
//
// <luid> is "luid_0x<high>_0x<low>" in lowercase, matching the counter instance names.
package wingpu

import (
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// scriptHead prints the adapter table. HKLM:\SOFTWARE\Microsoft\DirectX\<guid> holds AdapterLuid (QWORD),
// VendorId, DeviceId and DedicatedVideoMemory for every DXGI adapter, which is what lets us map
// counter LUIDs to PCI ids without DXGI/CGO.
const scriptHead = `$ErrorActionPreference='SilentlyContinue'; $t=[char]9; $ic=[cultureinfo]::InvariantCulture
function O($a){ [Console]::Out.WriteLine(($a -join $t)) }
function V($x){ [string]::Format($ic,'{0}',[double]$x) }
Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\DirectX' | ForEach-Object { $p=Get-ItemProperty $_.PSPath
  if($null -ne $p.AdapterLuid -and $null -ne $p.VendorId){ $l=[int64]$p.AdapterLuid
    O @('L',('luid_0x{0:x8}_0x{1:x8}' -f ($l -shr 32),($l -band 0xFFFFFFFF)),('{0:x4}' -f [int]$p.VendorId),('{0:x4}' -f [int]$p.DeviceId),[string][int64]$p.DedicatedVideoMemory) } }
`

// cimTick emits one tick from the CIM formatted-data classes. Their Name values are invariant
// (English) on every Windows locale, unlike Get-Counter paths.
const cimTick = `Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine | Where-Object { $_.Name -match 'engtype_(3D|Compute)' } | ForEach-Object { O @('S',$_.Name,(V $_.UtilizationPercentage)) }
Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | ForEach-Object { O @('S',$_.Name,(V $_.DedicatedUsage)) }
O @('T')
`

// StreamScript runs until killed: Get-Counter -Continuous at 1 Hz, falling back to polling the CIM
// classes when the English counter paths do not exist (localized Windows, where Get-Counter paths
// are translated) or Get-Counter fails immediately.
const StreamScript = scriptHead + `$ok=$false
try {
  Get-Counter -Counter @('\GPU Engine(*engtype_3D)\Utilization Percentage','\GPU Engine(*engtype_Compute*)\Utilization Percentage','\GPU Adapter Memory(*)\Dedicated Usage') -Continuous -SampleInterval 1 -ErrorAction Stop | ForEach-Object {
    $ok=$true; foreach($s in $_.CounterSamples){ if($s.InstanceName){ O @('S',$s.InstanceName,(V $s.CookedValue)) } }; O @('T') }
} catch {}
if(-not $ok){ while($true){ ` + cimTick + `Start-Sleep -Seconds 1 } }
`

// SnapshotScript takes one reading through CIM and exits (used by the locality probe).
const SnapshotScript = scriptHead + cimTick

// PowerShellArgs wraps script for powershell.exe.
func PowerShellArgs(script string) []string {
	return []string{"-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script}
}

// Adapter is one row of the registry adapter table.
type Adapter struct {
	Key      string // luid_0x..._0x...
	PCIID    string // "1002:7550" lowercase, matches hwinfo GPU.PCIID
	MemBytes float64
}

// Reading is one adapter's aggregated state for a tick.
type Reading struct {
	UtilPct  float64
	MemBytes float64
	HasUtil  bool
	HasMem   bool
}

// Tick maps a LUID key to its reading.
type Tick map[string]Reading

// Parser consumes wire-format lines and yields a Tick at each "T" line.
type Parser struct {
	Adapters map[string]Adapter
	eng      map[string]map[string]float64 // luid -> engine -> summed % across processes
	mem      map[string]float64
}

func NewParser() *Parser {
	return &Parser{Adapters: map[string]Adapter{}, eng: map[string]map[string]float64{}, mem: map[string]float64{}}
}

var (
	engRe = regexp.MustCompile(`(?i)(luid_0x[0-9a-f]+_0x[0-9a-f]+)_phys_(\d+)_eng_(\d+)_engtype_(.+)$`)
	memRe = regexp.MustCompile(`(?i)^(luid_0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+$`)
)

// Feed handles one line. It returns (tick, true) when the line ends a tick.
func (p *Parser) Feed(line string) (Tick, bool) {
	line = strings.TrimRight(line, "\r\n")
	f := strings.Split(line, "\t")
	switch f[0] {
	case "L":
		if len(f) >= 5 {
			mem, _ := strconv.ParseFloat(strings.TrimSpace(f[4]), 64)
			k := strings.ToLower(f[1])
			p.Adapters[k] = Adapter{Key: k, PCIID: strings.ToLower(f[2]) + ":" + strings.ToLower(f[3]), MemBytes: mem}
		}
	case "S":
		if len(f) >= 3 {
			v, err := strconv.ParseFloat(strings.TrimSpace(f[2]), 64)
			if err != nil || math.IsNaN(v) || v < 0 {
				return nil, false
			}
			p.sample(f[1], v)
		}
	case "T":
		t := p.flush()
		return t, true
	}
	return nil, false
}

func (p *Parser) sample(inst string, v float64) {
	if m := engRe.FindStringSubmatch(inst); m != nil {
		typ := strings.ToLower(strings.TrimSpace(m[4]))
		if typ != "3d" && !strings.HasPrefix(typ, "compute") {
			return
		}
		k := strings.ToLower(m[1])
		if p.eng[k] == nil {
			p.eng[k] = map[string]float64{}
		}
		p.eng[k][m[2]+"/"+m[3]+"/"+typ] += v // sum over processes sharing one engine
		return
	}
	if m := memRe.FindStringSubmatch(inst); m != nil {
		p.mem[strings.ToLower(m[1])] += v // sum over physical adapters of one LUID
	}
}

func (p *Parser) flush() Tick {
	t := Tick{}
	for k, engines := range p.eng {
		r := t[k]
		for _, v := range engines {
			r.UtilPct, r.HasUtil = math.Max(r.UtilPct, math.Min(v, 100)), true // busiest engine, like Task Manager
		}
		t[k] = r
	}
	for k, v := range p.mem {
		r := t[k]
		r.MemBytes, r.HasMem = v, true
		t[k] = r
	}
	p.eng, p.mem = map[string]map[string]float64{}, map[string]float64{}
	return t
}

// HWGPU is the subset of a detected GPU needed for mapping.
type HWGPU struct {
	Index  int
	PCIID  string
	VRAMGB float64
}

// Map assigns counter LUIDs to hardware GPU indices. Heuristic, in order:
//  1. PCI id: the DirectX registry gives vendor:device per LUID; equal ids pair up in ascending LUID
//     order with hardware entries in detection order.
//  2. Dedicated memory: remaining adapters with a known dedicated size pair with the remaining
//     hardware GPU whose VRAM is within 5%.
//  3. Order: if there is no adapter table at all (registry unreadable) and the number of LUIDs seen
//     equals the number of unmapped hardware GPUs, pair by ascending LUID. LUIDs are assigned at boot
//     so this can be wrong on multi-GPU machines; it is only used when nothing better exists.
//
// Adapters absent from hw (e.g. "Microsoft Basic Render Driver", NVIDIA when nvidia-smi covers it)
// stay unmapped and are ignored.
func Map(adapters map[string]Adapter, seen []string, hw []HWGPU) map[string]int {
	out := map[string]int{}
	used := map[int]bool{}
	keys := append([]string(nil), seen...)
	for k := range adapters {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	keys = uniq(keys)
	for _, k := range keys { // pass 1
		a, ok := adapters[k]
		if !ok || a.PCIID == "" {
			continue
		}
		for _, g := range hw {
			if !used[g.Index] && g.PCIID == a.PCIID {
				out[k], used[g.Index] = g.Index, true
				break
			}
		}
	}
	for _, k := range keys { // pass 2
		a, ok := adapters[k]
		if _, done := out[k]; done || !ok || a.MemBytes <= 0 {
			continue
		}
		for _, g := range hw {
			if used[g.Index] || g.VRAMGB <= 0 {
				continue
			}
			if want := g.VRAMGB * (1 << 30); math.Abs(a.MemBytes-want) <= 0.05*want {
				out[k], used[g.Index] = g.Index, true
				break
			}
		}
	}
	if len(adapters) == 0 { // pass 3
		var rest []HWGPU
		for _, g := range hw {
			if !used[g.Index] {
				rest = append(rest, g)
			}
		}
		if len(rest) > 0 && len(rest) == len(keys) {
			for i, k := range keys {
				out[k] = rest[i].Index
			}
		}
	}
	return out
}

func uniq(s []string) []string {
	out := s[:0]
	for i, v := range s {
		if i == 0 || v != s[i-1] {
			out = append(out, v)
		}
	}
	return out
}

// Busiest returns the highest utilization over all adapters in t.
func Busiest(t Tick) (float64, bool) {
	best, ok := 0.0, false
	for _, r := range t {
		if r.HasUtil {
			best, ok = math.Max(best, r.UtilPct), true
		}
	}
	return best, ok
}

// ComputeSnapshotScript takes one reading of the per-process GPU engine instances that are compute engines
// (engtype_Compute*, engtype_Cuda) and exits. Instance names look like
// pid_<pid>_luid_0x<high>_0x<low>_phys_<n>_eng_<n>_engtype_<type>; only the pid and LUID are used, and only
// to count distinct processes (BENCHMARK_SPEC §2.1). Values are not read.
const ComputeSnapshotScript = scriptHead + `Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine | Where-Object { $_.Name -match 'engtype_(Compute|Cuda)' } | ForEach-Object { O @('S',$_.Name,'0') }
`

var procEngRe = regexp.MustCompile(`(?i)^pid_(\d+)_(luid_0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+_eng_\d+_engtype_(compute|cuda)`)

// ComputeProcesses parses ComputeSnapshotScript output: the adapter table and, per LUID, the distinct process
// ids that have a compute engine instance. Process ids are returned only so the caller can exclude its own
// engine; they must not be stored or uploaded.
func ComputeProcesses(out string) (adapters map[string]Adapter, pidsByLUID map[string][]int) {
	p := NewParser()
	set := map[string]map[int]bool{}
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimRight(line, "\r")
		f := strings.Split(line, "\t")
		if len(f) >= 2 && f[0] == "S" {
			if m := procEngRe.FindStringSubmatch(f[1]); m != nil {
				pid, _ := strconv.Atoi(m[1])
				k := strings.ToLower(m[2])
				if set[k] == nil {
					set[k] = map[int]bool{}
				}
				set[k][pid] = true
			}
			continue
		}
		p.Feed(line)
	}
	pidsByLUID = map[string][]int{}
	for k, s := range set {
		for pid := range s {
			pidsByLUID[k] = append(pidsByLUID[k], pid)
		}
		sort.Ints(pidsByLUID[k])
	}
	return p.Adapters, pidsByLUID
}
