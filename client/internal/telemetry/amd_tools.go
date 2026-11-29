package telemetry

// AMD telemetry fallbacks for hosts where /sys/class/drm has no card, notably WSL2 containers
// exposed through /dev/dxg (SaladCloud's AMD nodes). sysfs stays preferred because it is cheap and
// always present on a native Linux install; when it has no usable card the sampler polls
// `amd-smi metric --json` first and `rocm-smi --json` second at 1 Hz.
//
// Both tools change their JSON between ROCm releases, so every field is optional: a missing
// field, a non-zero exit, a missing binary or unparsable JSON leaves that field unset (the same
// fail-soft contract as the sysfs reader). Nothing is inferred from a neighbouring value.

import (
	"context"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
)

// amdMetric is one GPU entry from an amd-smi/rocm-smi JSON document before it is mapped onto a
// Hardware.GPUs index. index is the tool-reported GPU ordinal (-1 when absent); bdf is the PCI
// bus address when the tool prints one.
type amdMetric struct {
	index  int
	bdf    string
	sample GPUSample
	fields uint8
}

const (
	amdFieldUtil uint8 = 1 << iota
	amdFieldVRAM
	amdFieldPower
	amdFieldTemp
	amdFieldSMClock
	amdFieldMemClock
)

func (m amdMetric) hasAny() bool { return m.fields != 0 }

// amdToolSource is the selected command-line metrics source.
type amdToolSource struct {
	name  string // "amd-smi" or "rocm-smi"
	args  []string
	parse func([]byte) ([]amdMetric, error)
}

func amdSMISource() amdToolSource {
	return amdToolSource{name: "amd-smi", args: []string{"metric", "--json"}, parse: parseAMDSMIMetric}
}

func rocmSMISource() amdToolSource {
	return amdToolSource{name: "rocm-smi", args: []string{"--json"}, parse: parseROCMSMIMetric}
}

var amdNumberRe = regexp.MustCompile(`[-+]?[0-9]*\.?[0-9]+`)

// amdNum accepts the shapes amd-smi and rocm-smi use for a value: a bare number, a string such
// as "45 %" / "(1800Mhz)", or {"value": .., "unit": ..}. N/A and empty strings are absent.
func amdNum(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	case string:
		s := strings.TrimSpace(x)
		if s == "" || strings.EqualFold(s, "n/a") || strings.EqualFold(s, "unknown") {
			return 0, false
		}
		m := amdNumberRe.FindString(s)
		if m == "" {
			return 0, false
		}
		f, err := strconv.ParseFloat(m, 64)
		return f, err == nil
	case map[string]any:
		if v, ok := x["value"]; ok {
			return amdNum(v)
		}
		if v, ok := x["clk"]; ok {
			return amdNum(v)
		}
	}
	return 0, false
}

// amdUnit returns the unit attached to a {"value":..,"unit":..} field.
func amdUnit(v any) string {
	m, _ := v.(map[string]any)
	u, _ := m["unit"].(string)
	return strings.ToUpper(strings.TrimSpace(u))
}

// amdMB converts a memory value to MB. amd-smi's metric JSON reports used_vram in MB (the CLI
// prints "MB" too), while rocm-smi's "VRAM Total Used Memory (B)" is bytes; an explicit unit wins.
func amdMB(v any, fallback string) (float64, bool) {
	f, ok := amdNum(v)
	if !ok {
		return 0, false
	}
	switch u := amdUnit(v); u {
	case "B", "BYTES":
		return f / (1 << 20), true
	case "KB", "KIB":
		return f / 1024, true
	case "GB", "GIB":
		return f * 1024, true
	case "MB", "MIB":
		return f, true
	case "":
		if strings.EqualFold(fallback, "B") {
			return f / (1 << 20), true
		}
		return f, true
	default:
		return f, true
	}
}

// amdClock reads a clock slot. amd-smi uses clock.gfx_0.clk / clock.mem_0.clk (newer releases
// wrap the number in {"value":..,"unit":"MHz"}); rocm-smi uses flat "sclk clock speed:" strings.
func amdClock(m map[string]any, base string) (float64, bool) {
	for _, k := range []string{base + "_0", base, "current_" + base + "clk", "average_" + base + "clk_frequency"} {
		v, ok := m[k]
		if !ok {
			continue
		}
		if f, ok := amdNum(v); ok {
			return f, true
		}
		if slot, ok := v.(map[string]any); ok {
			if f, ok := amdNum(slot["clk"]); ok {
				return f, true
			}
			if f, ok := amdNum(slot["current"]); ok {
				return f, true
			}
		}
	}
	return 0, false
}

// parseAMDSMIMetric reads `amd-smi metric --json`. Releases emit either a bare list or
// {"gpu_data": [...]}; fields are bare numbers or {"value":..,"unit":..}.
func parseAMDSMIMetric(b []byte) ([]amdMetric, error) {
	var root any
	if err := json.Unmarshal(b, &root); err != nil {
		return nil, err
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
	if list == nil {
		return nil, fmt.Errorf("amd-smi metric: no gpu_data list")
	}

	out := make([]amdMetric, 0, len(list))
	for _, it := range list {
		m, ok := it.(map[string]any)
		if !ok {
			continue
		}
		e := amdMetric{index: -1}
		if n, ok := amdNum(m["gpu"]); ok {
			e.index = int(n)
		} else if n, ok := amdNum(m["gpu_id"]); ok {
			e.index = int(n)
		}
		for _, k := range []string{"bdf", "pci_bus", "pci_bus_id"} {
			if s, ok := m[k].(string); ok && strings.TrimSpace(s) != "" {
				e.bdf = strings.TrimSpace(s)
				break
			}
		}

		usage, _ := m["usage"].(map[string]any)
		if v, ok := amdNum(usage["gfx_activity"]); ok {
			e.sample.UtilPct = v
			e.fields |= amdFieldUtil
		}

		mem, _ := m["mem_usage"].(map[string]any)
		if v, ok := amdMB(mem["used_vram"], "MB"); ok {
			e.sample.VRAMUsedMB = v
			e.fields |= amdFieldVRAM
		}

		power, _ := m["power"].(map[string]any)
		if v, ok := amdNum(power["socket_power"]); ok {
			e.sample.PowerW, e.sample.HasPower = v, true
			e.fields |= amdFieldPower
		}

		temp, _ := m["temperature"].(map[string]any)
		if v, ok := amdNum(temp["hotspot"]); ok && v > 0 {
			e.sample.TempC = v
			e.fields |= amdFieldTemp
		} else if v, ok := amdNum(temp["edge"]); ok && v > 0 {
			e.sample.TempC = v
			e.fields |= amdFieldTemp
		}

		clock, _ := m["clock"].(map[string]any)
		if v, ok := amdClock(clock, "gfx"); ok {
			e.sample.SMClockMHz = v
			e.fields |= amdFieldSMClock
		} else if v, ok := amdNum(m["gfx_clock"]); ok {
			e.sample.SMClockMHz = v
			e.fields |= amdFieldSMClock
		}
		if v, ok := amdClock(clock, "mem"); ok {
			e.sample.MemClockMHz = v
			e.fields |= amdFieldMemClock
		} else if v, ok := amdNum(m["mem_clock"]); ok {
			e.sample.MemClockMHz = v
			e.fields |= amdFieldMemClock
		}

		if e.hasAny() {
			out = append(out, e)
		}
	}
	return out, nil
}

var rocmCardRe = regexp.MustCompile(`^card([0-9]+)$`)

// parseROCMSMIMetric reads `rocm-smi --json`: a map of "cardN" to that card's flat key/value
// strings. The "system" key and any other non-card entry are ignored.
func parseROCMSMIMetric(b []byte) ([]amdMetric, error) {
	var root map[string]any
	if err := json.Unmarshal(b, &root); err != nil {
		return nil, err
	}
	out := make([]amdMetric, 0, len(root))
	for key, it := range root {
		m, ok := it.(map[string]any)
		if !ok {
			continue
		}
		match := rocmCardRe.FindStringSubmatch(key)
		if match == nil {
			continue
		}
		idx, err := strconv.Atoi(match[1])
		if err != nil {
			continue
		}
		e := amdMetric{index: idx}
		if s, ok := m["PCI Bus"].(string); ok {
			e.bdf = strings.TrimSpace(s)
		}

		if v, ok := amdNum(m["GPU use (%)"]); ok {
			e.sample.UtilPct = v
			e.fields |= amdFieldUtil
		}
		if v, ok := amdMB(m["VRAM Total Used Memory (B)"], "B"); ok {
			e.sample.VRAMUsedMB = v
			e.fields |= amdFieldVRAM
		}
		if v, ok := amdNum(m["Average Graphics Package Power (W)"]); ok {
			e.sample.PowerW, e.sample.HasPower = v, true
			e.fields |= amdFieldPower
		}
		// Junction is the hotspot sensor; edge is the fallback and matches sysfs temp1_input.
		if v, ok := amdNum(m["Temperature (Sensor junction) (C)"]); ok && v > 0 {
			e.sample.TempC = v
			e.fields |= amdFieldTemp
		} else if v, ok := amdNum(m["Temperature (Sensor edge) (C)"]); ok && v > 0 {
			e.sample.TempC = v
			e.fields |= amdFieldTemp
		}
		for _, k := range []string{"sclk clock speed:", "current_gfxclk (MHz)", "average_gfxclk_frequency (MHz)"} {
			if v, ok := amdNum(m[k]); ok {
				e.sample.SMClockMHz = v
				e.fields |= amdFieldSMClock
				break
			}
		}
		for _, k := range []string{"mclk clock speed:", "current_uclk (MHz)"} {
			if v, ok := amdNum(m[k]); ok {
				e.sample.MemClockMHz = v
				e.fields |= amdFieldMemClock
				break
			}
		}

		if e.hasAny() {
			out = append(out, e)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].index < out[j].index })
	return out, nil
}

// amdCardUsable reports whether sysfs can actually produce a reading for this card. A card node
// can exist with no metric files (containers, restricted drivers); that is not a usable source.
func amdCardUsable(fsys fs.FS, dev string) bool {
	if _, ok := readNum(fsys, path.Join(dev, "gpu_busy_percent")); ok {
		return true
	}
	_, ok := readNum(fsys, path.Join(dev, "mem_info_vram_used"))
	return ok
}

// startAMDTools keeps the usable sysfs cards and, for AMD GPUs that sysfs cannot cover, selects
// amd-smi first and rocm-smi second. It runs one probe synchronously so the first sample has data
// and the reason a source was rejected is known before the 1 Hz poller starts.
func (s *Sampler) startAMDTools(ctx context.Context) {
	goos := s.cfg.GOOS
	if goos == "" {
		goos = runtime.GOOS
	}
	if goos != "linux" {
		return // Windows uses the GPU performance counters (windows.go)
	}
	s.amdChecked = true

	need := map[int]bool{}
	for i, v := range s.cfg.GPUVendors {
		if v == "amd" {
			s.amdGPUs++
			need[i] = true
		}
	}
	if len(need) == 0 {
		return
	}

	usable := make([]amdCard, 0, len(s.amd))
	for _, c := range s.amd {
		if !need[c.index] {
			continue
		}
		if amdCardUsable(s.cfg.FS, c.dev) {
			usable = append(usable, c)
			delete(need, c.index)
			s.amdSignal = true
		}
	}
	s.amd = usable
	if len(need) == 0 {
		return
	}
	if len(usable) == 0 {
		s.amdSysfs = "none"
	} else {
		s.amdSysfs = "unreadable"
	}

	for _, src := range []amdToolSource{amdSMISource(), rocmSMISource()} {
		metrics, note := s.probeAMDTool(ctx, src, need)
		if note != "" {
			s.amdToolNotes = append(s.amdToolNotes, note)
			continue
		}
		s.storeAMDMetrics(metrics, need)
		s.amdSignal = true
		s.wg.Add(1)
		go s.pollAMDTools(ctx, src, need)
		return
	}
}

// probeAMDTool runs one source and maps its output. A note describes why it was rejected; the
// caller tries the next source. A missing binary, a failed command, unparsable JSON and a
// document with no recognised field are all non-fatal.
func (s *Sampler) probeAMDTool(ctx context.Context, src amdToolSource, need map[int]bool) ([]amdMetric, string) {
	if _, err := s.cfg.Runner.LookPath(src.name); err != nil {
		return nil, src.name + " unavailable"
	}
	out, err := s.cfg.Runner.Run(ctx, src.name, src.args...)
	if err != nil {
		return nil, src.name + " unavailable"
	}
	metrics, err := src.parse(out)
	if err != nil {
		return nil, src.name + " unusable"
	}
	if len(s.mapAMDMetrics(metrics, need)) == 0 {
		return nil, src.name + " unusable"
	}
	return metrics, ""
}

// pollAMDTools refreshes the selected source once a second. A failed poll keeps the previous
// reading until it goes stale (5 s), exactly like a dropped nvidia-smi stream.
func (s *Sampler) pollAMDTools(ctx context.Context, src amdToolSource, need map[int]bool) {
	defer s.wg.Done()
	t := time.NewTicker(time.Second)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		out, err := s.cfg.Runner.Run(ctx, src.name, src.args...)
		if err != nil {
			continue
		}
		metrics, err := src.parse(out)
		if err != nil {
			continue
		}
		s.storeAMDMetrics(metrics, need)
	}
}

func (s *Sampler) storeAMDMetrics(metrics []amdMetric, need map[int]bool) {
	now := time.Now()
	for _, g := range s.mapAMDMetrics(metrics, need) {
		s.amdLatest.set(g, now)
	}
}

// mapAMDMetrics maps a tool's GPU ordinal onto the Hardware.GPUs index. amd-smi and rocm-smi
// only enumerate AMD GPUs, so their index is the ordinal among AMD entries in GPUVendors. When a
// tool reports a full BDF and the caller supplied one, that match wins. An entry with no index or
// an out-of-range index is skipped: the sampler never guesses which GPU a reading belongs to.
func (s *Sampler) mapAMDMetrics(metrics []amdMetric, need map[int]bool) []GPUSample {
	ordinal := make(map[int]int, len(s.cfg.GPUVendors))
	k := 0
	for i, v := range s.cfg.GPUVendors {
		if v == "amd" {
			ordinal[k] = i
			k++
		}
	}
	out := make([]GPUSample, 0, len(metrics))
	for _, m := range metrics {
		hi, ok := ordinal[m.index]
		if m.index < 0 || !ok {
			hi, ok = amdMatchBDF(s.cfg.GPUPCIIDs, m.bdf)
		}
		if !ok || !need[hi] {
			continue
		}
		g := m.sample
		g.Index = hi
		out = append(out, g)
	}
	return out
}

// amdMatchBDF matches a tool-reported PCI bus address against a full "dddd:bb:dd.f" entry in
// GPUPCIIDs. Hardware.PCIID is normally "vendor:device", which is not a bus address, so this
// only succeeds when the caller passed a BDF; otherwise the ordinal mapping is used.
func amdMatchBDF(ids []string, bdf string) (int, bool) {
	b := strings.ToLower(strings.TrimSpace(bdf))
	if b == "" {
		return 0, false
	}
	for i, id := range ids {
		id = strings.ToLower(strings.TrimSpace(id))
		if strings.Count(id, ":") == 2 && id == b {
			return i, true
		}
	}
	return 0, false
}

// finalizeAMD records one warning when there are AMD GPUs but no source ever produced a reading.
// It runs after the poller has stopped, so the signal flag is stable. On WSL2 the host fallback
// owns the message (finalizeWSL), so this does not duplicate it.
func (s *Sampler) finalizeAMD() {
	if !s.amdChecked || s.amdGPUs == 0 || s.amdSignal || s.wsl {
		return
	}
	var parts []string
	switch s.amdSysfs {
	case "none":
		parts = append(parts, "no sysfs card")
	case "unreadable":
		parts = append(parts, "sysfs card unreadable")
	}
	switch {
	case len(s.amdToolNotes) >= 2:
		parts = append(parts, "amd-smi and rocm-smi unavailable/unusable")
	case len(s.amdToolNotes) == 1:
		parts = append(parts, s.amdToolNotes[0])
	}
	if len(parts) == 0 {
		parts = append(parts, "no usable source")
	}
	msg := "AMD telemetry: " + strings.Join(parts, ", ")
	if s.amdSysfs == "none" || isWSL(s.cfg.FS) {
		msg += " (WSL?)"
	}
	s.mu.Lock()
	s.amdWarn = append(s.amdWarn, msg)
	s.mu.Unlock()
}

// Warnings returns detection notes produced while sampling (currently the AMD no-signal reason).
// Call it after Stop so the signal flag has been finalized.
func (s *Sampler) Warnings() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.amdWarn...)
}

func isWSL(fsys fs.FS) bool {
	if strings.TrimSpace(os.Getenv("WSL_DISTRO_NAME")) != "" {
		return true
	}
	for _, p := range []string{"proc/sys/kernel/osrelease", "proc/version"} {
		b, err := fs.ReadFile(fsys, p)
		if err == nil && strings.Contains(strings.ToLower(string(b)), "microsoft") {
			return true
		}
	}
	return false
}
