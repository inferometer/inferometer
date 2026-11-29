package hwinfo

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"log/slog"
	"strconv"
	"strings"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/client/internal/wingpu"
	"github.com/inferometer/inferometer/schema"
)

// OwnPIDFunc reports whether a process id belongs to the engine under test (the engine process or one of its
// workers). nil means the engine process is unknown.
type OwnPIDFunc func(pid int) bool

// CheckOtherGPUWork counts the compute processes on each GPU other than the engine's own and records the
// highest count seen so far in hw.GPUs[i].OtherComputeProcesses (BENCHMARK_SPEC §2.1, suite 1.3). It records
// only counts, never names, ids or paths. Fail soft: when a vendor or OS cannot be inspected the field stays
// nil and a detection warning says so. With own == nil the engine's own process cannot be excluded (the client
// did not launch it, and process inspection was declined or found no local engine): nothing is read, the field
// stays nil and a warning says so, because a total would not be "other than the engine". A process list that is empty while the engine is known
// to be running is blind (WSL2, containers, restricted drivers): that GPU stays nil, never a measured 0.
// when names the checkpoint ("before P2") in warnings.
func CheckOtherGPUWork(ctx context.Context, r execx.Runner, goos string, hw *schema.Hardware, own OwnPIDFunc, when string) {
	if len(hw.GPUs) == 0 {
		return
	}
	counts := make([]*int, len(hw.GPUs))
	warn := func(f string, a ...any) {
		addWarning(hw, fmt.Sprintf("other GPU work %s: ", when)+fmt.Sprintf(f, a...))
	}
	if own == nil {
		warn("not checked (the engine's own process was not identified, so other GPU work cannot be told apart; enable process inspection to count it)")
		return
	}
	switch goos {
	case "windows":
		windowsCounts(ctx, r, hw, own, counts, warn)
	case "linux":
		nvidiaCounts(ctx, r, hw, own, counts, warn)
		amdCounts(ctx, r, hw, own, counts, warn)
		for i, g := range hw.GPUs {
			if g.Vendor != "nvidia" && g.Vendor != "amd" {
				warn("unavailable for %s GPUs (GPU %d)", orUnknown(g.Vendor), i)
			}
		}
	default:
		warn("unavailable on %s", goos)
		return
	}
	var others []int
	for i, c := range counts {
		if c == nil {
			continue
		}
		g := &hw.GPUs[i]
		if g.OtherComputeProcesses == nil || *g.OtherComputeProcesses < *c {
			v := *c
			g.OtherComputeProcesses = &v
		}
		if *c > 0 {
			others = append(others, i)
		}
	}
	if len(others) == 0 {
		return
	}
	var parts []string
	for _, i := range others {
		parts = append(parts, fmt.Sprintf("GPU %d: %d", i, *counts[i]))
	}
	warn("another application was using the GPU (%s other compute processes)", strings.Join(parts, ", "))
}

func orUnknown(s string) string {
	if s == "" {
		return "unknown-vendor"
	}
	return s
}

func addWarning(hw *schema.Hardware, w string) {
	for _, x := range hw.DetectionWarnings {
		if x == w {
			return
		}
	}
	hw.DetectionWarnings = append(hw.DetectionWarnings, w)
}

// vendorSlots returns the positions in hw.GPUs of the GPUs of one vendor, in detection order. Vendor tools number
// their devices in the same order the detector appended them.
func vendorSlots(hw *schema.Hardware, vendor string) []int {
	var s []int
	for i, g := range hw.GPUs {
		if g.Vendor == vendor {
			s = append(s, i)
		}
	}
	return s
}

// blindList reports whether a vendor tool's empty process list cannot be trusted. The engine is known to be
// running locally (own != nil) and holds at least itself, so a list with no process at all across the vendor's
// GPUs, or any empty list on WSL2 / in a container (where the tools see no host processes), is not a measured 0.
func blindList(hw *schema.Hardware, perGPU int, total int) bool {
	return perGPU == 0 && (total == 0 || hw.OS.WSL || hw.OS.Container)
}

func countOthers(pids []int, own OwnPIDFunc) int {
	n := 0
	for _, p := range pids {
		if own != nil && own(p) {
			continue
		}
		n++
	}
	return n
}

const (
	nvidiaAppsCmd = "--query-compute-apps=gpu_uuid,pid"
	nvidiaIdxCmd  = "--query-gpu=index,gpu_uuid"
)

func nvidiaCounts(ctx context.Context, r execx.Runner, hw *schema.Hardware, own OwnPIDFunc, counts []*int, warn func(string, ...any)) {
	slots := vendorSlots(hw, "nvidia")
	if len(slots) == 0 {
		return
	}
	if _, err := r.LookPath("nvidia-smi"); err != nil {
		warn("unavailable (nvidia-smi not found)")
		return
	}
	idx, err := r.Run(ctx, "nvidia-smi", nvidiaIdxCmd, "--format=csv,noheader")
	if err != nil {
		warn("unavailable (nvidia-smi gpu query failed: %v)", err)
		return
	}
	apps, err := r.Run(ctx, "nvidia-smi", nvidiaAppsCmd, "--format=csv,noheader")
	if err != nil {
		warn("unavailable (nvidia-smi compute-apps query failed: %v)", err)
		return
	}
	uuidIndex := map[string]int{} // uuid -> nvidia-smi index (never stored)
	for _, row := range csvRows(string(idx)) {
		if len(row) >= 2 {
			if n, err := strconv.Atoi(row[0]); err == nil {
				uuidIndex[row[1]] = n
			}
		}
	}
	per := map[int][]int{}
	for _, row := range csvRows(string(apps)) {
		if len(row) < 2 {
			continue
		}
		gi, ok := uuidIndex[row[0]]
		if !ok {
			continue
		}
		pid, err := strconv.Atoi(row[1])
		if err != nil {
			pid = -1 // "[N/A]": cannot be recognised as the engine's, so it counts
		}
		per[gi] = append(per[gi], pid)
	}
	known := map[int]bool{}
	for _, n := range uuidIndex {
		known[n] = true
	}
	total := 0
	for _, p := range per {
		total += len(p)
	}
	blind := false
	for k, pos := range slots {
		if !known[k] {
			continue
		}
		if blindList(hw, len(per[k]), total) {
			blind = true
			continue // stays nil
		}
		c := countOthers(per[k], own)
		counts[pos] = &c
	}
	if blind {
		warn("nvidia-smi listed no compute process on some GPUs although the engine is running (WSL2, a container or a restricted driver hides them); not counted")
	}
}

// csvRows parses nvidia-smi csv,noheader output.
func csvRows(s string) [][]string {
	cr := csv.NewReader(strings.NewReader(s))
	cr.TrimLeadingSpace = true
	cr.FieldsPerRecord = -1
	rows, _ := cr.ReadAll()
	return rows
}

func amdCounts(ctx context.Context, r execx.Runner, hw *schema.Hardware, own OwnPIDFunc, counts []*int, warn func(string, ...any)) {
	slots := vendorSlots(hw, "amd")
	if len(slots) == 0 {
		return
	}
	if _, err := r.LookPath("amd-smi"); err != nil {
		warn("unavailable (amd-smi not found)")
		return
	}
	out, err := r.Run(ctx, "amd-smi", "process", "--json")
	if err != nil {
		warn("unavailable (amd-smi process failed: %v)", err)
		return
	}
	per, err := parseAMDProcesses(out)
	if err != nil {
		warn("unavailable (amd-smi process output unparsable: %v)", err)
		return
	}
	total := 0
	for _, p := range per {
		total += len(p)
	}
	blind := false
	for k, pos := range slots {
		list, present := per[k]
		if !present {
			warn("amd-smi process output has no entry for GPU %d", pos)
			continue
		}
		if blindList(hw, len(list), total) {
			blind = true
			continue
		}
		c := countOthers(list, own)
		counts[pos] = &c
	}
	if blind {
		warn("amd-smi listed no compute process on some GPUs although the engine is running (a container or restricted driver hides them); not counted")
	}
}

// parseAMDProcesses reads `amd-smi process --json`: a list (or {"gpu_data": [...]}) of
// {"gpu": n, "process_list": [{"process_info": {"pid": n, ...}} | {"process_info": "No running processes detected"}]}.
// It returns the process ids per amd-smi gpu index.
func parseAMDProcesses(out []byte) (map[int][]int, error) {
	var root any
	if err := json.Unmarshal(out, &root); err != nil {
		return nil, err
	}
	var list []any
	switch v := root.(type) {
	case []any:
		list = v
	case map[string]any:
		if g, ok := v["gpu_data"].([]any); ok {
			list = g
		} else if _, ok := v["process_list"]; ok {
			list = []any{v}
		}
	}
	if list == nil {
		return nil, fmt.Errorf("unexpected top-level shape")
	}
	per := map[int][]int{}
	for i, it := range list {
		m, _ := it.(map[string]any)
		gi := i
		if g, ok := m["gpu"]; ok {
			gi = int(num(g))
		}
		if _, ok := per[gi]; !ok {
			per[gi] = nil
		}
		procs, _ := m["process_list"].([]any)
		for _, pr := range procs {
			pm, _ := pr.(map[string]any)
			info, ok := pm["process_info"].(map[string]any)
			if !ok {
				continue // "No running processes detected"
			}
			pid := -1
			switch p := info["pid"].(type) {
			case float64:
				pid = int(p)
			case string:
				if n, err := strconv.Atoi(strings.TrimSpace(p)); err == nil {
					pid = n
				}
			}
			per[gi] = append(per[gi], pid)
		}
	}
	return per, nil
}

func windowsCounts(ctx context.Context, r execx.Runner, hw *schema.Hardware, own OwnPIDFunc, counts []*int, warn func(string, ...any)) {
	out, err := r.Run(ctx, "powershell", wingpu.PowerShellArgs(wingpu.ComputeSnapshotScript)...)
	if err != nil {
		// The Windows GPU Engine counters do not expose engtype_Compute|Cuda on every driver
		// (notably Vulkan), so this is a routine "not measurable", not something the user can act on.
		// Keep it out of detection_warnings; the count stays nil and is never fabricated as 0.
		slog.Debug("other GPU work not counted: Windows GPU engine counters failed", "err", err)
		return
	}
	adapters, pids := wingpu.ComputeProcesses(string(out))
	if len(adapters) == 0 {
		slog.Debug("other GPU work not counted: Windows GPU engine counters listed no adapters")
		return
	}
	var hwg []wingpu.HWGPU
	for i, g := range hw.GPUs {
		hwg = append(hwg, wingpu.HWGPU{Index: i, PCIID: g.PCIID, VRAMGB: g.VRAMGB})
	}
	seen := make([]string, 0, len(adapters))
	for k := range adapters {
		seen = append(seen, k)
	}
	m := wingpu.Map(adapters, seen, hwg)
	mapped := map[int]bool{}
	for luid, gi := range m {
		if gi < 0 || gi >= len(counts) {
			continue
		}
		c := countOthers(pids[luid], own)
		if counts[gi] != nil {
			c += *counts[gi]
		}
		counts[gi] = &c
		mapped[gi] = true
	}
	for i := range hw.GPUs {
		if !mapped[i] {
			warn("unavailable for GPU %d (could not match it to a GPU engine adapter)", i)
		}
	}
}
