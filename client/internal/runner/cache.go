package runner

import (
	"fmt"
	"strings"
)

// checkCachePolicy warns when an engine needs a launch-time cache disable flag that the recorded launch
// command does not contain. Resident-conversation engines (Strata/PolyStrata/RustingStrata) have no
// per-request switch, so a missing flag means the perf sweep will measure cached prompts; benchinfo carries
// the same disable_flags for engines that describe themselves. Detection still marks those tests cache_hit
// and excludes them, but the run is wasted (BENCHMARK_SPEC §5).
func (e *Env) checkCachePolicy() {
	caps := e.Adapter.Capabilities()
	if len(caps.CacheDisableArgs) == 0 {
		return
	}
	missing := MissingLaunchArgs(e.Run.Engine.LaunchCmdRaw, caps.CacheDisableArgs)
	if len(missing) == 0 {
		return
	}
	flag := strings.Join(caps.CacheDisableArgs, " ")
	msg := fmt.Sprintf("engine reuses conversation prefixes but its launch command lacks %q; "+
		"restart it with that flag or every perf test that reuses the template prefix will be marked cache_hit "+
		"and excluded (BENCHMARK_SPEC §5)", flag)
	e.Run.Hardware.DetectionWarnings = append(e.Run.Hardware.DetectionWarnings, msg)
	e.Emit("item", "cache-policy", msg, 0, 0)
}

// MissingLaunchArgs returns the flag/value groups of want that are not present in cmdline. Groups are
// checked independently so a launch command may list the flags in any order. A missing or unparseable launch
// command counts as missing everything (the client cannot prove the engine was launched safely).
func MissingLaunchArgs(cmdline string, want []string) []string {
	have := strings.Fields(cmdline)
	if len(have) == 0 {
		return append([]string(nil), want...)
	}
	var missing []string
	for i := 0; i < len(want); i++ {
		if !strings.HasPrefix(want[i], "-") {
			continue
		}
		flag := want[i]
		val, hasVal := "", false
		if i+1 < len(want) && !strings.HasPrefix(want[i+1], "-") {
			val, hasVal = want[i+1], true
			i++
		}
		found := false
		for j := range have {
			if have[j] == flag && (!hasVal || j+1 < len(have) && have[j+1] == val) ||
				hasVal && have[j] == flag+"="+val {
				found = true
				break
			}
		}
		if !found {
			missing = append(missing, flag)
			if hasVal {
				missing = append(missing, val)
			}
		}
	}
	return missing
}
