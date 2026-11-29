package telemetry

import (
	"bufio"
	"context"
	"strconv"
	"strings"
	"sync"
	"time"
)

// nvidiaArgs is the persistent query from BENCHMARK_SPEC §4 (-lms is the loop interval in ms).
func nvidiaArgs(ms int) []string {
	return []string{"--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu,clocks_throttle_reasons.active",
		"--format=csv,noheader,nounits", "-lms", strconv.Itoa(ms)}
}

type nvLatest struct {
	mu   sync.Mutex
	last map[int]GPUSample
	at   map[int]time.Time
}

func (l *nvLatest) set(g GPUSample, now time.Time) {
	l.mu.Lock()
	if l.last == nil {
		l.last, l.at = map[int]GPUSample{}, map[int]time.Time{}
	}
	l.last[g.Index], l.at[g.Index] = g, now
	l.mu.Unlock()
}

// snapshot returns readings no older than maxAge.
func (l *nvLatest) snapshot(now time.Time, maxAge time.Duration) []GPUSample {
	l.mu.Lock()
	defer l.mu.Unlock()
	var out []GPUSample
	for i, g := range l.last {
		if now.Sub(l.at[i]) <= maxAge {
			out = append(out, g)
		}
	}
	return out
}

// readNvidia parses the stream until EOF or ctx end.
func readNvidia(ctx context.Context, sc *bufio.Scanner, l *nvLatest) {
	for sc.Scan() {
		if ctx.Err() != nil {
			return
		}
		if g, ok := parseNvidiaLine(sc.Text()); ok {
			l.set(g, time.Now())
		}
	}
}

func fnum(s string) (float64, bool) {
	s = strings.TrimSpace(s)
	if s == "" || strings.HasPrefix(s, "[") || strings.EqualFold(s, "n/a") {
		return 0, false
	}
	f, err := strconv.ParseFloat(s, 64)
	return f, err == nil
}

// parseNvidiaLine parses one CSV row of the §4 query.
func parseNvidiaLine(line string) (GPUSample, bool) {
	f := strings.Split(line, ",")
	if len(f) < 10 {
		return GPUSample{}, false
	}
	idx, ok := fnum(f[1])
	if !ok {
		return GPUSample{}, false
	}
	g := GPUSample{Index: int(idx)}
	g.UtilPct, _ = fnum(f[2])
	g.MemUtilPct, _ = fnum(f[3])
	g.VRAMUsedMB, _ = fnum(f[4])
	if v, ok := fnum(f[5]); ok {
		g.PowerW, g.HasPower = v, true
	}
	g.SMClockMHz, _ = fnum(f[6])
	g.MemClockMHz, _ = fnum(f[7])
	g.TempC, _ = fnum(f[8])
	if r := strings.TrimSpace(f[9]); strings.HasPrefix(r, "0x") {
		if v, err := strconv.ParseUint(r[2:], 16, 64); err == nil {
			g.ThrottleMask = v
		}
	}
	return g, true
}
