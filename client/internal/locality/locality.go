// Package locality decides whether the engine behind an endpoint runs on this machine, without
// scanning processes or files: it generates a few tokens and checks whether local GPU/CPU load
// rises while the engine is working. Loopback is not proof (SSH tunnels, forwarded ports).
package locality

import (
	"context"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/shirou/gopsutil/v4/cpu"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/client/internal/wingpu"
)

// Verdict of the probe.
type Verdict int

const (
	Unknown Verdict = iota
	Local
	Remote
)

func (v Verdict) String() string {
	switch v {
	case Local:
		return "local"
	case Remote:
		return "remote"
	}
	return "unknown"
}

// Result explains the verdict (printed to the user; never uploaded).
type Result struct {
	Verdict Verdict
	Detail  string
}

// HostIsThisMachine reports whether the endpoint host is loopback or one of this machine's own
// interface addresses. The unspecified address (0.0.0.0, ::), which engines print when they listen on every interface,
// also connects to this machine. Hostnames other than localhost are resolved.
func HostIsThisMachine(endpoint string) bool {
	u, err := url.Parse(endpoint)
	if err != nil {
		return false
	}
	h := u.Hostname()
	if h == "localhost" {
		return true
	}
	ips := []net.IP{net.ParseIP(h)}
	if ips[0] == nil {
		addrs, err := net.LookupIP(h)
		if err != nil {
			return false
		}
		ips = addrs
	}
	own := map[string]bool{}
	if ifs, err := net.InterfaceAddrs(); err == nil {
		for _, a := range ifs {
			if ipn, ok := a.(*net.IPNet); ok {
				own[ipn.IP.String()] = true
			}
		}
	}
	for _, ip := range ips {
		if ip.IsLoopback() || ip.IsUnspecified() || own[ip.String()] {
			return true
		}
	}
	return false
}

// Sampler reads instantaneous local load. Exposed for tests.
type Sampler interface {
	GPUBusy(ctx context.Context) (pct float64, ok bool)    // max over GPUs
	GPUPower(ctx context.Context) (watts float64, ok bool) // sum over GPUs
	CPUBusy(ctx context.Context) (pct float64, ok bool)    // whole machine
}

// SystemSampler uses nvidia-smi / AMD sysfs for GPUs and gopsutil for CPU.
type SystemSampler struct {
	R    execx.Runner
	GOOS string // "" means runtime.GOOS (tests set "windows")
}

// MinActive is how long the probe keeps the engine generating. Each Windows GPU reading costs
// about 0.6 s (PowerShell start plus a CIM query), longer than one short generation, so the probe
// repeats the request until several readings fall inside the busy window.
func (s SystemSampler) MinActive() time.Duration {
	if s.goos() == "windows" {
		return 4 * time.Second
	}
	return 0
}

func (s SystemSampler) goos() string {
	if s.GOOS != "" {
		return s.GOOS
	}
	return runtime.GOOS
}

// windowsGPUBusy takes one reading of the Windows GPU performance counters through CIM
// (Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine: 3D and Compute engines, busiest
// engine per adapter, max over adapters). Works for AMD/Intel/NVIDIA; invariant class names make
// it locale independent. No power counter exists, so GPUPower stays unavailable there.
func (s SystemSampler) windowsGPUBusy(ctx context.Context) (float64, bool) {
	if s.R == nil {
		return 0, false
	}
	if _, err := s.R.LookPath("powershell"); err != nil {
		return 0, false
	}
	out, err := s.R.Run(ctx, "powershell", wingpu.PowerShellArgs(wingpu.SnapshotScript)...)
	if err != nil && len(out) == 0 {
		return 0, false
	}
	p := wingpu.NewParser()
	best, found := 0.0, false
	for _, ln := range strings.Split(string(out), "\n") {
		if tk, ok := p.Feed(ln); ok {
			if v, ok := wingpu.Busiest(tk); ok {
				best, found = max(best, v), true
			}
		}
	}
	return best, found
}

func (s SystemSampler) GPUBusy(ctx context.Context) (float64, bool) {
	best, ok := 0.0, false
	if s.R != nil {
		if _, err := s.R.LookPath("nvidia-smi"); err == nil {
			if out, err := s.R.Run(ctx, "nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"); err == nil {
				for _, ln := range strings.Split(string(out), "\n") {
					if v, err := strconv.ParseFloat(strings.TrimSpace(ln), 64); err == nil {
						best, ok = max(best, v), true
					}
				}
			}
		}
	}
	if s.goos() == "windows" {
		if v, wok := s.windowsGPUBusy(ctx); wok {
			best, ok = max(best, v), true
		}
	}
	matches, _ := filepath.Glob("/sys/class/drm/card*/device/gpu_busy_percent")
	for _, m := range matches {
		if b, err := os.ReadFile(m); err == nil {
			if v, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64); err == nil {
				best, ok = max(best, v), true
			}
		}
	}
	return best, ok
}

func (s SystemSampler) GPUPower(ctx context.Context) (float64, bool) {
	total, ok := 0.0, false
	if s.R != nil {
		if _, err := s.R.LookPath("nvidia-smi"); err == nil {
			if out, err := s.R.Run(ctx, "nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"); err == nil {
				for _, ln := range strings.Split(string(out), "\n") {
					if v, err := strconv.ParseFloat(strings.TrimSpace(ln), 64); err == nil {
						total, ok = total+v, true
					}
				}
			}
		}
	}
	matches, _ := filepath.Glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_average")
	for _, m := range matches {
		if b, err := os.ReadFile(m); err == nil {
			if v, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64); err == nil {
				total, ok = total+v/1e6, true // microwatts
			}
		}
	}
	return total, ok
}

func (SystemSampler) CPUBusy(ctx context.Context) (float64, bool) {
	p, err := cpu.PercentWithContext(ctx, 150*time.Millisecond, false)
	if err != nil || len(p) == 0 {
		return 0, false
	}
	return p[0], true
}

// Thresholds: a local engine generating tokens raises GPU busy (or, CPU-only, whole-machine CPU)
// well above idle. Tuned conservatively; inconclusive results return Unknown.
const (
	gpuRise      = 15.0 // percentage points of GPU busy
	cpuRise      = 12.0 // percentage points of whole-machine CPU
	powerRiseAbs = 20.0 // watts
	powerRiseRel = 0.25 // or +25% over idle draw
	// A GPU already this busy while idle (engines that spin between requests, other workloads)
	// leaves no headroom to observe a rise, so "no rise" proves nothing.
	busyCeiling = 60.0
)

// Probe measures idle load, then load while the engine generates tokens. It only concludes
// Remote when there was headroom to see a rise (idle GPU not already busy) and neither GPU busy,
// GPU power nor CPU rose; otherwise it returns Unknown rather than guess.
func Probe(ctx context.Context, a adapters.Adapter, s Sampler) Result {
	idle := sample(ctx, s, 4)
	var mu sync.Mutex
	var busyG, busyP, busyC []float64
	done := make(chan struct{})
	var minActive time.Duration
	if w, ok := s.(interface{ MinActive() time.Duration }); ok {
		minActive = w.MinActive()
	}
	go func() {
		defer close(done)
		seed := 7
		start := time.Now()
		for {
			_, _ = a.Complete(ctx, adapters.GenRequest{
				Messages:  []adapters.Message{{Role: "user", Content: "Write a long, detailed story about a lighthouse keeper."}},
				MaxTokens: 192, Temperature: 0, TopK: 1, Seed: &seed,
			})
			if ctx.Err() != nil || time.Since(start) >= minActive {
				return
			}
		}
	}()
	deadline := time.After(60 * time.Second)
loop:
	for {
		select {
		case <-done:
			break loop
		case <-deadline:
			break loop
		case <-ctx.Done():
			return Result{Unknown, "cancelled"}
		default:
		}
		g, gok := s.GPUBusy(ctx)
		p, pok := s.GPUPower(ctx)
		c, cok := s.CPUBusy(ctx)
		mu.Lock()
		if gok {
			busyG = append(busyG, g)
		}
		if pok {
			busyP = append(busyP, p)
		}
		if cok {
			busyC = append(busyC, c)
		}
		mu.Unlock()
	}
	peakG, peakP, peakC := maxOf(busyG), maxOf(busyP), maxOf(busyC)
	gRose := idle.gOK && len(busyG) > 0 && peakG-idle.g >= gpuRise
	pRose := idle.pOK && len(busyP) > 0 && peakP-idle.p >= max(powerRiseAbs, powerRiseRel*idle.p)
	cRose := idle.cOK && len(busyC) > 0 && peakC-idle.c >= cpuRise
	switch {
	case pRose:
		return Result{Local, fmt.Sprintf("local GPU power rose from %.0f W to %.0f W during generation", idle.p, peakP)}
	case gRose:
		return Result{Local, detail("local GPU busy rose", idle.g, peakG)}
	case cRose && !(idle.gOK || idle.pOK):
		return Result{Local, detail("local CPU load rose", idle.c, peakC)}
	}
	headroom := !idle.gOK || idle.g < busyCeiling
	enough := len(busyG)+len(busyP)+len(busyC) >= 3 && (idle.gOK || idle.pOK || idle.cOK)
	if enough && headroom && !cRose {
		return Result{Remote, "no local GPU busy/power or CPU rise while the engine generated tokens"}
	}
	if !headroom {
		return Result{Unknown, fmt.Sprintf("local GPU was already %.0f%% busy while idle, so a rise could not be observed", idle.g)}
	}
	return Result{Unknown, "not enough local load samples to decide"}
}

type idleLoad struct {
	g, p, c       float64
	gOK, pOK, cOK bool
}

func sample(ctx context.Context, s Sampler, n int) idleLoad {
	var gs, ps, cs []float64
	var l idleLoad
	for i := 0; i < n; i++ {
		if v, ok := s.GPUBusy(ctx); ok {
			gs, l.gOK = append(gs, v), true
		}
		if v, ok := s.GPUPower(ctx); ok {
			ps, l.pOK = append(ps, v), true
		}
		if v, ok := s.CPUBusy(ctx); ok {
			cs, l.cOK = append(cs, v), true
		}
	}
	l.g, l.p, l.c = mean(gs), mean(ps), mean(cs)
	return l
}

func mean(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	t := 0.0
	for _, x := range xs {
		t += x
	}
	return t / float64(len(xs))
}

func maxOf(xs []float64) float64 {
	m := 0.0
	for _, x := range xs {
		m = max(m, x)
	}
	return m
}

func detail(what string, idle, peak float64) string {
	return what + " from " + strconv.Itoa(int(idle)) + "% to " + strconv.Itoa(int(peak)) + "% during generation"
}
