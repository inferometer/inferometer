// Package telemetry samples GPU, CPU and memory metrics during a run (BENCHMARK_SPEC §4) and
// summarizes them per phase. NVIDIA uses a persistent nvidia-smi stream; AMD prefers sysfs and falls
// back to amd-smi/rocm-smi when there is no usable drm card (WSL2). Under WSL2, if the Linux AMD
// path yields nothing, the Windows host counters are read through powershell.exe interop; on native
// Windows other vendors come from the same counters via one persistent PowerShell process
// (windows.go). On native Windows AMD, the optional adlx-telemetry helper adds temperature, power
// and clocks (adlx.go); without it those fields stay unset.
package telemetry

import (
	"bufio"
	"context"
	"errors"
	"io"
	"io/fs"
	"os"
	"runtime"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/schema"
	"github.com/shirou/gopsutil/v4/cpu"
	"github.com/shirou/gopsutil/v4/mem"
	"github.com/shirou/gopsutil/v4/process"
)

// GPUSample is one GPU's reading. Index is the position in Hardware.GPUs.
type GPUSample struct {
	Index        int     `json:"i"`
	UtilPct      float64 `json:"util"`
	MemUtilPct   float64 `json:"mem_util,omitempty"`
	VRAMUsedMB   float64 `json:"vram_mb"`
	PowerW       float64 `json:"power_w,omitempty"`
	HasPower     bool    `json:"has_power,omitempty"`
	SMClockMHz   float64 `json:"sm_mhz,omitempty"`
	MemClockMHz  float64 `json:"mem_mhz,omitempty"`
	TempC        float64 `json:"temp_c,omitempty"`
	ThrottleMask uint64  `json:"throttle,omitempty"` // nvidia clocks_throttle_reasons bitmask
}

// Sample is one time slice of the whole system.
type Sample struct {
	T          time.Time   `json:"t"`
	Phase      string      `json:"phase,omitempty"`
	GPUs       []GPUSample `json:"gpus,omitempty"`
	CPUPct     float64     `json:"cpu_pct"`
	RAMUsedGB  float64     `json:"ram_gb"`
	ProcRSSGB  float64     `json:"proc_rss_gb,omitempty"`
	ProcCPUPct float64     `json:"proc_cpu_pct,omitempty"`
}

// Config configures a Sampler. All fields are optional.
type Config struct {
	Runner     execx.Runner  // used to check for nvidia-smi (LookPath); nil means execx.Real
	Stream     StreamCmd     // nil means ExecStream
	FS         fs.FS         // sysfs root for AMD polling; nil means os.DirFS("/")
	GPUVendors []string      // vendor per Hardware.GPUs index ("nvidia","amd",...); enables AMD sysfs mapping
	GPUPCIIDs  []string      // optional "vvvv:dddd" per index; maps Windows counter LUIDs to GPUs
	GPUVRAMGB  []float64     // optional VRAM per index; fallback for the LUID mapping
	GPUNames   []string      // optional name per index; maps the Windows ADLX helper's GPUs by name
	GOOS       string        // "" means runtime.GOOS (tests set "windows")
	Interval   time.Duration // sampling period; 0 means 250 ms (4 Hz)
	PID        int           // engine process to track RSS/CPU; 0 disables
	NoSystem   bool          // skip gopsutil CPU/RAM (tests)
}

type seg struct {
	id         string
	start, end time.Time
}

// Sampler collects samples between Start and Stop.
type Sampler struct {
	cfg Config

	mu      sync.Mutex
	samples []Sample
	phase   string
	segs    []seg
	tokens  map[string]int
	hz      float64

	cancel     context.CancelFunc
	wg         sync.WaitGroup
	nv         nvLatest
	win        nvLatest // Windows performance-counter GPUs (non-NVIDIA)
	adlxLatest nvLatest // Windows ADLX helper GPUs (temperature/power/clocks on AMD)
	amdLatest  nvLatest // amd-smi/rocm-smi GPUs when sysfs has no usable card
	stream     io.Closer
	winStream  io.Closer
	adlxStream io.Closer
	amd        []amdCard
	proc       *process.Process
	done       bool

	// AMD source bookkeeping, read by Warnings after Stop.
	amdChecked   bool
	amdGPUs      int
	amdSignal    bool
	amdSysfs     string // "none", "unreadable" or "" (not needed)
	amdToolNotes []string
	amdWarn      []string

	// WSL2 host-GPU fallback bookkeeping, read by Warnings after Stop.
	wsl          bool // runtime is Linux under WSL
	winHostTried bool // powershell.exe fallback was attempted
	winSignal    bool // a Windows counter stream produced at least one mapped sample

	// Windows ADLX helper bookkeeping, read by Warnings after Stop.
	adlxChecked bool
	adlxFound   bool
	adlxSignal  bool
	adlxNote    string
}

func New(cfg Config) *Sampler {
	if cfg.Runner == nil {
		cfg.Runner = execx.Real{}
	}
	if cfg.Stream == nil {
		cfg.Stream = ExecStream{}
	}
	if cfg.FS == nil {
		cfg.FS = os.DirFS("/")
	}
	if cfg.Interval <= 0 {
		cfg.Interval = 250 * time.Millisecond
	}
	return &Sampler{cfg: cfg, tokens: map[string]int{}}
}

// Start begins sampling in the background. Missing sources are skipped silently (fail soft).
func (s *Sampler) Start(ctx context.Context) error {
	s.mu.Lock()
	if s.cancel != nil {
		s.mu.Unlock()
		return errors.New("telemetry: already started")
	}
	ctx, s.cancel = context.WithCancel(ctx)
	s.hz = float64(time.Second) / float64(s.cfg.Interval)
	s.mu.Unlock()

	nvStarted := false
	if _, err := s.cfg.Runner.LookPath("nvidia-smi"); err == nil {
		ms := int(s.cfg.Interval / time.Millisecond)
		if rc, err := s.cfg.Stream.Stream(ctx, "nvidia-smi", nvidiaArgs(ms)...); err == nil {
			s.stream = rc
			nvStarted = true
			s.wg.Add(1)
			go func() {
				defer s.wg.Done()
				readNvidia(ctx, bufio.NewScanner(rc), &s.nv)
			}()
		}
	}
	goos := s.cfg.GOOS
	if goos == "" {
		goos = runtime.GOOS
	}
	s.wsl = goos == "linux" && isWSL(s.cfg.FS)
	if goos == "windows" {
		s.startWindowsGPU(ctx, "powershell", s.windowsHWGPUs(nvStarted))
		s.startADLX(ctx)
	}
	s.amd = findAMDCards(s.cfg.FS, s.cfg.GPUVendors)
	s.startAMDTools(ctx)
	// WSL2 has no /sys/class/drm for the passthrough GPU and the Windows counters live on the host,
	// so when the Linux AMD path produced nothing, read the host through powershell.exe interop.
	// Only start it when there is an AMD GPU to cover and at least one adapter wingpu can map.
	if s.wsl && !s.amdSignal && s.amdGPUs > 0 {
		if hw := s.windowsHWGPUs(nvStarted); len(hw) > 0 {
			s.winHostTried = true
			s.startWindowsGPU(ctx, "powershell.exe", hw)
		}
	}
	if s.cfg.PID > 0 {
		if p, err := process.NewProcess(int32(s.cfg.PID)); err == nil {
			s.proc = p
		}
	}
	if !s.cfg.NoSystem {
		_, _ = cpu.PercentWithContext(ctx, 0, false) // prime
	}
	s.wg.Add(1)
	go s.loop(ctx)
	return nil
}

// SetPhase marks the start of phase id (e.g. "P3"); the previous phase ends now. "" ends the current phase.
func (s *Sampler) SetPhase(id string) {
	now := time.Now()
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closeSeg(now)
	s.phase = id
	if id != "" {
		s.segs = append(s.segs, seg{id: id, start: now})
	}
}

func (s *Sampler) closeSeg(now time.Time) {
	if n := len(s.segs); n > 0 && s.segs[n-1].end.IsZero() {
		s.segs[n-1].end = now
	}
}

// SetTokens records the generated token count for a phase, enabling J/token.
func (s *Sampler) SetTokens(phase string, n int) {
	s.mu.Lock()
	s.tokens[phase] += n // accumulate: called once per request
	s.mu.Unlock()
}

func (s *Sampler) loop(ctx context.Context) {
	defer s.wg.Done()
	interval := s.cfg.Interval
	t := time.NewTicker(interval)
	defer t.Stop()
	var work time.Duration
	ticks := 0
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		t0 := time.Now()
		smp := s.collect(ctx, t0)
		work += time.Since(t0)
		s.mu.Lock()
		smp.Phase = s.phase
		s.samples = append(s.samples, smp)
		s.mu.Unlock()
		ticks++
		// SPEC §4: fall back from 4 Hz to 2 Hz if sampling costs more than 1% of a CPU.
		if ticks == 20 && interval == 250*time.Millisecond && work/time.Duration(ticks) > interval/100 {
			interval = 500 * time.Millisecond
			t.Reset(interval)
			s.mu.Lock()
			s.hz = 2
			s.mu.Unlock()
		}
	}
}

func (s *Sampler) collect(ctx context.Context, now time.Time) Sample {
	smp := Sample{T: now}
	smp.GPUs = s.nv.snapshot(now, 4*s.cfg.Interval+time.Second)
	// The Windows counters provide utilization and VRAM; the ADLX helper fills the fields they
	// cannot read (temperature, power, clocks) for the same GPU index.
	smp.GPUs = mergeGPUs(append(smp.GPUs, s.win.snapshot(now, 5*time.Second)...), s.adlxLatest.snapshot(now, 5*time.Second))
	for _, c := range s.amd {
		smp.GPUs = append(smp.GPUs, readAMD(s.cfg.FS, c))
	}
	smp.GPUs = append(smp.GPUs, s.amdLatest.snapshot(now, 5*time.Second)...)
	sortGPUs(smp.GPUs)
	if !s.cfg.NoSystem {
		if p, err := cpu.PercentWithContext(ctx, 0, false); err == nil && len(p) > 0 {
			smp.CPUPct = p[0]
		}
		if v, err := mem.VirtualMemoryWithContext(ctx); err == nil {
			smp.RAMUsedGB = float64(v.Used) / (1 << 30)
		}
	}
	if s.proc != nil {
		if mi, err := s.proc.MemoryInfoWithContext(ctx); err == nil {
			smp.ProcRSSGB = float64(mi.RSS) / (1 << 30)
		} else {
			s.proc = nil // process gone
		}
		if s.proc != nil {
			if c, err := s.proc.CPUPercentWithContext(ctx); err == nil {
				smp.ProcCPUPct = c
			}
		}
	}
	return smp
}

// Stop ends sampling and returns all samples and the per-phase summary.
func (s *Sampler) Stop() ([]Sample, schema.TelemetrySummary) {
	s.mu.Lock()
	cancel := s.cancel
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	if s.stream != nil {
		_ = s.stream.Close()
	}
	if s.winStream != nil {
		_ = s.winStream.Close()
	}
	if s.adlxStream != nil {
		_ = s.adlxStream.Close()
	}
	s.wg.Wait()
	s.finalizeAMD()
	s.finalizeWSL()
	s.finalizeWindows()
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closeSeg(time.Now())
	return s.samples, summarize(s.samples, s.segs, s.tokens, s.hz)
}
