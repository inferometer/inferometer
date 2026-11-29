// Package hwinfo detects hardware and OS facts (BENCHMARK_SPEC §2.1). Detection fails soft:
// anything that cannot be determined is left empty and a note is added to DetectionWarnings.
// Values are never invented. External commands go through execx.Runner; sysfs/procfs reads
// go through an injectable fs.FS rooted at "/" (paths without a leading slash).
package hwinfo

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io/fs"
	"math"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/schema"
)

// fingerprintSalt is mixed into the hardware fingerprint (see Fingerprint).
const fingerprintSalt = "inferbench-fp-v1" // pre-rename value kept on purpose: changing it changes every hardware fingerprint

// Options controls detection. Zero value means "this machine".
type Options struct {
	FS   fs.FS  // rooted at "/"; nil means os.DirFS("/")
	GOOS string // "" means runtime.GOOS
	// Live enables in-process probes (gopsutil, cpuid) that cannot be faked. Tests set it false.
	Live bool
}

// Detect probes the current machine.
func Detect(ctx context.Context, r execx.Runner, fsys fs.FS) schema.Hardware {
	return DetectWith(ctx, r, Options{FS: fsys, Live: true})
}

// DetectWith probes with explicit options.
func DetectWith(ctx context.Context, r execx.Runner, o Options) schema.Hardware {
	if o.FS == nil {
		o.FS = os.DirFS("/")
	}
	if o.GOOS == "" {
		o.GOOS = runtime.GOOS
	}
	d := &detector{ctx: ctx, r: r, o: o}
	switch o.GOOS {
	case "linux":
		d.linux()
	case "windows":
		d.windows()
	case "darwin":
		d.macos()
	default:
		d.warn("unsupported OS %q: no hardware detection", o.GOOS)
	}
	if d.hw.GPUs == nil {
		d.hw.GPUs = []schema.GPU{}
	}
	for i := range d.hw.GPUs {
		d.hw.GPUs[i].Index = i
	}
	d.hw.DetectionWarnings = d.warnings
	if d.hw.DetectionWarnings == nil {
		d.hw.DetectionWarnings = []string{}
	}
	d.hw.Fingerprint = Fingerprint(d.hw)
	return d.hw
}

type detector struct {
	ctx      context.Context
	r        execx.Runner
	o        Options
	hw       schema.Hardware
	warnings []string
}

func (d *detector) warn(f string, a ...any) { d.warnings = append(d.warnings, fmt.Sprintf(f, a...)) }

func (d *detector) setRuntime(k, v string) {
	if v == "" {
		return
	}
	if d.hw.Runtimes == nil {
		d.hw.Runtimes = map[string]string{}
	}
	d.hw.Runtimes[k] = v
}

// has reports whether a binary is on PATH.
func (d *detector) has(name string) bool {
	_, err := d.r.LookPath(name)
	return err == nil
}

func (d *detector) readFile(p string) (string, bool) {
	b, err := fs.ReadFile(d.o.FS, p)
	if err != nil {
		return "", false
	}
	return strings.TrimSpace(string(b)), true
}

// Fingerprint is sha256(salt + canonical sorted list of cpu model, gpu pci ids + vram, ram total rounded).
func Fingerprint(hw schema.Hardware) string {
	var parts []string
	parts = append(parts, "cpu:"+strings.ToLower(strings.TrimSpace(hw.CPU.Model)))
	for _, g := range hw.GPUs {
		id := g.PCIID
		if id == "" {
			id = "name=" + strings.ToLower(g.Name)
		}
		parts = append(parts, fmt.Sprintf("gpu:%s:%.0f", strings.ToLower(id), math.Round(g.VRAMGB)))
	}
	parts = append(parts, fmt.Sprintf("ram:%.0f", math.Round(hw.RAM.TotalGB)))
	sort.Strings(parts)
	sum := sha256.Sum256([]byte(fingerprintSalt + "\n" + strings.Join(parts, "\n")))
	return hex.EncodeToString(sum[:])
}

// pciID formats vendor and device as lowercase "vvvv:dddd" from 0x-prefixed or bare hex.
func pciID(vendor, device string) string {
	v, d := hex4(vendor), hex4(device)
	if v == "" || d == "" {
		return ""
	}
	return v + ":" + d
}

func hex4(s string) string {
	s = strings.ToLower(strings.TrimPrefix(strings.ToLower(strings.TrimSpace(s)), "0x"))
	if s == "" {
		return ""
	}
	if _, err := strconv.ParseUint(s, 16, 32); err != nil {
		return ""
	}
	for len(s) < 4 {
		s = "0" + s
	}
	return s
}

func round2(f float64) float64 { return math.Round(f*100) / 100 }

func atof(s string) float64 {
	s = strings.TrimSpace(s)
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0
	}
	return f
}

func atoi(s string) int {
	s = strings.TrimSpace(s)
	n, err := strconv.Atoi(s)
	if err != nil {
		return 0
	}
	return n
}
