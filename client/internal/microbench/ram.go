// Package microbench implements the P1 microbenchmarks (BENCHMARK_SPEC §3): pure-Go RAM bandwidth
// and latency, plus a wrapper around the optional ibgpu helper for GPU memory/PCIe/FP16.
package microbench

import (
	"context"
	"fmt"
	"math/rand/v2"
	"runtime"
	"sync"
	"time"

	"github.com/inferometer/inferometer/schema"
	"github.com/shirou/gopsutil/v4/cpu"
	"github.com/shirou/gopsutil/v4/mem"
)

const (
	gib       = 1 << 30
	mib       = 1 << 20
	minBuffer = 64 * mib
)

// RAMOptions tunes the RAM benchmark. Zero values select the SPEC defaults.
type RAMOptions struct {
	L3Bytes     uint64        // L3 size; buffer is max(4*L3, 1 GiB)
	FreeBytes   uint64        // free RAM; 0 means query gopsutil. Buffer is capped at 25% of it.
	BufferBytes uint64        // explicit buffer size override (tests)
	Workers     int           // 0 means physical core count
	Reps        int           // 0 means 5
	Budget      time.Duration // total wall-time cap for bandwidth kernels; 0 means 12 s (SPEC: whole P1 RAM test < 15 s)
	Latency     bool          // also run the pointer-chase latency test ("full" profile)
}

// BufferSize applies the SPEC §3 sizing rule: max(4×L3, 1 GiB), capped at 25% of free RAM
// (never below 64 MiB), rounded down to a multiple of 4 KiB.
func BufferSize(l3, free uint64) uint64 {
	n := uint64(gib)
	if 4*l3 > n {
		n = 4 * l3
	}
	if free > 0 && n > free/4 {
		n = free / 4
	}
	if n < minBuffer {
		n = minBuffer
	}
	return n &^ 4095
}

//lint:ignore U1000 write-only on purpose: the stores keep the bandwidth loops from being optimized away
var sink uint64

// RAM measures read, write and copy bandwidth in GB/s (1e9 bytes/s). Copy follows the STREAM convention
// and counts bytes read plus bytes written. One goroutine per physical core, each pinned to an OS thread,
// works on its own contiguous slice of one shared buffer. Best of Reps runs is kept. It honours ctx and returns
// partial results (with ctx.Err()) if cancelled.
func RAM(ctx context.Context, o RAMOptions) (*schema.Microbench, error) {
	if o.Reps <= 0 {
		o.Reps = 5
	}
	if o.Budget <= 0 {
		o.Budget = 12 * time.Second
	}
	if o.Workers <= 0 {
		n, err := cpu.CountsWithContext(ctx, false)
		if err != nil || n <= 0 {
			n = runtime.NumCPU()
		}
		o.Workers = n
	}
	size := o.BufferBytes
	if size == 0 {
		free := o.FreeBytes
		if free == 0 {
			if v, err := mem.VirtualMemoryWithContext(ctx); err == nil {
				free = v.Available
			}
		}
		size = BufferSize(o.L3Bytes, free)
	}
	words := int(size / 8)
	if words < o.Workers*16 {
		return nil, fmt.Errorf("buffer too small for %d workers", o.Workers)
	}
	deadline := time.Now().Add(o.Budget)
	buf := make([]uint64, words)
	chunk := (words / o.Workers) &^ 1 // even so halves are equal for copy
	slices := make([][]uint64, o.Workers)
	for i := range slices {
		slices[i] = buf[i*chunk : (i+1)*chunk]
	}
	mb := &schema.Microbench{}

	kernels := []struct {
		dst   **float64
		bytes float64
		fn    func(s []uint64) uint64
	}{
		// write first: it also faults every page in, so read/copy do not measure page faults.
		{&mb.RAMWriteGBs, float64(chunk*8) * float64(o.Workers), func(s []uint64) uint64 {
			for i := range s {
				s[i] = uint64(i) | 1
			}
			return 0
		}},
		{&mb.RAMReadGBs, float64(chunk*8) * float64(o.Workers), func(s []uint64) uint64 {
			var a, b, c, d uint64
			for i := 0; i+4 <= len(s); i += 4 {
				a += s[i]
				b += s[i+1]
				c += s[i+2]
				d += s[i+3]
			}
			return a + b + c + d
		}},
		{&mb.RAMCopyGBs, float64(chunk*8) * float64(o.Workers), func(s []uint64) uint64 {
			h := len(s) / 2
			copy(s[h:], s[:h])
			return uint64(s[h])
		}},
	}
	for ki, k := range kernels {
		// split the remaining budget evenly over the remaining kernels (at least one rep each)
		kEnd := time.Now().Add(time.Until(deadline) / time.Duration(len(kernels)-ki))
		best := 0.0
		for rep := 0; rep < o.Reps; rep++ {
			if err := ctx.Err(); err != nil {
				return mb, err
			}
			if rep > 0 && time.Now().After(kEnd) {
				break
			}
			el := timeParallel(slices, k.fn)
			if el <= 0 {
				continue
			}
			if gbs := k.bytes / el.Seconds() / 1e9; gbs > best {
				best = gbs
			}
		}
		if best > 0 {
			v := best
			*k.dst = &v
		}
	}
	if o.Latency {
		if err := ctx.Err(); err != nil {
			return mb, err
		}
		if ns, err := Latency(ctx, 256*mib); err == nil {
			mb.RAMLatencyNs = &ns
		} else {
			return mb, err
		}
	}
	return mb, ctx.Err()
}

// timeParallel runs fn on each slice in its own locked-thread goroutine, releasing all at once,
// and returns the wall time until the last finishes. For the copy kernel the byte count in the caller
// is bytes-read-plus-written per STREAM: the slice length covers half read + half written.
func timeParallel(slices [][]uint64, fn func([]uint64) uint64) time.Duration {
	var ready, done sync.WaitGroup
	start := make(chan struct{})
	sums := make([]uint64, len(slices))
	for i, s := range slices {
		ready.Add(1)
		done.Add(1)
		go func() {
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			ready.Done()
			<-start
			sums[i] = fn(s)
			done.Done()
		}()
	}
	ready.Wait()
	t0 := time.Now()
	close(start)
	done.Wait()
	el := time.Since(t0)
	for _, v := range sums {
		sink += v
	}
	return el
}

// Latency measures average dependent-load latency in ns with a random pointer chase over `bytes` of memory
// (one node per 64-byte cache line, single random cycle via Sattolo's algorithm).
func Latency(ctx context.Context, bytes int) (float64, error) {
	n := bytes / 64
	if n < 1024 {
		return 0, fmt.Errorf("latency buffer too small")
	}
	const stride = 16 // uint32 per cache line
	next := make([]uint32, n*stride)
	perm := make([]uint32, n)
	for i := range perm {
		perm[i] = uint32(i)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for i := n - 1; i > 0; i-- {
		j := rng.IntN(i)
		perm[i], perm[j] = perm[j], perm[i]
	}
	for i := 0; i < n; i++ {
		next[int(perm[i])*stride] = perm[(i+1)%n]
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	const steps = 4_000_000
	best := 0.0
	for rep := 0; rep < 3; rep++ {
		p := uint32(0)
		t0 := time.Now()
		for i := 0; i < steps; i++ {
			p = next[int(p)*stride]
		}
		ns := float64(time.Since(t0).Nanoseconds()) / steps
		sink += uint64(p)
		if best == 0 || ns < best {
			best = ns
		}
		if ctx.Err() != nil {
			return best, ctx.Err()
		}
	}
	return best, nil
}
