package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/client/internal/hwinfo"
	"github.com/inferometer/inferometer/client/internal/microbench"
	"github.com/inferometer/inferometer/schema"
	"github.com/spf13/cobra"
)

type detectOutput struct {
	Hardware   schema.Hardware    `json:"hardware"`
	Microbench *schema.Microbench `json:"microbench,omitempty"`
}

func init() {
	var asJSON, withMicro bool
	cmd := &cobra.Command{
		Use:   "detect",
		Short: "Detect hardware and OS facts (what a run would record)",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			ctx := cmd.Context()
			if ctx == nil {
				ctx = context.Background()
			}
			hw := hwinfo.Detect(ctx, execx.Real{}, nil)
			out := detectOutput{Hardware: hw}
			if withMicro {
				mb, err := microbench.RAM(ctx, microbench.RAMOptions{L3Bytes: uint64(hw.CPU.L3MB * (1 << 20))})
				if err != nil {
					fmt.Fprintln(cmd.ErrOrStderr(), "warning: RAM microbenchmark:", err)
				}
				if gmb, err := microbench.GPU(ctx, execx.Real{Timeout: 60 * time.Second}); err != nil {
					fmt.Fprintln(cmd.ErrOrStderr(), "warning: GPU microbenchmark:", err)
				} else {
					if mb == nil {
						mb = &schema.Microbench{}
					}
					microbench.Merge(mb, gmb)
				}
				out.Microbench = mb
			}
			w := cmd.OutOrStdout()
			if asJSON {
				// Hardware only unless microbench was requested.
				var v any = hw
				if withMicro {
					v = out
				}
				enc := json.NewEncoder(w)
				enc.SetIndent("", "  ")
				return enc.Encode(v)
			}
			printHardware(w, hw)
			if out.Microbench != nil {
				printMicrobench(w, out.Microbench)
			}
			return nil
		},
	}
	cmd.Flags().BoolVar(&asJSON, "json", false, "print machine-readable JSON")
	cmd.Flags().BoolVar(&withMicro, "with-microbench", false, "also run the RAM (and GPU, if ibgpu is installed) microbenchmarks")
	rootCmd.AddCommand(cmd)
}

func printHardware(w io.Writer, hw schema.Hardware) {
	c := hw.CPU
	fmt.Fprintf(w, "CPU:  %s (%d cores / %d threads", c.Model, c.Cores, c.Threads)
	if c.BoostMHz > 0 {
		fmt.Fprintf(w, ", boost %d MHz", c.BoostMHz)
	}
	if c.L3MB > 0 {
		fmt.Fprintf(w, ", L3 %.0f MB", c.L3MB)
	}
	fmt.Fprintln(w, ")")
	if len(c.ISA) > 0 {
		fmt.Fprintf(w, "ISA:  %s\n", strings.Join(c.ISA, " "))
	}
	r := hw.RAM
	fmt.Fprintf(w, "RAM:  %.1f GB", r.TotalGB)
	if r.Type != "" {
		fmt.Fprintf(w, " %s", r.Type)
	}
	if r.SpeedMTs > 0 {
		fmt.Fprintf(w, "-%d", r.SpeedMTs)
	}
	if r.DIMMs > 0 {
		fmt.Fprintf(w, " (%d DIMMs)", r.DIMMs)
	}
	fmt.Fprintln(w)
	if len(hw.GPUs) == 0 {
		fmt.Fprintln(w, "GPU:  none detected")
	}
	for _, g := range hw.GPUs {
		fmt.Fprintf(w, "GPU%d: %s [%s] %.1f GB", g.Index, g.Name, g.PCIID, g.VRAMGB)
		if g.Integrated {
			fmt.Fprint(w, " (integrated)")
		}
		if g.Compute != "" {
			fmt.Fprintf(w, ", %s", g.Compute)
		}
		if g.PCIe != nil {
			fmt.Fprintf(w, ", PCIe %dx%d (max %dx%d)", g.PCIe.GenCur, g.PCIe.WidthCur, g.PCIe.GenMax, g.PCIe.WidthMax)
		}
		if g.PowerLimitW > 0 {
			fmt.Fprintf(w, ", %.0f W", g.PowerLimitW)
		}
		if g.Driver != "" {
			fmt.Fprintf(w, ", driver %s", g.Driver)
		}
		fmt.Fprintln(w)
	}
	o := hw.OS
	fmt.Fprintf(w, "OS:   %s %s (kernel %s)", o.Name, o.Version, o.Kernel)
	if o.WSL {
		fmt.Fprint(w, " [WSL]")
	}
	if o.Container {
		fmt.Fprint(w, " [container]")
	}
	fmt.Fprintln(w)
	if len(hw.Runtimes) > 0 {
		var kv []string
		for _, k := range []string{"cuda_driver", "cuda_toolkit", "rocm", "hip", "vulkan", "metal", "oneapi"} {
			if v, ok := hw.Runtimes[k]; ok {
				kv = append(kv, k+" "+v)
			}
		}
		fmt.Fprintf(w, "Runtimes: %s\n", strings.Join(kv, ", "))
	}
	if hw.Laptop != nil {
		fmt.Fprintf(w, "Laptop: %v\n", *hw.Laptop)
	}
	fmt.Fprintf(w, "Fingerprint: %s\n", hw.Fingerprint)
	for _, wn := range hw.DetectionWarnings {
		fmt.Fprintf(w, "warning: %s\n", wn)
	}
}

func printMicrobench(w io.Writer, m *schema.Microbench) {
	f := func(label string, v *float64, unit string) {
		if v != nil {
			fmt.Fprintf(w, "  %-12s %8.1f %s\n", label, *v, unit)
		}
	}
	fmt.Fprintln(w, "Microbench:")
	f("RAM read", m.RAMReadGBs, "GB/s")
	f("RAM write", m.RAMWriteGBs, "GB/s")
	f("RAM copy", m.RAMCopyGBs, "GB/s")
	f("RAM latency", m.RAMLatencyNs, "ns")
	f("VRAM read", m.VRAMReadGBs, "GB/s")
	f("VRAM copy", m.VRAMCopyGBs, "GB/s")
	f("H2D", m.H2DGBs, "GB/s")
	f("D2H", m.D2HGBs, "GB/s")
	f("FP16", m.FP16TFLOPS, "TFLOPS")
}
