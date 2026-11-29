package hwinfo

import (
	"encoding/csv"
	"fmt"
	"regexp"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

const nvidiaQuery = "index,name,pci.device_id,pci.sub_device_id,memory.total,driver_version,compute_cap,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,power.limit"

var cudaRe = regexp.MustCompile(`CUDA Version:\s*([0-9.]+)`)

// nvidia fills GPUs and the CUDA runtime from nvidia-smi. Returns the number of GPUs found.
func (d *detector) nvidia() int {
	if !d.has("nvidia-smi") {
		return 0
	}
	out, err := d.r.Run(d.ctx, "nvidia-smi", "--query-gpu="+nvidiaQuery, "--format=csv,noheader,nounits")
	if err != nil {
		d.warn("nvidia-smi query failed: %v", err)
		return 0
	}
	gpus, err := parseNvidiaCSV(string(out))
	if err != nil {
		d.warn("nvidia-smi output unparsable: %v", err)
	}
	d.hw.GPUs = append(d.hw.GPUs, gpus...)
	if len(gpus) > 0 {
		if o, err := d.r.Run(d.ctx, "nvidia-smi"); err == nil {
			if m := cudaRe.FindStringSubmatch(string(o)); m != nil {
				d.setRuntime("cuda_driver", m[1]) // max CUDA version the driver supports, not the engine's runtime
			}
		} else {
			d.warn("nvidia-smi CUDA version unavailable: %v", err)
		}
	}
	return len(gpus)
}

func na(s string) string {
	s = strings.TrimSpace(s)
	if strings.HasPrefix(s, "[") || strings.EqualFold(s, "n/a") {
		return ""
	}
	return s
}

// splitPCI splits nvidia-smi's "0xDDDDVVVV" into vendor and device hex.
func splitPCI(s string) (vendor, device string) {
	s = strings.TrimPrefix(strings.ToLower(strings.TrimSpace(s)), "0x")
	if len(s) != 8 {
		return "", ""
	}
	return s[4:], s[:4]
}

func parseNvidiaCSV(s string) ([]schema.GPU, error) {
	cr := csv.NewReader(strings.NewReader(s))
	cr.TrimLeadingSpace = true
	cr.FieldsPerRecord = -1
	rows, err := cr.ReadAll()
	var gpus []schema.GPU
	for _, f := range rows {
		if len(f) < 12 {
			err = fmt.Errorf("short row with %d fields", len(f))
			continue
		}
		for i := range f {
			f[i] = na(f[i])
		}
		g := schema.GPU{Vendor: "nvidia", Name: f[1], Driver: f[5], Compute: f[6]}
		v, dev := splitPCI(f[2])
		g.PCIID = pciID(v, dev)
		sv, sd := splitPCI(f[3])
		g.SubsysID = pciID(sv, sd)
		g.VRAMGB = round2(atof(f[4]) / 1024)
		pl := schema.PCIeLink{GenCur: atoi(f[7]), WidthCur: atoi(f[8]), GenMax: atoi(f[9]), WidthMax: atoi(f[10])}
		if pl != (schema.PCIeLink{}) {
			g.PCIe = &pl
		}
		g.PowerLimitW = atof(f[11])
		gpus = append(gpus, g)
	}
	return gpus, err
}
