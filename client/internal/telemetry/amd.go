package telemetry

import (
	"io/fs"
	"path"
	"sort"
	"strconv"
	"strings"
)

// amdCard is the sysfs device directory of one AMD GPU.
type amdCard struct {
	index int // hardware GPU index (position in Hardware.GPUs)
	dev   string
}

// findAMDCards maps AMD entries of hw GPU list (given by vendor per index) onto /sys/class/drm cards in order.
func findAMDCards(fsys fs.FS, vendors []string) []amdCard {
	ents, err := fs.ReadDir(fsys, "sys/class/drm")
	if err != nil {
		return nil
	}
	var cards []string
	for _, e := range ents {
		n := e.Name()
		if strings.HasPrefix(n, "card") && !strings.Contains(n, "-") {
			cards = append(cards, n)
		}
	}
	sort.Slice(cards, func(i, j int) bool {
		return len(cards[i]) < len(cards[j]) || (len(cards[i]) == len(cards[j]) && cards[i] < cards[j])
	})
	var amdDevs []string
	for _, c := range cards {
		dev := path.Join("sys/class/drm", c, "device")
		if v, err := fs.ReadFile(fsys, path.Join(dev, "vendor")); err == nil && strings.TrimSpace(string(v)) == "0x1002" {
			amdDevs = append(amdDevs, dev)
		}
	}
	var out []amdCard
	k := 0
	for i, v := range vendors {
		if v == "amd" && k < len(amdDevs) {
			out = append(out, amdCard{i, amdDevs[k]})
			k++
		}
	}
	return out
}

func readNum(fsys fs.FS, p string) (float64, bool) {
	b, err := fs.ReadFile(fsys, p)
	if err != nil {
		return 0, false
	}
	f, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64)
	return f, err == nil
}

func readAMD(fsys fs.FS, c amdCard) GPUSample {
	g := GPUSample{Index: c.index}
	g.UtilPct, _ = readNum(fsys, path.Join(c.dev, "gpu_busy_percent"))
	if v, ok := readNum(fsys, path.Join(c.dev, "mem_info_vram_used")); ok {
		g.VRAMUsedMB = v / (1 << 20)
	}
	if hw, err := fs.Glob(fsys, path.Join(c.dev, "hwmon/hwmon*")); err == nil && len(hw) > 0 {
		h := hw[0]
		if v, ok := readNum(fsys, path.Join(h, "power1_average")); ok {
			g.PowerW, g.HasPower = v/1e6, true
		} else if v, ok := readNum(fsys, path.Join(h, "power1_input")); ok {
			g.PowerW, g.HasPower = v/1e6, true
		}
		if v, ok := readNum(fsys, path.Join(h, "temp1_input")); ok {
			g.TempC = v / 1000
		}
		if v, ok := readNum(fsys, path.Join(h, "freq1_input")); ok {
			g.SMClockMHz = v / 1e6
		}
		if v, ok := readNum(fsys, path.Join(h, "freq2_input")); ok {
			g.MemClockMHz = v / 1e6
		}
	}
	return g
}
