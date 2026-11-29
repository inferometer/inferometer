package procinfo

import (
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// ggml loads GPU backends from separate libraries in dynamic-backend builds
// (ggml-vulkan.dll, libggml-cuda.so, ggml-hip.dll, ...); CPU variants are ggml-cpu-<isa>.
var ggmlLibRe = regexp.MustCompile(`(?i)^(?:lib)?ggml-(cuda|vulkan|hip|rocm|sycl|metal|opencl|musa|cann|cpu)(?:[-_.].*)?\.(?:dll|so(?:\.\d+)*|dylib)$`)

// BackendFromLibs infers the llama.cpp/ggml backend from the libraries next to the serving
// executable. It never reads file contents, only names. A single GPU backend present wins; with
// several, one that the process has loaded (Linux: /proc/<pid>/maps; pid 0 skips this) is chosen,
// otherwise the answer is ambiguous and "" is returned. Only CPU libraries means "cpu".
// A static build (no ggml-* libraries at all) yields "" and the caller falls back.
func BackendFromLibs(exe string, pid int32) (backend string, found []string) {
	if exe == "" {
		return "", nil
	}
	ents, err := os.ReadDir(filepath.Dir(exe))
	if err != nil {
		return "", nil
	}
	set := map[string]bool{}
	for _, e := range ents {
		if m := ggmlLibRe.FindStringSubmatch(e.Name()); m != nil {
			set[normBackend(m[1])] = true
		}
	}
	for b := range set {
		found = append(found, b)
	}
	sort.Strings(found)
	var gpus []string
	for _, b := range found {
		if b != "cpu" {
			gpus = append(gpus, b)
		}
	}
	switch {
	case len(gpus) == 1:
		return gpus[0], found
	case len(gpus) > 1:
		var loaded []string
		maps := readProcMaps(pid)
		for _, b := range gpus {
			if maps != "" && strings.Contains(strings.ToLower(maps), "ggml-"+backendLibName(b)) {
				loaded = append(loaded, b)
			}
		}
		if len(loaded) == 1 {
			return loaded[0], found
		}
		return "", found
	case set["cpu"]:
		return "cpu", found
	}
	return "", found
}

func normBackend(s string) string {
	s = strings.ToLower(s)
	if s == "hip" {
		return "rocm"
	}
	return s
}

func backendLibName(b string) string {
	if b == "rocm" {
		return "hip"
	}
	return b
}

func readProcMaps(pid int32) string {
	if pid <= 0 {
		return ""
	}
	b, err := os.ReadFile("/proc/" + strconv.Itoa(int(pid)) + "/maps")
	if err != nil {
		return ""
	}
	return string(b)
}

var (
	cmdBackendRe = regexp.MustCompile(`(?i)(?:^|\s)(?:-dev|--device)[ =]+(?:[a-z0-9_,-]*?)(cuda|vulkan|rocm|hip|sycl|metal|opencl|musa|cann)\d*`)
)

// BackendFromCmd reads a backend out of a launch command: llama.cpp's --device/-dev names devices
// like "Vulkan0" or "CUDA0", and "--device none" with no GPU layers means CPU.
func BackendFromCmd(cmd string) string {
	if m := cmdBackendRe.FindStringSubmatch(cmd); m != nil {
		return normBackend(m[1])
	}
	if regexp.MustCompile(`(?i)(?:^|\s)(?:-dev|--device)[ =]+none(?:\s|$)`).MatchString(cmd) {
		return "cpu"
	}
	return ""
}
