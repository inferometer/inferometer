package main

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"github.com/inferometer/inferometer/client/internal/procinfo"
	"github.com/inferometer/inferometer/schema"
)

// Looking at the engine's process and at the files next to it needs a yes: an answer, --inspect-process, or an engine
// that the client started itself. Nothing else in this package may call these two (TestLookupsGoThroughThePermission).
var (
	processForEndpoint = procinfo.ForEndpoint
	backendFromLibs    = procinfo.BackendFromLibs
)

var knownBackends = []string{"cuda", "rocm", "vulkan", "metal", "sycl", "cpu"}

const (
	inspectQuestion = "Identify the engine from the local process serving this port and its git checkout? Reads the process list, runs `git` in the engine's folder and reads the size of the model files its command names; shown to you before any upload. Also lets Inferometer count other programs using the GPU (a count only; without it that check is skipped). y/n"
	// The same permission, asked for the reason that matters most when nothing has named the backend.
	inspectForBackendQuestion = "May Inferometer look up the program behind this port (its start command, the file names and git version in its folder, and the size of its model files), so that it can tell which backend, such as CUDA or Vulkan, you are testing and whether other programs use the GPU? y/N"
	pelicanBackendQuestion    = "May Inferometer look up the program behind this port and the file names in its folder, so that it can tell which backend, such as CUDA or Vulkan, drew the picture? y/N"
)

// canAnswer reports whether somebody can answer a question on stdin. A reader that is no file is a test.
func canAnswer(stdin io.Reader) bool {
	f, ok := stdin.(*os.File)
	if !ok {
		return true
	}
	st, err := f.Stat()
	if err != nil || st.Mode()&os.ModeCharDevice == 0 {
		return false
	}
	null, err := os.Stat(os.DevNull)
	return err != nil || !os.SameFile(st, null)
}

// mayInspect asks the one question about the local engine process, unless a flag answers it or nobody can.
func mayInspect(in *bufio.Reader, w io.Writer, o runOpts, question string) bool {
	if o.inspectProcess {
		return true
	}
	if o.yes || o.noTerminal {
		return false
	}
	ans := strings.ToLower(ask(in, w, question, "n"))
	return ans == "y" || ans == "yes"
}

// wantInspect asks before reading the process list, the engine's folder and its git checkout.
func wantInspect(in *bufio.Reader, w io.Writer, o runOpts, backendKnown bool) bool {
	if backendKnown {
		return mayInspect(in, w, o, inspectQuestion)
	}
	return mayInspect(in, w, o, inspectForBackendQuestion)
}

// askBackend lets the user name a backend that nothing else has named. Enter, or the end of the input, skips it.
func askBackend(in *bufio.Reader, w io.Writer, consequence string) (name, source string) {
	b := normalizeBackend(askValid(in, w, "  backend: "+strings.Join(knownBackends, ", ")+" (Enter skips this; "+consequence+")", "", func(s string) string {
		if s == "" || slices.Contains(knownBackends, normalizeBackend(s)) {
			return ""
		}
		return fmt.Sprintf("%q is not one of them.", s)
	}))
	if b == "" {
		return "", ""
	}
	return b, schema.BackendSourceUser
}

// noteUnknownBackend says before the test what an unknown backend means, and how to name it when nobody can be asked.
func noteUnknownBackend(w io.Writer, o runOpts, local bool, consequence string) {
	flag := "--engine-backend " + strings.Join(knownBackends, "|")
	switch {
	case o.launchedPID != 0:
		fmt.Fprintf(w, "note: the engine's backend is unknown; %s.\n", consequence)
	case !o.yes && !o.noTerminal:
		fmt.Fprintf(w, "The backend stays unknown; %s. You can still upload it.\n", consequence)
	case local && !o.inspectProcess:
		fmt.Fprintf(w, "note: the engine's backend is unknown; %s. Name it with %s, or add --inspect-process to let the client look it up in the local engine process.\n", consequence, flag)
	default:
		fmt.Fprintf(w, "note: the engine's backend is unknown; %s. Name it with %s.\n", consequence, flag)
	}
}
