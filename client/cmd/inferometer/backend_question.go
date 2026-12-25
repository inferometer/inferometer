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
	inspectQuestion = "To record which engine and version this is, Inferometer can look at the program behind this port.\n" +
		"It reads the process list, the git version in the engine's folder, and the model file sizes. It also checks whether other programs use the GPU. You see everything before an upload.\n" +
		"May it do that? y/n"
	// The same permission, asked for the reason that matters most when nothing has named the backend.
	inspectForBackendQuestion = "The engine doesn't say which backend it uses, for example CUDA or Vulkan. Inferometer can look at the program behind this port to find out.\n" +
		"It reads the start command, the file names and git version in its folder, and the model file sizes. It also checks whether other programs use the GPU.\n" +
		"May Inferometer look it up? y/N"
	pelicanBackendQuestion = "The engine doesn't say which backend it uses, for example CUDA or Vulkan. Inferometer can look at the program behind this port to find out.\n" +
		"It reads the start command and the file names in its folder.\n" +
		"May Inferometer look it up? y/N"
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
