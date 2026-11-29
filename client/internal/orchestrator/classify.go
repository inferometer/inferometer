package orchestrator

import (
	"os"
	"regexp"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

// Stage says where in the engine lifecycle a failure happened.
type Stage int

const (
	StageInstall Stage = iota // download / install
	StageLoad                 // launch until ready
	StageRun                  // after ready (during the benchmark)
)

var (
	oomPatterns  = []string{"out of memory", "cuda error: out of memory", "failed to allocate", "cudamalloc failed", "hipmalloc failed", "std::bad_alloc"}
	archPatterns = []string{"no kernel image", "unsupported gpu", "unsupported device"}
	archRe       = regexp.MustCompile(`(?:unsupported|unknown|invalid|not supported).{0,40}gfx[0-9a-f]+|gfx[0-9a-f]+.{0,40}(?:unsupported|not supported|unknown)`)
	// the engine binary could not be started at all: a broken install or a wrong bin_path, not a model load failure
	execPatterns = []string{"fork/exec", "executable file not found", "exec format error", "permission denied"}
	// a wrapper looked for a server binary that was never built or installed (e.g. Ollama's llama-server child)
	missingBinaryPatterns = []string{"binary not found", "not found (checked:", "cmake -s llama/server", "cmake --build"}
	modelPats             = []string{"unknown model architecture", "unsupported model architecture", "model architecture not supported", "unrecognized model architecture", "unsupported architecture"}
)

// Classify maps a failure to a schema.Failure from the lifecycle stage, whether the readiness wait
// timed out, and the engine log. Log patterns win over the generic class (an OOM during run is "oom").
func Classify(stage Stage, timedOut bool, log string, scrub ...string) *schema.Failure {
	f := &schema.Failure{LogTail: tailLog(log, scrub)}
	if stage == StageInstall {
		f.Class = schema.FailInstall
		return f
	}
	l := strings.ToLower(log)
	has := func(ps []string) bool {
		for _, p := range ps {
			if strings.Contains(l, p) {
				return true
			}
		}
		return false
	}
	switch {
	case stage == StageLoad && (strings.Contains(l, "version `glibc_") || strings.Contains(l, "glibc_") && strings.Contains(l, "not found")):
		f.Class = schema.FailInstall // the prebuilt binary needs a newer C library than this OS has
	case stage == StageLoad && has(execPatterns) && (strings.Contains(l, "no such file") || strings.Contains(l, "not found") || strings.Contains(l, "exec format") || strings.Contains(l, "permission denied")):
		f.Class = schema.FailInstall
	case has(missingBinaryPatterns):
		// A missing child binary is a broken install, not an engine crash. It must not count as a
		// compatibility result, even when the failure surfaces during a run request.
		f.Class = schema.FailInstall
	case has(oomPatterns):
		f.Class = schema.FailOOM
	case has(archPatterns) || archRe.MatchString(l):
		f.Class = schema.FailUnsupportedArch
	case has(modelPats):
		f.Class = schema.FailUnsupportedModel
	case timedOut:
		f.Class = schema.FailTimeout
	case stage == StageLoad:
		f.Class = schema.FailLoad
	default:
		f.Class = schema.FailCrash
	}
	return f
}

// InstallFailure records an install failure; the error text is the log tail.
func InstallFailure(err error, scrub ...string) *schema.Failure {
	return Classify(StageInstall, false, err.Error(), scrub...)
}

const maxLogTail = 8000 // schema limit is 8192 bytes

// tailLog keeps the last maxLogTail bytes and strips the home directory (privacy: no paths/usernames).
func tailLog(s string, scrub []string) string {
	if h, err := os.UserHomeDir(); err == nil && h != "" && len(h) > 1 {
		scrub = append(scrub, h)
	}
	for _, p := range scrub {
		if len(p) > 1 {
			s = strings.ReplaceAll(s, p, "~")
		}
	}
	if len(s) > maxLogTail {
		s = s[len(s)-maxLogTail:]
	}
	return s
}
