package upload

import (
	"os"
	"os/user"
	"strings"

	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/schema/redact"
)

// ScrubOptions lists values that must never leave the machine. The rules are in schema/redact, which the server
// applies again.
type ScrubOptions = redact.Options

// DefaultScrubOptions fills the host name, login name and home directory of this machine.
func DefaultScrubOptions() ScrubOptions {
	o := ScrubOptions{HideCacheRepos: true}
	o.Hostname, _ = os.Hostname()
	o.HomeDir, _ = os.UserHomeDir()
	if u, err := user.Current(); err == nil {
		o.Username = u.Username
		if i := strings.LastIndexAny(o.Username, `\/`); i >= 0 { // DOMAIN\user
			o.Username = o.Username[i+1:]
		}
	}
	if o.Username == "" {
		o.Username = os.Getenv("USER")
	}
	if o.Username == "" {
		o.Username = os.Getenv("USERNAME")
	}
	return o
}

// Scrub returns a copy of run without private data, and the number of strings that changed. The input is not
// changed. Model output is not rewritten by pattern rules: the server grades it again. From suite 2.0 the task items
// are graded again here, because a removed secret or a clipped reply may change the uploaded text.
func Scrub(run *schema.Run, o ScrubOptions) (*schema.Run, int, error) {
	out, n, err := o.Run(run)
	if err == nil {
		taskgrade.Regrade(out)
	}
	return out, n, err
}
