package upload

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/user"
	"regexp"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

// ScrubOptions lists values that must never leave the machine.
type ScrubOptions struct {
	Hostname string   // machine hostname
	Username string   // login name
	Secrets  []string // API keys etc.; removed verbatim
	Endpoint string   // engine endpoint URL; removed verbatim
}

// DefaultScrubOptions fills hostname and username from the environment.
func DefaultScrubOptions() ScrubOptions {
	var o ScrubOptions
	o.Hostname, _ = os.Hostname()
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

const redacted = "<redacted>"

var (
	pathRe     = regexp.MustCompile(`(^|[\s=("'\[,])((?:~|[A-Za-z]:)?[/\\][^\s"')\],;]+)`)
	localURLRe = regexp.MustCompile(`https?://(?:localhost|127\.\d+\.\d+\.\d+|\[::1\]|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+|[A-Za-z0-9.-]+\.(?:local|lan|internal))(?::\d+)?[^\s"')]*`)
	keyRe      = regexp.MustCompile(`(?i)\b(?:sk-[A-Za-z0-9_-]{16,}|bearer\s+[A-Za-z0-9._~+/=-]{8,})`)
)

func (o ScrubOptions) literals() []*regexp.Regexp {
	var res []*regexp.Regexp
	for _, s := range []string{o.Hostname, o.Username} {
		s = strings.TrimSpace(s)
		if len(s) < 2 || strings.EqualFold(s, "localhost") {
			continue
		}
		res = append(res, regexp.MustCompile(`(?i)(?:^|\b|_)`+regexp.QuoteMeta(s)+`(?:\b|_|$)`))
	}
	return res
}

// scrubString applies the rules to one string; full selects the hostname/username/path/local-URL rules.
// Secrets, the endpoint and key-shaped strings are always removed, even from fields that otherwise keep
// catalog facts. ok reports whether it changed.
func (o ScrubOptions) scrubString(s string, lits []*regexp.Regexp, full bool) string {
	for _, sec := range append([]string{o.Endpoint}, o.Secrets...) {
		if len(sec) >= 4 {
			s = strings.ReplaceAll(s, sec, redacted)
		}
	}
	s = keyRe.ReplaceAllString(s, redacted)
	if !full {
		return s
	}
	s = localURLRe.ReplaceAllString(s, redacted)
	s = pathRe.ReplaceAllStringFunc(s, func(m string) string {
		sub := pathRe.FindStringSubmatch(m)
		p := strings.ReplaceAll(sub[2], `\`, "/")
		base := p[strings.LastIndex(p, "/")+1:]
		if base == "" {
			base = "<path>"
		}
		return sub[1] + base
	})
	return redactLiterals(s, lits)
}

func redactLiterals(s string, lits []*regexp.Regexp) string {
	for _, re := range lits {
		s = re.ReplaceAllStringFunc(s, func(m string) string {
			pre, post := "", ""
			if strings.HasPrefix(m, "_") {
				pre = "_"
			}
			if strings.HasSuffix(m, "_") && len(m) > 1 {
				post = "_"
			}
			return pre + redacted + post
		})
	}
	return s
}

// scrubField reports whether the JSON path is free text: a log tail, warning, launch path, model output or
// explanatory detail. Catalog facts (OS/GPU/engine/model names, source URLs, hashes) are left intact so the
// published run keeps identifying the hardware and engine; a hostname that happens to equal a distro name
// must not turn "Bazzite" into "<redacted>".
func scrubField(path []string) bool {
	if len(path) == 0 {
		return false
	}
	switch path[len(path)-1] {
	case "log_tail", "detection_warnings", "launch_cmd_raw", "launch_argv",
		"detail", "fallback_reason", "text", "output", "answer", "error", "got":
		return true
	}
	return false
}

func (o ScrubOptions) walk(v any, path []string, lits []*regexp.Regexp, n *int) any {
	switch t := v.(type) {
	case string:
		out := o.scrubString(t, lits, scrubField(path))
		if out != t {
			*n++
		}
		return out
	case []any:
		for i := range t {
			// Do not add a path segment for array elements: a string element of detection_warnings
			// or launch_argv must keep the field name as the last path segment.
			t[i] = o.walk(t[i], path, lits, n)
		}
		return t
	case map[string]any:
		for k, x := range t {
			t[k] = o.walk(x, append(path, k), lits, n)
		}
		return t
	}
	return v
}

// Scrub returns a copy of run with every string field cleaned of hostnames, usernames, absolute
// paths (reduced to base names), local/private URLs, the endpoint and secrets. The second result
// is the number of strings that were modified. The input is not changed.
func Scrub(run *schema.Run, o ScrubOptions) (*schema.Run, int, error) {
	raw, err := json.Marshal(run)
	if err != nil {
		return nil, 0, fmt.Errorf("encoding run: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var generic any
	if err := dec.Decode(&generic); err != nil {
		return nil, 0, fmt.Errorf("decoding run: %w", err)
	}
	n := 0
	generic = o.walk(generic, nil, o.literals(), &n)
	raw, err = json.Marshal(generic)
	if err != nil {
		return nil, 0, err
	}
	var out schema.Run
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, 0, fmt.Errorf("re-decoding scrubbed run: %w", err)
	}
	// Scrubbing can lengthen text (a short username becomes "<redacted>"), so an output that was
	// exactly at the 2048-byte cap at creation can grow past it here. Cap it again, or the run
	// would be rejected by the client's own pre-upload validation and lost.
	capOutputs(&out)
	o.scrubTasks(run, &out)
	return &out, n, nil
}

// capOutputs re-applies the per-field output cap after scrubbing.
func capOutputs(r *schema.Run) {
	if f := r.Fidelity; f != nil {
		for i := range f.Oracle {
			f.Oracle[i].Text = schema.CapUTF8(f.Oracle[i].Text, schema.MaxOutputBytes)
		}
		for i := range f.Canaries {
			f.Canaries[i].Text = schema.CapUTF8(f.Canaries[i].Text, schema.MaxOutputBytes)
		}
	}
	if t := r.Tasks; t != nil && !gradesUploadedText(r) {
		for i := range t.Items {
			t.Items[i].Output = schema.CapUTF8(t.Items[i].Output, schema.MaxOutputBytes)
		}
	}
	if a := r.Accuracy; a != nil {
		for i := range a.Benches {
			for j := range a.Benches[i].Items {
				it := &a.Benches[i].Items[j]
				it.Answer = schema.CapUTF8(it.Answer, schema.MaxOutputBytes)
				it.Error = schema.CapUTF8(it.Error, 1024)
			}
		}
	}
}
