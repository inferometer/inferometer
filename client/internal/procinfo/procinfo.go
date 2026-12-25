// Package procinfo identifies the local process serving an endpoint on this machine and the
// source checkout it was built from. API responses can't always tell engines apart (PolyStrata
// reports itself as "strata"); the serving process's command line and git checkout can.
// Everything here is read-only and fail-soft.
package procinfo

import (
	"context"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	psnet "github.com/shirou/gopsutil/v4/net"
	"github.com/shirou/gopsutil/v4/process"

	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/client/internal/locality"
)

// Proc is one process in the serving tree.
type Proc struct {
	PID     int32
	Exe     string
	Cmdline []string
}

// Tree is the listener plus its descendants (depth ≤ 2).
type Tree struct {
	Listener Proc
	Children []Proc
}

// All returns listener followed by children.
func (t Tree) All() []Proc { return append([]Proc{t.Listener}, t.Children...) }

// interpreters are skipped when choosing the "engine" process of a tree.
var interpreters = regexp.MustCompile(`(?i)(^|[/\\])(python[0-9.]*|node|bun|deno|uvicorn|gunicorn|java|conhost|cmd|powershell|pwsh)(\.exe)?$`)

// Engine picks the most specific engine process: the first non-interpreter descendant, else the listener.
func (t Tree) Engine() Proc {
	for _, c := range t.Children {
		if !interpreters.MatchString(c.Exe) {
			return c
		}
	}
	return t.Listener
}

// ForEndpoint returns the process tree listening on endpoint's port if the host is this machine. Command lines are read
// only with cmdlines set, which needs the user's consent (--inspect-process).
func ForEndpoint(ctx context.Context, endpoint string, cmdlines bool) (Tree, bool) {
	u, err := url.Parse(endpoint)
	if err != nil || !locality.HostIsThisMachine(endpoint) {
		return Tree{}, false
	}
	port, err := strconv.Atoi(u.Port())
	if err != nil {
		if u.Scheme == "https" {
			port = 443
		} else {
			port = 80
		}
	}
	conns, err := psnet.ConnectionsWithContext(ctx, "tcp")
	if err != nil {
		return Tree{}, false
	}
	var pid int32
	for _, c := range conns {
		if c.Status == "LISTEN" && int(c.Laddr.Port) == port && c.Pid > 0 {
			pid = c.Pid
			break
		}
	}
	if pid == 0 {
		return Tree{}, false
	}
	p, err := process.NewProcessWithContext(ctx, pid)
	if err != nil {
		return Tree{}, false
	}
	t := Tree{Listener: describe(ctx, p, cmdlines)}
	if kids, err := p.ChildrenWithContext(ctx); err == nil {
		for _, k := range kids {
			t.Children = append(t.Children, describe(ctx, k, cmdlines))
			if gk, err := k.ChildrenWithContext(ctx); err == nil {
				for _, g := range gk {
					t.Children = append(t.Children, describe(ctx, g, cmdlines))
				}
			}
		}
	}
	return t, true
}

func describe(ctx context.Context, p *process.Process, cmdline bool) Proc {
	d := Proc{PID: p.Pid}
	d.Exe, _ = p.ExeWithContext(ctx)
	if cmdline {
		d.Cmdline, _ = p.CmdlineSliceWithContext(ctx)
	}
	return d
}

// Cwd returns the working directory of a process, "" when it cannot be read. Relative paths on its command line start
// there. Like the command line, it may be used only after the user allowed process inspection.
func Cwd(ctx context.Context, pid int32) string {
	p, err := process.NewProcessWithContext(ctx, pid)
	if err != nil {
		return ""
	}
	dir, _ := p.CwdWithContext(ctx)
	return dir
}

// MatchEngine returns the first engine id whose patterns match any process exe or command line.
func MatchEngine(t Tree, patterns map[string][]string) string {
	var hay []string
	for _, p := range t.All() {
		hay = append(hay, p.Exe, strings.Join(p.Cmdline, " "))
	}
	for id, pats := range patterns {
		for _, pat := range pats {
			re, err := regexp.Compile(pat)
			if err != nil {
				continue
			}
			for _, h := range hay {
				if h != "" && re.MatchString(h) {
					return id
				}
			}
		}
	}
	return ""
}

// Git describes the checkout containing a binary.
type Git struct {
	Remote string // normalized public https URL ("" if none or not convertible)
	Branch string
	Tag    string // exact tag, or `git describe --tags` form; "" if the repo has no tags
	Commit string
	Dirty  bool
}

// GitFor walks up from the executable's directory to find a git checkout and reads its remote,
// branch and commit through r (so tests can fake git).
func GitFor(ctx context.Context, r execx.Runner, exe string) (Git, bool) {
	if exe == "" {
		return Git{}, false
	}
	dir := filepath.Dir(exe)
	for i := 0; i < 6 && dir != "" && dir != filepath.Dir(dir); i++ {
		if _, err := os.Stat(filepath.Join(dir, ".git")); err == nil {
			return readGit(ctx, r, dir), true
		}
		dir = filepath.Dir(dir)
	}
	return Git{}, false
}

func readGit(ctx context.Context, r execx.Runner, dir string) Git {
	run := func(args ...string) string {
		out, err := r.Run(ctx, "git", append([]string{"-C", dir}, args...)...)
		if err != nil {
			return ""
		}
		return strings.TrimSpace(string(out))
	}
	g := Git{Branch: run("rev-parse", "--abbrev-ref", "HEAD"), Commit: run("rev-parse", "--short=9", "HEAD")}
	if t := run("describe", "--tags", "--exact-match"); t != "" {
		g.Tag = t
	} else {
		g.Tag = run("describe", "--tags")
	}
	g.Dirty = run("status", "--porcelain", "--untracked-files=no") != ""
	if g.Branch == "HEAD" {
		g.Branch = "" // detached
	}
	// Prefer the remote the current branch tracks (a fork's feature branch usually tracks the fork),
	// then "origin", then the first remote.
	remote := ""
	if up := run("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"); up != "" {
		if name, _, ok := strings.Cut(up, "/"); ok {
			remote = run("remote", "get-url", name)
		}
	}
	if remote == "" && g.Commit != "" {
		// No upstream: pick a remote that already has this commit, preferring "<remote>/<branch>".
		var first string
		for _, ln := range strings.Split(run("branch", "-r", "--contains", "HEAD"), "\n") {
			ref := strings.TrimSpace(ln)
			if ref == "" || strings.Contains(ref, "->") {
				continue
			}
			name, br, _ := strings.Cut(ref, "/")
			if first == "" {
				first = name
			}
			if g.Branch != "" && br == g.Branch {
				first = name
				break
			}
		}
		if first != "" {
			remote = run("remote", "get-url", first)
		}
	}
	if remote == "" {
		remote = run("remote", "get-url", "origin")
	}
	if remote == "" {
		if names := strings.Fields(run("remote")); len(names) > 0 {
			remote = run("remote", "get-url", names[0])
		}
	}
	g.Remote = NormalizeRemote(remote)
	return g
}

var scpLike = regexp.MustCompile(`^[\w.-]+@([\w.-]+):(.+)$`)

// NormalizeRemote converts git remotes to public https URLs without credentials or ".git".
func NormalizeRemote(remote string) string {
	remote = strings.TrimSpace(remote)
	if m := scpLike.FindStringSubmatch(remote); m != nil {
		remote = "https://" + m[1] + "/" + m[2]
	}
	u, err := url.Parse(remote)
	if err != nil || u.Host == "" {
		return ""
	}
	if u.Scheme == "ssh" || u.Scheme == "git" || u.Scheme == "http" {
		u.Scheme = "https"
	}
	if u.Scheme != "https" {
		return ""
	}
	u.User = nil
	u.Host = u.Hostname() // drop ssh ports
	u.Path = strings.TrimSuffix(strings.TrimSuffix(u.Path, "/"), ".git")
	u.RawQuery, u.Fragment = "", ""
	return u.String()
}

// OwnFunc returns a predicate that is true for the given root processes and any of their descendants
// (engine workers such as vLLM tensor-parallel ranks). It only follows parent links of the pids it is asked
// about, at most maxAncestors hops, and fails soft (false) when a process cannot be read. It records nothing.
func OwnFunc(roots ...int32) func(pid int) bool {
	set := map[int32]bool{}
	for _, r := range roots {
		if r > 0 {
			set[r] = true
		}
	}
	return func(pid int) bool {
		if len(set) == 0 || pid <= 0 {
			return false
		}
		cur := int32(pid)
		for i := 0; i <= maxAncestors; i++ {
			if set[cur] {
				return true
			}
			pr, err := process.NewProcess(cur)
			if err != nil {
				return false
			}
			ppid, err := pr.Ppid()
			if err != nil || ppid <= 0 || ppid == cur {
				return false
			}
			cur = ppid
		}
		return false
	}
}

const maxAncestors = 16
