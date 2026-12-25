package procinfo

import (
	"context"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/inferometer/inferometer/client/internal/execx"
)

func TestNormalizeRemote(t *testing.T) {
	cases := map[string]string{
		"https://github.com/example-user/PolyStrata.git": "https://github.com/example-user/PolyStrata",
		"git@github.com:someone/llama.cpp.git":           "https://github.com/someone/llama.cpp",
		"ssh://git@github.com:22/a/b.git":                "https://github.com/a/b",
		"https://user:token@github.com/a/b":              "https://github.com/a/b",
		"/home/me/local/repo":                            "",
		"":                                               "",
	}
	for in, want := range cases {
		if got := NormalizeRemote(in); got != want {
			t.Errorf("%q: got %q want %q", in, got, want)
		}
	}
}

func TestEngineAndMatch(t *testing.T) {
	tr := Tree{
		Listener: Proc{Exe: "/home/u/polystrata/.venv/bin/python3.12", Cmdline: []string{"python", "serve/server.py", "--engine", "strata"}},
		Children: []Proc{{Exe: "/home/u/polystrata/engine-poly/strata-poly", Cmdline: []string{"strata-poly", "--serve"}}},
	}
	if e := tr.Engine(); e.Exe != "/home/u/polystrata/engine-poly/strata-poly" {
		t.Fatalf("engine proc: %+v", e)
	}
	pats := map[string][]string{"polystrata": {`(?i)polystrata`, `strata-poly`}}
	if got := MatchEngine(tr, pats); got != "polystrata" {
		t.Fatalf("match: %q", got)
	}
	if got := MatchEngine(Tree{Listener: Proc{Exe: "/usr/bin/llama-server"}}, pats); got != "" {
		t.Fatalf("false match: %q", got)
	}
}

func TestGitFor(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(root, "engine-poly", "strata-poly")
	f := &execx.Fake{Outputs: map[string]string{
		execx.Key("git", "-C", root, "rev-parse", "--abbrev-ref", "HEAD"):                         "inkling2\n",
		execx.Key("git", "-C", root, "rev-parse", "--short=9", "HEAD"):                            "6e610541f\n",
		execx.Key("git", "-C", root, "describe", "--tags"):                                        "v0.2.22-5-g6e610541f\n",
		execx.Key("git", "-C", root, "status", "--porcelain", "--untracked-files=no"):             " M engine.cpp\n",
		execx.Key("git", "-C", root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"): "fork/inkling2\n",
		execx.Key("git", "-C", root, "remote", "get-url", "origin"):                               "https://github.com/VecSzn/PolyStrata.git\n",
		execx.Key("git", "-C", root, "remote"):                                                    "fork\n",
		execx.Key("git", "-C", root, "remote", "get-url", "fork"):                                 "https://github.com/example-user/PolyStrata.git\n",
	}}
	g, ok := GitFor(context.Background(), f, bin)
	if !ok || g.Branch != "inkling2" || g.Commit != "6e610541f" || g.Remote != "https://github.com/example-user/PolyStrata" ||
		g.Tag != "v0.2.22-5-g6e610541f" || !g.Dirty {
		t.Fatalf("git: %+v ok=%v", g, ok)
	}
}

func TestOwnFunc(t *testing.T) {
	self, parent := int32(os.Getpid()), int32(os.Getppid())
	for _, tc := range []struct {
		name  string
		roots []int32
		pid   int
		want  bool
	}{
		{"root itself", []int32{self}, int(self), true},
		{"descendant of parent", []int32{parent}, int(self), true},
		{"unrelated root", []int32{1<<30 - 1}, int(self), false},
		{"no roots", nil, int(self), false},
		{"invalid pid", []int32{self}, -1, false},
	} {
		if got := OwnFunc(tc.roots...)(tc.pid); got != tc.want {
			t.Errorf("%s: got %v want %v", tc.name, got, tc.want)
		}
	}
}

// Command lines are read only with consent, and the address engines print for "all interfaces" is this machine.
func TestForEndpoint(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("listing the sockets of a process needs privileges elsewhere")
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	port := l.Addr().(*net.TCPAddr).Port
	for _, host := range []string{"127.0.0.1", "0.0.0.0"} {
		for _, consent := range []bool{false, true} {
			tr, ok := ForEndpoint(context.Background(), fmt.Sprintf("http://%s:%d", host, port), consent)
			if !ok || tr.Listener.PID != int32(os.Getpid()) || tr.Listener.Exe == "" {
				t.Fatalf("%s: ok=%v %+v", host, ok, tr)
			}
			if (len(tr.Listener.Cmdline) > 0) != consent {
				t.Fatalf("%s consent=%v: command line %q", host, consent, tr.Listener.Cmdline)
			}
		}
	}
	if _, ok := ForEndpoint(context.Background(), fmt.Sprintf("http://203.0.113.9:%d", port), true); ok {
		t.Fatal("another machine's address must not match a local process")
	}
}
