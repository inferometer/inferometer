package main

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/procinfo"
	"github.com/inferometer/inferometer/schema"
)

// session plays the user: it reads the prompt that was printed last and gives the answer listed for it, else Enter.
type session struct {
	mu       sync.Mutex
	log      strings.Builder
	answers  map[string]string
	lookedUp []string       // what the client looked at
	before   map[string]int // lookups done when a prompt was answered, by the key in answers
}

func (s *session) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.log.Write(p)
}

func (s *session) Read(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	text := s.log.String()
	prompt := text[strings.LastIndexByte(text, '\n')+1:]
	answer := ""
	for k, a := range s.answers {
		if strings.Contains(prompt, k) {
			s.before[k] = len(s.lookedUp)
			answer, s.answers[k] = a, a
			if first, rest, more := strings.Cut(a, "|"); more { // one answer after the other
				answer, s.answers[k] = first, rest
			}
		}
	}
	s.log.WriteString(answer + "\n")
	return copy(p, answer+"\n"), nil
}

func (s *session) output() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.log.String()
}

// newSession replaces the two functions that look at the engine's process and folder. libs is the backend they find.
func newSession(t *testing.T, libs string, answers map[string]string) *session {
	t.Helper()
	s := &session{answers: answers, before: map[string]int{}}
	oldP, oldL := processForEndpoint, backendFromLibs
	t.Cleanup(func() { processForEndpoint, backendFromLibs = oldP, oldL })
	seen := func(what string) {
		s.mu.Lock()
		defer s.mu.Unlock()
		s.lookedUp = append(s.lookedUp, what)
	}
	processForEndpoint = func(context.Context, string, bool) (procinfo.Tree, bool) {
		seen("process")
		return procinfo.Tree{Listener: procinfo.Proc{Exe: filepath.Join(t.TempDir(), "engine")}}, true
	}
	backendFromLibs = func(string, int32) (string, []string) {
		seen("folder")
		return libs, nil
	}
	return s
}

const (
	lookPrompt   = "May Inferometer look it up?"
	choicePrompt = "backend: cuda, rocm, vulkan, metal, sycl, cpu"
)

func TestBackendIsLookedUpOnlyAfterAYes(t *testing.T) {
	noBackend := strings.Replace(testBenchinfoDoc, `"backend": "rocm",`, "", 1)
	for _, c := range []struct {
		name            string
		answers         map[string]string
		o               runOpts
		libs, doc       string
		backend, source string
		looked, asked   bool
		says            string // before the test starts
	}{
		{name: "yes", answers: map[string]string{lookPrompt: "y"}, libs: "vulkan", backend: "vulkan", source: "libs", looked: true, asked: true},
		{name: "yes, but nothing found, then named", answers: map[string]string{lookPrompt: "y", choicePrompt: "cuda"}, backend: "cuda", source: "user", looked: true, asked: true},
		{name: "no, then named", answers: map[string]string{lookPrompt: "n", choicePrompt: "Vulkan"}, libs: "cuda", backend: "vulkan", source: "user", asked: true},
		{name: "no, then a typing error", answers: map[string]string{lookPrompt: "n", choicePrompt: "vulcan|vulkan"}, backend: "vulkan", source: "user", asked: true, says: `"vulcan" is not one of them`},
		{name: "no, then skipped", answers: map[string]string{lookPrompt: "n"}, libs: "cuda", asked: true, says: "The backend stays unknown; this run will not be ranked. You can still upload it."},
		{name: "Enter is a no", libs: "cuda", asked: true, says: "will not be ranked"},
		{name: "no, but the launch command names it", answers: map[string]string{"engine launch command": "llama-server --device Vulkan0"}, backend: "vulkan", source: "flag", asked: true},
		{name: "--yes", o: runOpts{yes: true}, libs: "cuda", says: "will not be ranked. Name it with --engine-backend cuda|rocm|vulkan|metal|sycl|cpu, or add --inspect-process"},
		{name: "--yes with the permission", o: runOpts{yes: true, inspectProcess: true}, libs: "cuda", backend: "cuda", source: "libs", looked: true},
		{name: "--yes with the backend", o: runOpts{yes: true, engineBackend: "cpu"}, libs: "cuda", backend: "cpu", source: "flag"},
		{name: "the flag names it", o: runOpts{engineBackend: "cpu"}, libs: "cuda", backend: "cpu", source: "flag"},
		{name: "the engine names it", doc: testBenchinfoDoc, libs: "cuda", backend: "rocm", source: "probe"},
		{name: "engine on another machine", o: runOpts{engineLocal: "no"}, answers: map[string]string{choicePrompt: "rocm"}, libs: "cuda", backend: "rocm", source: "user"},
		{name: "started by compare", o: runOpts{yes: true, launchedPID: 1 << 30}, libs: "cuda", backend: "cuda", source: "libs", looked: true},
	} {
		t.Run(c.name, func(t *testing.T) {
			if c.doc == "" {
				c.doc = noBackend
			}
			if c.answers == nil {
				c.answers = map[string]string{}
			}
			if _, ok := c.answers[lookPrompt]; !ok {
				c.answers[lookPrompt] = ""
			}
			s := newSession(t, c.libs, c.answers)
			o := c.o
			o.endpoint, o.profile, o.out = withBenchinfoEnv(t, c.doc), "quick", filepath.Join(t.TempDir(), "run.json")
			if err := runBenchmark(context.Background(), s, s, o); err != nil {
				t.Fatalf("%v\n%s", err, s.output())
			}
			out := s.output()
			if looked := len(s.lookedUp) > 0; looked != c.looked {
				t.Errorf("looked at %v, want %v", s.lookedUp, c.looked)
			}
			if n := s.before[lookPrompt]; n != 0 {
				t.Errorf("%d lookups before the answer", n)
			}
			if asked := strings.Contains(out, lookPrompt); asked != c.asked {
				t.Errorf("asked = %v, want %v\n%s", asked, c.asked, out)
			}
			if n := strings.Count(out, lookPrompt) + strings.Count(out, "May it do that?"); n > 1 {
				t.Errorf("%d questions about the same permission", n)
			}
			start, _, found := strings.Cut(out, "[P0 detect] start")
			if !found || !strings.Contains(start, c.says) {
				t.Errorf("not said before the test: %q\n%s", c.says, out)
			}
			run := readRun(t, o.out)
			if run.Engine.Backend != c.backend || run.Engine.BackendSource != c.source {
				t.Errorf("backend %q (%q), want %q (%q)", run.Engine.Backend, run.Engine.BackendSource, c.backend, c.source)
			}
			if recorded := strings.Contains(strings.Join(run.Hardware.DetectionWarnings, "\n"), "engine backend unknown"); recorded != (c.backend == "") {
				t.Errorf("recorded as unknown = %v", recorded)
			}
			// The stub phases measure nothing, so the run is not valid; the missing backend must not be a reason.
			if err := run.Validate(); err != nil && strings.Contains(err.Error(), "engine.backend") {
				t.Errorf("a run without a backend cannot be uploaded: %v", err)
			}
		})
	}
}

// With no terminal nobody can say yes, whatever a pipe contains.
func TestNoTerminalNoLookup(t *testing.T) {
	r, pw, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	io.WriteString(pw, strings.Repeat("y\n", 30))
	pw.Close()
	null, err := os.Open(os.DevNull)
	if err != nil {
		t.Fatal(err)
	}
	defer null.Close()
	for name, stdin := range map[string]*os.File{"pipe": r, "null device": null} {
		if canAnswer(stdin) {
			t.Errorf("%s: taken for a terminal", name)
		}
		s := newSession(t, "cuda", nil)
		o := runOpts{endpoint: withBenchinfoEnv(t, strings.Replace(testBenchinfoDoc, `"backend": "rocm",`, "", 1)), profile: "quick", out: filepath.Join(t.TempDir(), "run.json")}
		if err := runBenchmark(context.Background(), stdin, s, o); err != nil {
			t.Fatalf("%s: %v\n%s", name, err, s.output())
		}
		out := s.output()
		if len(s.lookedUp) != 0 || strings.Contains(out, lookPrompt) || strings.Contains(out, choicePrompt) {
			t.Errorf("%s: looked at %v\n%s", name, s.lookedUp, out)
		}
		if n := strings.Count(out, "add --inspect-process"); n != 1 {
			t.Errorf("%s: the flags are named %d times\n%s", name, n, out)
		}
	}
}

func TestPelicanBackendQuestion(t *testing.T) {
	for _, c := range []struct {
		name            string
		answers         map[string]string
		o               pelicanOpts
		backend, source string
		looked, asked   bool
		says            string
	}{
		{name: "yes", answers: map[string]string{lookPrompt: "y"}, o: pelicanOpts{upload: true}, backend: "cuda", source: "libs", looked: true, asked: true},
		{name: "no, then named", answers: map[string]string{lookPrompt: "n", choicePrompt: "cpu"}, o: pelicanOpts{upload: true}, backend: "cpu", source: "user", asked: true},
		{name: "no, then skipped", answers: map[string]string{lookPrompt: "n"}, o: pelicanOpts{upload: true}, asked: true, says: "shown without one"},
		{name: "no upload, no need", answers: map[string]string{lookPrompt: ""}},
		{name: "no terminal", answers: map[string]string{lookPrompt: "y"}, o: pelicanOpts{upload: true, noTerminal: true}, says: "add --inspect-process"},
		{name: "flag", answers: map[string]string{lookPrompt: ""}, o: pelicanOpts{inspectProcess: true}, backend: "cuda", source: "libs", looked: true},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := newSession(t, "cuda", c.answers)
			o := c.o
			o.endpoint, o.out, o.timeout, o.maxTokens, o.server = withBenchinfoEnv(t, "{}"), filepath.Join(t.TempDir(), "pelican.json"), time.Minute, 64, "http://127.0.0.1:1"
			_ = runPelican(context.Background(), bufio.NewReader(s), s, o) // the upload is refused or declined
			b, err := os.ReadFile(o.out)
			if err != nil {
				t.Fatalf("%v\n%s", err, s.output())
			}
			var r pelicanReport
			if err := json.Unmarshal(b, &r); err != nil {
				t.Fatal(err)
			}
			if r.Engine.Backend != c.backend || r.Engine.BackendSource != c.source {
				t.Errorf("backend %q (%q), want %q (%q)", r.Engine.Backend, r.Engine.BackendSource, c.backend, c.source)
			}
			out := s.output()
			if len(s.lookedUp) > 0 != c.looked || s.before[lookPrompt] != 0 || strings.Contains(out, lookPrompt) != c.asked || !strings.Contains(out, c.says) {
				t.Errorf("looked at %v, %d before the answer\n%s", s.lookedUp, s.before[lookPrompt], out)
			}
		})
	}
}

// The tests above watch two functions. This one makes sure that nothing goes around them.
func TestLookupsGoThroughThePermission(t *testing.T) {
	files, err := filepath.Glob("*.go")
	if err != nil || len(files) == 0 {
		t.Fatal(err)
	}
	direct := regexp.MustCompile(`procinfo\.(ForEndpoint|BackendFromLibs)\b`)
	for _, f := range files {
		if f == "backend_question.go" || strings.HasSuffix(f, "_test.go") {
			continue
		}
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if m := direct.Find(b); m != nil {
			t.Errorf("%s calls %s directly", f, m)
		}
	}
}

// limitedOutput ends a command that keeps printing: a question in a loop would fill the memory.
type limitedOutput struct{ session }

type tooMuchOutput struct{}

func (l *limitedOutput) Write(p []byte) (int, error) {
	if len(l.output()) > 1<<20 {
		panic(tooMuchOutput{})
	}
	return l.session.Write(p)
}

type endlessAnswer string

func (a endlessAnswer) Read(p []byte) (int, error) { return copy(p, a+"\n"), nil }

// A closed terminal, or a program that keeps sending nonsense, must not keep the client asking.
func TestQuestionsEnd(t *testing.T) {
	noBackend := strings.Replace(testBenchinfoDoc, `"backend": "rocm",`, "", 1)
	for name, stdin := range map[string]func() io.Reader{
		"closed":              func() io.Reader { return strings.NewReader("") },
		"closed after a line": func() io.Reader { return strings.NewReader("n\nn\nnonsense") },
		"wrong for ever":      func() io.Reader { return endlessAnswer("?") },
	} {
		for command, f := range map[string]func(io.Reader, io.Writer) error{
			"run": func(in io.Reader, w io.Writer) error {
				return runBenchmark(context.Background(), in, w, runOpts{endpoint: withBenchinfoEnv(t, noBackend), profile: "full",
					engineRepo: "not a url", out: filepath.Join(t.TempDir(), "run.json")})
			},
			"pelican": func(in io.Reader, w io.Writer) error {
				return runPelican(context.Background(), bufio.NewReader(in), w, pelicanOpts{endpoint: withBenchinfoEnv(t, "{}"), upload: true,
					server: "http://127.0.0.1:1", timeout: time.Minute, maxTokens: 64, out: filepath.Join(t.TempDir(), "pelican.json")})
			},
			"source": func(in io.Reader, w io.Writer) error {
				run := &schema.Run{}
				askSource(bufio.NewReader(in), w, run, runOpts{engineRepo: "not a url"}, procinfo.Git{})
				if run.Engine.SourceURL != "" {
					t.Errorf("%s: recorded %q", name, run.Engine.SourceURL)
				}
				return nil
			},
		} {
			s := newSession(t, "cuda", map[string]string{})
			out, done := &limitedOutput{}, make(chan bool, 1)
			go func() {
				defer func() { done <- recover() == nil }()
				_ = f(stdin(), out)
			}()
			select {
			case ok := <-done:
				if !ok {
					t.Errorf("%s, input %s: it keeps asking", command, name)
				}
			case <-time.After(20 * time.Second):
				t.Fatalf("%s, input %s: still running", command, name)
			}
			if len(s.lookedUp) != 0 {
				t.Errorf("%s, input %s: looked at %v without a yes", command, name, s.lookedUp)
			}
		}
	}
}

// The end of the input is never a permission.
func TestEndOfInputIsANo(t *testing.T) {
	in := func() *bufio.Reader { return bufio.NewReader(strings.NewReader("")) }
	o := runOpts{profile: "full", endpoint: "http://127.0.0.1:1"}
	for name, yes := range map[string]bool{
		"look at the process": mayInspect(in(), io.Discard, o, inspectQuestion),
		"model code":          allowModelCode(in(), io.Discard, o),
		"upload":              confirmUpload(in(), io.Discard, "", false),
		"confirm":             confirm(in(), io.Discard, "?"),
	} {
		if yes {
			t.Errorf("%s: the end of the input counts as a yes", name)
		}
	}
}

// A fork that answers with the name of its original is recorded under its own name when its repository is known.
func TestAskSourceNamesTheFork(t *testing.T) {
	for repo, want := range map[string]string{"https://github.com/dunkman/Basalt-Ampere": "basalt-ampere", "https://github.com/someone/basalt": "basalt", "": "basalt"} {
		run := &schema.Run{Engine: schema.EngineInfo{Name: "basalt"}}
		askSource(bufio.NewReader(strings.NewReader("")), io.Discard, run, runOpts{yes: true, engineRepo: repo}, procinfo.Git{})
		if run.Engine.Name != want {
			t.Errorf("repository %q: engine %q, want %q", repo, run.Engine.Name, want)
		}
	}
}
