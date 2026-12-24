package main

import (
	"fmt"
	"io"
	"log"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/runner"
)

// plainEvery is how often a run without a terminal says that a long step is still working.
const plainEvery = 2 * time.Minute

// progress prints the run's events and the time left. On a terminal the time left is a live last line; otherwise a
// plain line appears when nothing was printed for plainEvery. It never waits for input.
type progress struct {
	mu   sync.Mutex
	w    io.Writer
	live bool // w is a terminal
	now  func() time.Time

	shown   int       // characters of the live line on screen
	printed time.Time // last full line
	ev      runner.Event
	at      time.Time // when ev arrived
	step    runner.Event
	stepAt  time.Time
	stop    chan struct{}
	oldLog  io.Writer
}

func isTerminal(w io.Writer) bool {
	f, ok := w.(*os.File)
	if !ok || os.Getenv("TERM") == "dumb" {
		return false
	}
	st, err := f.Stat()
	return err == nil && st.Mode()&os.ModeCharDevice != 0
}

func newProgress(w io.Writer) *progress {
	return &progress{w: w, live: isTerminal(w), now: time.Now, printed: time.Now()}
}

// start begins the periodic updates; close ends them.
func (p *progress) start() {
	p.stop = make(chan struct{})
	if p.live { // log lines must not land in the middle of the live line
		p.oldLog = log.Writer()
		log.SetOutput(p)
	}
	every := time.Second
	if !p.live {
		every = 10 * time.Second
	}
	t := time.NewTicker(every)
	go func() {
		defer t.Stop()
		for {
			select {
			case <-p.stop:
				return
			case <-t.C:
				p.tick()
			}
		}
	}()
}

func (p *progress) close() {
	close(p.stop)
	if p.oldLog != nil {
		log.SetOutput(p.oldLog)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.clear()
	p.ev, p.step = runner.Event{}, runner.Event{}
}

// Write prints other output (log lines) above the live line.
func (p *progress) Write(b []byte) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.clear()
	return p.w.Write(b)
}

func (p *progress) clear() {
	if p.shown > 0 {
		fmt.Fprintf(p.w, "\r%s\r", strings.Repeat(" ", p.shown))
		p.shown = 0
	}
}

func (p *progress) line(format string, a ...any) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.println(fmt.Sprintf(format, a...))
}

func (p *progress) println(s string) {
	p.clear()
	fmt.Fprintln(p.w, s)
	p.printed = p.now()
}

func (p *progress) event(e runner.Event) {
	p.mu.Lock()
	defer p.mu.Unlock()
	now := p.now()
	p.ev, p.at = e, now
	switch {
	case e.Step > 0:
		p.step, p.stepAt = e, now
	case e.Kind == "item" || e.Kind == "start" || e.Kind == "end":
		p.step = runner.Event{}
	}
	left := ""
	if e.LeftKnown {
		left = ", about " + runner.Approx(e.Left) + " left"
	}
	switch e.Kind {
	case "start":
		if left == "" {
			left = ", time left not known yet"
		}
		p.println(fmt.Sprintf("[%s %s] start  (elapsed %s%s)", e.Phase, e.Name, fmtDur(e.Elapsed), left))
	case "item":
		p.println(fmt.Sprintf("[%s %s] %d/%d %s  (elapsed %s%s)", e.Phase, e.Name, e.Done, e.Total, e.Msg, fmtDur(e.Elapsed), left))
	case "end":
		s := "done"
		if e.Msg != "" {
			s = "failed: " + e.Msg
		}
		p.println(fmt.Sprintf("[%s %s] %s  (elapsed %s)", e.Phase, e.Name, s, fmtDur(e.Elapsed)))
	case "note":
		p.println(e.Msg)
	case "warn":
		p.println("WARNING: " + e.Msg)
	}
}

// tick refreshes the live line, or prints a plain line after a long silence.
func (p *progress) tick() {
	p.mu.Lock()
	defer p.mu.Unlock()
	s := p.status(p.now())
	if s == "" {
		return
	}
	if !p.live {
		if p.now().Sub(p.printed) >= plainEvery {
			p.println(s)
		}
		return
	}
	if len(s) > 78 { // a wrapped line could not be overwritten
		s = s[:78]
	}
	fmt.Fprintf(p.w, "\r%s%s", s, strings.Repeat(" ", max(0, p.shown-len(s))))
	p.shown = len(s)
}

// status describes the current work and the time left, counted down since the last event.
func (p *progress) status(now time.Time) string {
	if p.ev.Kind == "" {
		return ""
	}
	since := now.Sub(p.at)
	s := fmt.Sprintf("[%s] working, %s so far", p.ev.Phase, fmtDur(p.ev.Elapsed+since))
	if p.step.Step > 0 {
		s = fmt.Sprintf("[%s %s]", p.step.Phase, p.step.Name)
		if rest := p.step.Step - now.Sub(p.stepAt); rest > 0 {
			s += " about " + runner.Approx(rest) + " for this step"
		} else {
			s += " taking longer than predicted (" + runner.Approx(p.step.Step) + ")"
		}
	}
	switch {
	case !p.ev.LeftKnown:
		return s + "; time left not known yet"
	case p.ev.Left > since:
		return s + "; run: about " + runner.Approx(p.ev.Left-since) + " left"
	}
	return s
}

// tokenCount is a flag value in tokens that also accepts 32k.
type tokenCount int

func (t *tokenCount) String() string { return strconv.Itoa(int(*t)) }
func (t *tokenCount) Type() string   { return "tokens" }
func (t *tokenCount) Set(s string) error {
	v, mult := strings.ToLower(strings.TrimSpace(s)), 1
	if strings.HasSuffix(v, "k") {
		v, mult = strings.TrimSuffix(v, "k"), 1024
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 0 || n > 1<<30/mult {
		return fmt.Errorf("invalid token count %q (use 32768 or 32k)", s)
	}
	*t = tokenCount(n * mult)
	return nil
}
