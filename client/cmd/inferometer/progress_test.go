package main

import (
	"bytes"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/client/internal/runner"
)

func TestProgressTimeLeft(t *testing.T) {
	now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	for _, live := range []bool{false, true} {
		var buf bytes.Buffer
		at := now
		p := &progress{w: &buf, live: live, now: func() time.Time { return at }, printed: at}
		p.event(runner.Event{Kind: "start", Phase: "P2", Name: "warmup"})
		p.event(runner.Event{Kind: "item", Phase: "P3b", Name: "d65536", Msg: "depth 64k, run 1 of 1: about 36 min", Done: 4, Total: 6,
			Left: 200 * time.Minute, LeftKnown: true, Step: 36 * time.Minute})
		out := buf.String()
		if !strings.Contains(out, "time left not known yet") || !strings.Contains(out, "about 3 h 20 min left") {
			t.Fatalf("live=%v: %q", live, out)
		}
		buf.Reset()
		at = at.Add(time.Minute)
		p.tick()
		if live != (buf.Len() > 0) {
			t.Fatalf("live=%v after 1 min: %q", live, buf.String())
		}
		at = at.Add(9 * time.Minute)
		p.tick()
		if out := buf.String(); !strings.Contains(out, "about 26 min for this step; run: about 3 h 10 min left") || strings.Contains(out, "\n") == live {
			t.Fatalf("live=%v after 10 min: %q", live, out)
		}
		buf.Reset()
		at = at.Add(40 * time.Minute)
		p.tick()
		if out := buf.String(); !strings.Contains(out, "taking longer than predicted (36 min)") {
			t.Fatalf("overdue: %q", out)
		}
		buf.Reset()
		p.line("done")
		if live && !strings.HasPrefix(buf.String(), "\r ") {
			t.Fatalf("the live line was not cleared: %q", buf.String())
		}
	}
}

func TestTokenCountFlag(t *testing.T) {
	for in, want := range map[string]int{"32768": 32768, "32k": 32768, "256K": 262144, "0": 0} {
		var v tokenCount
		if err := v.Set(in); err != nil || int(v) != want {
			t.Errorf("%q = %d, %v", in, v, err)
		}
	}
	for _, in := range []string{"", "k", "-1", "1.5k", "abc"} {
		if err := new(tokenCount).Set(in); err == nil {
			t.Errorf("%q accepted", in)
		}
	}
}

func TestOnInterrupt(t *testing.T) {
	got := make(chan struct{}, 2)
	stop := onInterrupt(func() { got <- struct{}{} })
	defer stop()
	self, _ := os.FindProcess(os.Getpid())
	for range 2 {
		if err := self.Signal(os.Interrupt); err != nil {
			t.Skip("cannot signal on this platform")
		}
		select {
		case <-got:
		case <-time.After(5 * time.Second):
			t.Fatal("interrupt not delivered")
		}
	}
}
