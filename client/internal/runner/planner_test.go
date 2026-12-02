package runner

import (
	"testing"
	"time"

	"github.com/inferometer/inferometer/schema"
)

func TestPlannerPauseDoesNotSpendBudget(t *testing.T) {
	clk := newSimClock()
	p := NewPlanner(clk, Profiles(schema.ProfileQuick))
	clk.AdvanceTo(clk.Now().Add(1 * time.Second))
	p.Pause()
	clk.AdvanceTo(clk.Now().Add(10 * time.Second)) // reference-pack download
	p.Resume()
	clk.AdvanceTo(clk.Now().Add(2 * time.Second))
	if got := p.Elapsed(); got != 3*time.Second {
		t.Fatalf("elapsed = %s, want 3s after a 10s paused download", got)
	}
}
