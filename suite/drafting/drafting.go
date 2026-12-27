// Package drafting decides whether a run used speculative decoding (BENCHMARK_SPEC §6.7). Drafted speed follows how
// predictable the text is, so such a run is never pooled with plain ones and always carries a label. The client and the
// server both ask this package, so one run gets one answer everywhere.
package drafting

import (
	"log/slog"
	"strings"
	"sync"

	"github.com/inferometer/inferometer/data"
	"github.com/inferometer/inferometer/data/flags"
	"github.com/inferometer/inferometer/schema"
)

// Evidence is all that is known about drafting in one run.
type Evidence struct {
	Engine  string
	Command string // launch command as recorded
	// Flags and Extra are the normalized settings of the run. They count only without a command.
	Flags, Extra map[string]any
	// Recorded is the run's own spec_decoding. Clients before the drafting field knew more than they wrote down, so a
	// recorded true always stands. A recorded false only means that they saw nothing.
	Recorded bool
	Reported *bool               // what the engine's API or /benchinfo says
	Counts   *schema.DraftCounts // draft counts over all replies that had them
	// NoneDrafted: the run is over, and the engine counted no draft in any of its many long replies (OfRun).
	NoneDrafted bool
}

// Answer is the state, what settled it, and the detail: the setting for "command".
type Answer struct {
	State, By, Detail string
}

// On reports whether the run counts as drafting.
func (a Answer) On() bool { return a.State == schema.DraftingOn }

var specs = sync.OnceValue(func() map[string]flags.EngineFlagSpec {
	out := map[string]flags.EngineFlagSpec{}
	cat, err := data.Load()
	if err != nil {
		slog.Error("drafting: engine catalog", "err", err)
		return out
	}
	for i := range cat.Engines {
		out[cat.Engines[i].Engine] = flags.SpecFromEngine(&cat.Engines[i])
	}
	return out
})

// Decide applies the rule. Stronger evidence goes first: tokens that were drafted, then what the engine says about itself,
// then its launch command. An engine that says nothing is "unknown", not "off".
func Decide(e Evidence) Answer {
	var on, known bool
	var why string
	spec := specs()[e.Engine] // empty for an engine that is not in the catalog
	if strings.TrimSpace(e.Command) != "" {
		on, known, why = flags.Drafting(e.Command, spec)
	} else if on, known, why = flags.DraftingSettings(e.Flags, e.Extra, spec); !on && why == "" {
		known = false // without a command, a missing drafting setting proves nothing
	}
	switch {
	case e.Counts != nil && e.Counts.Offered > 0:
		return Answer{schema.DraftingOn, schema.DraftingByCounts, ""}
	case e.Reported != nil && *e.Reported:
		return Answer{schema.DraftingOn, schema.DraftingByEngine, ""}
	case e.NoneDrafted: // also when the command allows drafts or an earlier client believed it
		return Answer{schema.DraftingOff, schema.DraftingByCounts, ""}
	case on && (e.Reported == nil || e.Recorded):
		return Answer{schema.DraftingOn, schema.DraftingByCommand, why}
	case e.Recorded:
		return Answer{schema.DraftingOn, schema.DraftingByEngine, ""}
	case e.Reported != nil: // it says no, also when the command asked for it: the drafter was not loaded
		return Answer{schema.DraftingOff, schema.DraftingByEngine, ""}
	case e.Counts != nil:
		return Answer{schema.DraftingOff, schema.DraftingByCounts, ""}
	case known:
		return Answer{schema.DraftingOff, schema.DraftingByCommand, why}
	}
	return Answer{State: schema.DraftingUnknown}
}

// OfEngine collects the evidence of a run document.
func OfEngine(e *schema.EngineInfo) Evidence {
	ev := Evidence{Engine: e.Name, Command: e.LaunchCmdRaw, Flags: e.Flags, Extra: e.FlagsExtra, Recorded: e.SpecDecoding}
	if e.Drafting != nil {
		ev.Reported, ev.Counts = e.Drafting.Reported, e.Drafting.Counts
	}
	return ev
}

// minCounted is how many long replies must have a draft count of zero before a finished run counts as not drafting. The long
// tasks of suite 2 have 38 replies; a run that lost some of them still has enough.
const minCounted = 20

// OfRun is OfEngine for a finished run. It also sees whether the engine counted its drafts in the long replies and never
// drafted: some engines need a drafting setting in their command to load a model, and then draft nothing.
func OfRun(r *schema.Run) Evidence {
	ev := OfEngine(&r.Engine)
	if !r.Complete || r.LongTasks == nil || ev.Counts == nil || ev.Counts.Offered > 0 {
		return ev
	}
	n := 0
	for _, t := range r.LongTasks.Tasks {
		for _, x := range t.Rounds {
			if x.Timing == nil || x.Timing.Draft == nil {
				continue
			}
			if x.Timing.Draft.Offered > 0 {
				return ev
			}
			n++
		}
	}
	ev.NoneDrafted = n >= minCounted
	return ev
}

// Settle writes the answer into an engine record, from the evidence in it. Call it again when the evidence or the engine's
// name changes.
func Settle(e *schema.EngineInfo) {
	if e.Drafting == nil {
		e.Drafting = &schema.Drafting{}
	}
	settle(e, OfEngine(e))
}

// SettleRun is Settle for a finished run.
func SettleRun(r *schema.Run) {
	if r.Engine.Drafting == nil {
		r.Engine.Drafting = &schema.Drafting{}
	}
	settle(&r.Engine, OfRun(r))
}

func settle(e *schema.EngineInfo, ev Evidence) {
	ev.Recorded = false // that is what this writes; the evidence is all in e.Drafting
	a := Decide(ev)
	e.Drafting.State, e.Drafting.By, e.SpecDecoding = a.State, a.By, a.On()
	if a.On() {
		e.Drafting.Suspected = nil
	}
}
