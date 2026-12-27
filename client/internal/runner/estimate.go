package runner

import (
	"context"
	"fmt"
	"math"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/schema"
)

// Time estimates (BENCHMARK_SPEC §10). Every prediction comes from rates this run measured in P3 or later; until
// both prefill and decode have been measured there is no estimate.

// LongDepth is the predicted length of the depth sweep from which the client warns about it.
const LongDepth = 10 * time.Minute

// uploadMargin is what is left between the end of a run and the expiry of its upload challenge: questions after the
// run, the preview and the upload itself.
const uploadMargin = 10 * time.Minute

// Load is a group of similar requests a phase is going to send.
type Load struct {
	Prompt, Gen int // tokens of one request; Gen is the expected reply, not the limit
	N           int
	Parallel    int // requests in flight at once; 0 = 1
}

// PhaseEstimate is the predicted length of a phase.
type PhaseEstimate struct {
	Time time.Duration
	// OwnTime: the phase does not count against the profile's cap (depth sweep, task suites).
	OwnTime bool
	// Scheduled: Time already leaves out what the phase's budget has no room for, and the rest runs to its end.
	Scheduled bool
	// Excludes names work of the phase whose length is not known yet.
	Excludes string
}

// Estimator is implemented by phases that can predict their length before they start. ok is false while a rate it
// needs has not been measured. A phase without it counts as unknown work of no length.
type Estimator interface {
	Estimate(e *Env) (est PhaseEstimate, ok bool)
}

// LoadTime predicts how long a load takes at the measured speeds. Prefill is taken as serial; decode of c parallel
// streams as c^0.7 times slower than one, the concurrency phase's model.
func (p *Planner) LoadTime(l Load) time.Duration {
	c := float64(max(1, min(l.Parallel, l.N)))
	one := p.ReqCost(l.Prompt, 0).Seconds()
	dec := float64(l.Gen) / p.TGRate(l.Prompt) * pow07(c) / c
	return time.Duration(float64(l.N) * (one + dec) * float64(time.Second))
}

// LoadTime predicts how long a load takes. A speed that the speed tests did not measure, because they were too slow for the time budget, is taken
// from the trial questions. known is false when it is not known from there either; the time is then a guess.
func (e *Env) LoadTime(l Load) (d time.Duration, known bool) {
	p := *e.Planner
	if t := e.Trial; t != nil {
		if !p.ppSeen {
			p.ObservePP(0, t.PP)
		}
		if !p.tgSeen {
			p.ObserveTG(0, t.TG)
		}
	}
	return p.LoadTime(l), p.Measured()
}

// OneOf turns the decode speed of one of c requests at once into that of a request alone, by the model of LoadTime.
func OneOf(c int, rate float64) float64 { return rate * pow07(float64(c)) }

// RetryAllowance is the room that a chat request gets on its second try, after the model spent the whole limit on thinking.
const RetryAllowance = 1024

// ChatCost predicts one chat request with thinking off. reply is the usual length of the answer. A model that thinks all the same writes its
// thinking first, and when that takes the whole limit, the request is sent again with more room.
func (e *Env) ChatCost(prompt, reply, limit int) time.Duration {
	if e.Trial == nil || e.Trial.Thinking <= 0 {
		return e.Planner.ReqCost(prompt, reply)
	}
	need := e.Trial.Thinking + reply
	if e.Trial.Thinking < limit {
		return e.Planner.ReqCost(prompt, min(need, limit))
	}
	return e.Planner.ReqCost(prompt, limit) + e.Planner.ReqCost(prompt, min(need, limit+RetryAllowance))
}

// Measured reports whether P3 has measured both a prefill and a decode rate.
func (p *Planner) Measured() bool { return p.ppSeen && p.tgSeen }

// Meter predicts the rest of a phase made of similar steps: from the estimate at first, then from the pace of the
// steps that finished.
type Meter struct {
	clk         Clock
	start       time.Time
	total, done int
	settle      int // steps to finish before their pace is trusted
	est         time.Duration
}

// Meter starts a meter for `total` steps, `parallel` at a time, and makes it the current phase's time left. The
// caller serialises Step with its Emit calls.
func (e *Env) Meter(total int, est time.Duration, parallel int) *Meter {
	clk := e.Clock
	if clk == nil {
		clk = RealClock
	}
	m := &Meter{clk: clk, start: clk.Now(), total: total, est: est, settle: max(3, 2*parallel)}
	e.SetLeft(m.Left)
	return m
}

// Step records that `done` steps have finished.
func (m *Meter) Step(done int) { m.done = done }

// Left is the predicted time of the remaining steps.
func (m *Meter) Left() time.Duration {
	if m.total <= 0 || m.done >= m.total {
		return 0
	}
	rest := float64(m.total - m.done)
	if m.done >= m.settle {
		return time.Duration(float64(m.clk.Now().Sub(m.start)) / float64(m.done) * rest)
	}
	return time.Duration(float64(m.est) * rest / float64(m.total))
}

// SetLeft tells the runner how to predict the rest of the current phase; a negative time means unknown.
func (e *Env) SetLeft(f func() time.Duration) { e.left = f }

// itemsLeft makes the predicted time of the items not yet passed to started (and of the current one) the phase's
// time left.
func (e *Env) itemsLeft(items []Item) (started func(it Item)) {
	past := map[string]bool{}
	current := ""
	e.SetLeft(func() time.Duration {
		var d time.Duration
		for _, it := range items {
			if !past[it.ID] {
				d += e.itemTime(it)
			}
		}
		return d
	})
	return func(it Item) {
		if current != "" {
			past[current] = true
		}
		current = it.ID
	}
}

// thinksAnyway: the trial showed that the model thinks although the request says no.
func (e *Env) thinksAnyway() bool { return e.Trial != nil && e.Trial.Thinking > 0 }

// withRoom leaves out the optional items that the planner will skip, because the thinking in the items before them uses up the phase's budget.
func (e *Env) withRoom(items []Item) (out []Item) {
	if !e.thinksAnyway() {
		return items
	}
	room := e.Planner.budgetOf(P5)
	for _, it := range items {
		if !it.Required && time.Duration(minReps(it))*e.Planner.RepCost(it) > room {
			continue
		}
		out = append(out, it)
		room -= e.itemTime(it)
	}
	return out
}

// itemTime is the predicted time of an item, for the time left. The planner's own cost stays as it is: it decides what is run.
func (e *Env) itemTime(it Item) time.Duration {
	per := e.Planner.RepCost(it)
	if it.Expect != nil {
		per = it.Expect()
	}
	return time.Duration(max(1, it.Reps)) * per
}

// phaseTime is one line of a time breakdown.
type phaseTime struct {
	id  string
	est PhaseEstimate
}

// laterTimes predicts the phases after the current one. Phases that count against the profile's cap share what is
// left of it after `used`. ok is false when one of them cannot be predicted yet.
func (e *Env) laterTimes(used time.Duration) (out []phaseTime, ok bool) {
	room := max(0, e.Planner.HardRemaining()-used)
	for _, ph := range e.later {
		est, isEst := ph.(Estimator)
		if !isEst {
			continue
		}
		pe, known := est.Estimate(e)
		if !known {
			return nil, false
		}
		if !pe.OwnTime {
			if !pe.Scheduled {
				pe.Time = min(pe.Time, e.Planner.phaseLimit(ph.ID()))
			}
			pe.Time = min(pe.Time, room)
			room -= pe.Time
		}
		out = append(out, phaseTime{ph.ID(), pe})
	}
	return out, true
}

// phaseLimit is the most time the planner grants a budgeted phase (Plan lets required work use twice the budget).
// The fidelity phase is bounded by the cap alone.
func (p *Planner) phaseLimit(id string) time.Duration {
	if b := p.budgets[id]; b > 0 && id != P6 {
		return 2 * b
	}
	return math.MaxInt64
}

// ownTime reports whether the current phase does not count against the profile's cap.
func (e *Env) ownTime() bool {
	return e.phase == P3b || e.phase == P3c || e.phase == P7b || untimed(e.phase)
}

// budgetOf is the budget of a phase that runs now or later, with what the phases before it have left over so far.
func (p *Planner) budgetOf(id string) time.Duration {
	if p.cur == id {
		return p.curBudget
	}
	return p.budgets[id] + max(0, p.Remaining())
}

// TimeLeft predicts the rest of the run. ok is false until the speeds it needs are measured.
func (e *Env) TimeLeft() (left time.Duration, ok bool) {
	if e.Planner == nil || !e.Planner.Measured() {
		return 0, false
	}
	if e.left != nil {
		if left = e.left(); left < 0 {
			return 0, false
		}
		if !e.ownTime() {
			left = min(left, max(0, e.Planner.cap()-e.Planner.Elapsed())) // no new request starts after the cap
		}
	}
	used := left
	if e.ownTime() {
		used = 0
	}
	later, ok := e.laterTimes(used)
	if !ok {
		return 0, false
	}
	for _, p := range later {
		left += p.est.Time
	}
	return left, true
}

// prepareLater lets the later phases try out what their estimates need. It counts for those phases, not for the one that just ended, and
// runs on its own time.
func (e *Env) prepareLater(ctx context.Context) {
	ended := e.phase
	for _, ph := range e.later {
		p, ok := ph.(Preparer)
		if !ok || ctx.Err() != nil {
			continue
		}
		e.phase = ph.ID()
		if e.Tele != nil {
			e.Tele.SetPhase(e.phase)
		}
		e.Planner.BeginExtra()
		p.Prepare(ctx, e)
		e.Planner.EndExtra()
	}
	e.phase = ended
}

// announceTime prints how long the rest of the run is predicted to take, once the speed tests are done, and warns
// early about a long depth sweep and about the upload deadline.
func (e *Env) announceTime() {
	left, ok := e.TimeLeft()
	if !ok {
		e.Emit("note", "time", "time left is not known: a speed it needs could not be measured", 0, 0)
		return
	}
	times, _ := e.laterTimes(0)
	var parts, excl []string
	var beforeDepth, depth time.Duration
	inDepth := false
	for _, p := range times {
		if p.id == P3b {
			inDepth, depth = true, p.est.Time
		} else if !inDepth {
			beforeDepth += p.est.Time
		}
		if p.est.Time > 0 {
			parts = append(parts, phaseNames[p.id]+" "+Approx(p.est.Time))
		}
		if p.est.Excludes != "" {
			excl = append(excl, p.est.Excludes)
		}
	}
	msg := "time left: about " + Approx(left)
	if len(parts) > 0 {
		msg += " (" + strings.Join(parts, ", ") + ")"
	}
	if len(excl) > 0 {
		msg += "; not counted: " + strings.Join(excl, ", ")
	}
	e.Emit("note", "time", msg, 0, 0)

	if inDepth {
		o := e.depthOutlook(beforeDepth)
		e.warnLongDepth(o)
		if o.cut < len(o.items) {
			e.Emit("warn", "time", o.deadlineText(e), 0, 0)
		}
	}
	if end := e.now().Add(left); !e.UploadBy.IsZero() && end.After(e.UploadBy.Add(-uploadMargin)) {
		e.Emit("warn", "time", fmt.Sprintf("the run is predicted to end around %s, too late for the server's upload deadline at %s even with fewer depth tests (%s); it would upload as unchallenged",
			end.Local().Format("15:04"), e.UploadBy.Local().Format("15:04"), Approx(depth)), 0, 0)
	}
}

func (e *Env) now() time.Time {
	if e.Clock == nil {
		return time.Now()
	}
	return e.Clock.Now()
}

// Approx formats a predicted duration without false precision.
func Approx(d time.Duration) string {
	switch {
	case d < 90*time.Second:
		return fmt.Sprintf("%d s", max(1, int(math.Round(d.Seconds()))))
	case d < 90*time.Minute:
		return fmt.Sprintf("%d min", int(math.Round(d.Minutes())))
	}
	m := int(math.Round(d.Minutes()))
	return fmt.Sprintf("%d h %d min", m/60, m%60)
}

// ---------- depth ----------

// depthOutlook is the depth sweep as predicted now.
type depthOutlook struct {
	items []Item
	times []time.Duration // per item, all repetitions
	cut   int             // the first item that would end after the upload deadline; len(items) = none
	known bool
}

func (o depthOutlook) total() time.Duration {
	var d time.Duration
	for _, t := range o.times[:o.cut] {
		d += t
	}
	return d
}

// depthOutlook predicts the runnable depths when the sweep starts `before` from now.
func (e *Env) depthOutlook(before time.Duration) depthOutlook {
	items, _ := e.planDepth()
	o := depthOutlook{items: items, known: true, cut: len(items)}
	pace := e.measuredPace()
	at := e.now().Add(before)
	for i, it := range items {
		t, ok := pace.request(it.PromptTokens, it.GenTokens)
		if !ok {
			return depthOutlook{items: items, times: make([]time.Duration, len(items)), cut: len(items)}
		}
		t *= time.Duration(max(1, it.Reps))
		o.times = append(o.times, t)
		at = at.Add(t)
		if o.cut == len(items) && e.pastDeadline(at) {
			o.cut = i
		}
	}
	return o
}

// pastDeadline reports whether depth tests that end at t leave too little time for the later phases and the upload.
func (e *Env) pastDeadline(t time.Time) bool {
	if e.UploadBy.IsZero() {
		return false
	}
	var after time.Duration
	seen := e.phase == P3b
	for _, ph := range e.later {
		if est, ok := ph.(Estimator); ok && seen {
			if pe, known := est.Estimate(e); known {
				after += min(pe.Time, e.Planner.phaseLimit(ph.ID()))
			}
		}
		seen = seen || ph.ID() == P3b
	}
	return t.Add(after + uploadMargin).After(e.UploadBy)
}

func (o depthOutlook) deadlineText(e *Env) string {
	by := e.UploadBy.Local().Format("15:04")
	if o.cut == 0 {
		return "no depth test is predicted to finish before the upload deadline at " + by + "; they will be skipped"
	}
	return fmt.Sprintf("depth tests will stop after %s: %s is predicted to end too late for the upload deadline at %s",
		depthLabel(o.items[o.cut-1].Depth), depthLabel(o.items[o.cut].Depth), by)
}

// text lists the predicted time of each depth.
func (o depthOutlook) text() string {
	var parts []string
	for i, it := range o.items[:o.cut] {
		s := depthLabel(it.Depth) + " " + Approx(o.times[i])
		if it.Reps > 1 {
			s += fmt.Sprintf(" (%d runs)", it.Reps)
		}
		parts = append(parts, s)
	}
	return strings.Join(parts, ", ") + "; total about " + Approx(o.total())
}

// warnLongDepth says in plain words that the depth sweep will take long and how to limit it.
func (e *Env) warnLongDepth(o depthOutlook) {
	total := o.total()
	if !o.known || o.cut == 0 || total < LongDepth {
		return
	}
	msg := fmt.Sprintf("the depth tests (long prompts, up to %s) will take about %s on this machine, longer if it slows down with length. "+
		"To end only the depth tests, press Ctrl-C once while they run: finished depths are kept and the run goes on.",
		depthLabel(o.items[o.cut-1].Depth), Approx(total))
	var sum time.Duration
	best := 0
	for i, t := range o.times[:o.cut] {
		if i > 0 && sum+t > LongDepth {
			break
		}
		sum, best = sum+t, i
	}
	if best < o.cut-1 {
		msg += fmt.Sprintf(" To limit them next time: --max-context %d (about %s).", o.items[best].Depth, Approx(sum))
	}
	e.Emit("warn", "depth", msg, 0, 0)
}

// Estimate implements Estimator.
func (DepthPhase) Estimate(e *Env) (PhaseEstimate, bool) {
	// Only the sweep's own length: the deadline check needs the later phases and would recurse.
	items, _ := e.planDepth()
	pace := e.measuredPace()
	var d time.Duration
	for _, it := range items {
		t, ok := pace.request(it.PromptTokens, it.GenTokens)
		if !ok {
			return PhaseEstimate{}, false
		}
		d += time.Duration(max(1, it.Reps)) * t
	}
	return PhaseEstimate{Time: d, OwnTime: true}, true
}

// Estimate implements Estimator.
func (ScenarioPhase) Estimate(e *Env) (PhaseEstimate, bool) {
	var d time.Duration
	runnable, _ := scenarioSplit(e)
	runnable = e.withRoom(runnable)
	for _, it := range runnable {
		d += e.itemTime(it)
	}
	return PhaseEstimate{Time: d, Scheduled: e.thinksAnyway()}, true
}

// Estimate implements Estimator.
func (ConcPhase) Estimate(e *Env) (PhaseEstimate, bool) {
	var d time.Duration
	for _, it := range e.concItems() {
		if (e.Slots > 0 && it.Conc > e.Slots) || (e.MaxConcurrency > 0 && it.Conc > e.MaxConcurrency) {
			continue
		}
		d += e.concCost(it.Conc)
	}
	return PhaseEstimate{Time: d}, true
}

// ---------- ending the sweep by hand ----------

// DepthSwitch lets the command layer end the depth sweep, and only that, while it runs (the first Ctrl-C).
type DepthSwitch struct {
	mu     sync.Mutex
	cancel context.CancelCauseFunc
}

// Stop ends the sweep. It returns false when no sweep is running, or it was already told to stop.
func (s *DepthSwitch) Stop() bool {
	if s == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cancel == nil {
		return false
	}
	s.cancel(errUserStopped)
	s.cancel = nil
	return true
}

func (s *DepthSwitch) begin(ctx context.Context) (context.Context, func()) {
	ctx, cancel := context.WithCancelCause(ctx)
	if s == nil {
		return ctx, func() { cancel(nil) }
	}
	s.mu.Lock()
	s.cancel = cancel
	s.mu.Unlock()
	return ctx, func() {
		s.mu.Lock()
		s.cancel = nil
		s.mu.Unlock()
		cancel(nil)
	}
}

// measuredPace collects the prefill and decode times this run has measured, shortest prompt first.
func (e *Env) measuredPace() *prefillPace {
	p := &prefillPace{}
	for _, test := range []string{"pp512", "pp2048", "pp@d", "tg128"} {
		for _, pr := range e.Run.Perf {
			deep := strings.Contains(pr.Test, "@")
			switch {
			case test == "tg128" && (pr.Test == test || strings.HasPrefix(pr.Test, "tg128@d")):
				p.addDecode(pr)
			case pr.Test == test, test == "pp@d" && deep && strings.HasPrefix(pr.Test, test):
				p.add(pr)
			}
		}
	}
	return p
}

// decodePoint is the time per generated token after a prompt.
type decodePoint struct {
	tokens int
	per    float64
}

func (p *prefillPace) addDecode(pr schema.PerfResult) {
	if pr.Skipped != nil || pr.TG == nil || pr.TG.Median <= 0 {
		return
	}
	if n := len(p.dec); n > 0 && pr.PromptTokens <= p.dec[n-1].tokens {
		return
	}
	p.dec = append(p.dec, decodePoint{pr.PromptTokens, 1 / pr.TG.Median})
}

// request predicts one request of `prompt` tokens that generates `gen`. ok is false until both a prefill and a
// decode time have been measured.
func (p *prefillPace) request(prompt, gen int) (time.Duration, bool) {
	pre := p.predict(prompt)
	k := len(p.dec)
	if pre <= 0 || k == 0 {
		return 0, false
	}
	last := p.dec[k-1]
	per := last.per
	if k > 1 { // continue a slowdown with length, never a speed-up
		a := p.dec[k-2]
		if slope := (last.per - a.per) / float64(last.tokens-a.tokens); slope > 0 && prompt > last.tokens {
			per += slope * float64(prompt-last.tokens)
		}
	}
	return pre + time.Duration(float64(gen)*per*float64(time.Second)), true
}
