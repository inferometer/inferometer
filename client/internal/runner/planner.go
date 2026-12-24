package runner

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"time"

	"github.com/inferometer/inferometer/schema"
)

func itoa(n int) string { return strconv.Itoa(n) }

// ErrCap is returned when the hard wall-clock cap is reached; the run is partial (complete:false).
var ErrCap = errors.New("runner: hard time cap reached")

// errCapPartial means the item recorded partial reps before the cap hit (so it is not also skipped).
var errCapPartial = fmt.Errorf("%w (after partial item)", ErrCap)

// errCeiling means the safety ceiling of the depth sweep is reached.
var errCeiling = errors.New("runner: safety ceiling reached")

// ErrEngineDead is returned after repeated consecutive request failures.
var ErrEngineDead = errors.New("runner: engine failing repeatedly")

// ErrPartial is a soft phase failure: the run has usable measurements and is uploadable with complete=false.
// It is distinct from a fatal error so the upload path can continue while compare still records a failure.
var ErrPartial = errors.New("runner: one or more phases failed")

// Item is one schedulable unit of work (BENCHMARK_SPEC §10): a test with required/optional + priority.
type Item struct {
	ID    string
	Tests []string // result ids this item produces (a depth pair produces two)
	Kind  string   // "pp" | "tg" | "pair" | "conc" | "scenario"

	PromptTokens, GenTokens int
	Depth, Conc             int

	Reps, MinReps int
	Required      bool
	Priority      int           // lower runs first
	Cost          time.Duration // per-rep override; 0 = derive from pp/tg model
}

// Planner implements the budget planner of BENCHMARK_SPEC §10.
type Planner struct {
	clk     Clock
	start   time.Time
	capD    time.Duration
	budgets map[string]time.Duration

	carry     time.Duration
	cur       string
	curStart  time.Duration // Elapsed() at the phase start, so paused time never counts against a phase
	curBudget time.Duration
	// extraStart/extraEnd bound work that runs on its own time (BeginExtra); extraEnd 0 = none.
	extraStart, extraEnd time.Duration
	// tailReserve is time held back for the risky tail phases (P3b, P4) so earlier phases cannot
	// consume the whole hard cap and starve them. It is released when the tail starts.
	tailReserve time.Duration

	pp0, tg0 float64 // rate at depth 0, tokens/s
	sPP, sTG float64 // linear decay per token of depth
	overhead time.Duration

	// paused accumulates time spent on setup that must not count against the measurement budget
	// (reference-pack download/verification). pauseAt is non-zero while a pause is open.
	paused  time.Duration
	pauseAt time.Time
}

const rateFloor = 0.05

func NewPlanner(clk Clock, def ProfileDef) *Planner {
	return &Planner{
		clk: clk, start: clk.Now(), capD: def.Cap, budgets: def.Budgets,
		pp0: 100, tg0: 10, sPP: 1.0e-5, sTG: 1.5e-5, overhead: 300 * time.Millisecond,
	}
}

func (p *Planner) Elapsed() time.Duration {
	e := p.clk.Now().Sub(p.start) - p.paused
	if !p.pauseAt.IsZero() {
		e -= p.clk.Now().Sub(p.pauseAt)
	}
	if e < 0 {
		return 0
	}
	return e
}

// Pause stops the measurement clock for setup that is not part of the run's budget (for example a
// reference-pack download). Resume is idempotent and safe when no pause is open.
func (p *Planner) Pause() {
	if p.pauseAt.IsZero() {
		p.pauseAt = p.clk.Now()
	}
}

func (p *Planner) Resume() {
	if p.pauseAt.IsZero() {
		return
	}
	p.paused += p.clk.Now().Sub(p.pauseAt)
	p.pauseAt = time.Time{}
}

// ReserveTail holds d of the hard cap for the risky tail phases. It never affects the tail itself:
// the reserve is released as soon as P3b or P4 begins.
func (p *Planner) ReserveTail(d time.Duration) {
	if d > 0 && d < p.capD {
		p.tailReserve = d
	}
}

// cap is the wall-clock deadline earlier phases may use (the hard cap minus the tail reserve).
func (p *Planner) cap() time.Duration {
	if p.extraEnd > 0 {
		return p.extraEnd
	}
	if p.tailReserve > 0 && p.cur != P3b && p.cur != P4 {
		return p.capD - p.tailReserve
	}
	return p.capD
}

// BeginExtra starts work that runs on its own time: until EndExtra neither the profile's cap nor the phase budget
// applies, only ceiling, and EndExtra extends both by the time actually used, so no other phase pays for it. The
// depth sweep uses it (BENCHMARK_SPEC §10).
func (p *Planner) BeginExtra(ceiling time.Duration) {
	p.extraStart = p.Elapsed()
	p.extraEnd = p.extraStart + ceiling
}

// EndExtra ends BeginExtra; it does nothing when no extra work is open.
func (p *Planner) EndExtra() {
	if p.extraEnd == 0 {
		return
	}
	used := p.Elapsed() - p.extraStart
	p.capD += used
	p.curStart += used
	p.extraEnd = 0
}

// WorkRemaining is the time left before the current ceiling or cap.
func (p *Planner) WorkRemaining() time.Duration { return p.cap() - p.Elapsed() }

// overLimit says why work of the given cost may not start: errCeiling inside BeginExtra, ErrCap otherwise, nil
// when there is room.
func (p *Planner) overLimit(cost time.Duration) error {
	switch {
	case p.Elapsed()+cost <= p.cap():
		return nil
	case p.extraEnd > 0:
		return errCeiling
	}
	return ErrCap
}

// BeginPhase opens a phase; its budget is the nominal budget plus rollover.
func (p *Planner) BeginPhase(id string) {
	if id == P3b || id == P4 {
		p.tailReserve = 0 // the tail is running; it may use the whole cap
	}
	p.cur, p.curStart = id, p.Elapsed()
	p.curBudget = p.budgets[id] + p.carry
	p.carry = 0
}

// EndPhase rolls unused budget into the next phase.
func (p *Planner) EndPhase() {
	if left := p.Remaining(); left > 0 {
		p.carry = left
	}
}

func (p *Planner) PhaseBudget() time.Duration { return p.curBudget }
func (p *Planner) Remaining() time.Duration {
	return p.curBudget - (p.Elapsed() - p.curStart)
}

// CapReached reports whether the hard cap (less any reserve held for the tail phases) leaves no room
// for more work.
func (p *Planner) CapReached() bool { return p.Elapsed() >= p.cap() }

// HardCapReached reports whether the profile's full hard wall-clock cap is reached. P6 uses it instead
// of CapReached: the tail reserve must not truncate reference KLD on a slow engine.
func (p *Planner) HardCapReached() bool { return p.Elapsed() >= p.capD }

// HardRemaining is the time left before the profile's hard wall-clock cap.
func (p *Planner) HardRemaining() time.Duration { return p.capD - p.Elapsed() }

// PhaseContext bounds a phase by what the planner has left: its phase budget (including rollover) and
// the hard cap, whichever is sooner. grace lets the request already in flight finish; without this a
// slow engine can spend far longer than the phase budget in a single request. The parent context still
// wins, so an interrupt or a cap-driven cancel is not masked.
func PhaseContext(ctx context.Context, p *Planner, grace time.Duration) (context.Context, context.CancelFunc) {
	left := p.Remaining()
	if hard := p.HardRemaining(); hard < left {
		left = hard
	}
	if left < 0 {
		left = 0
	}
	return context.WithTimeout(ctx, left+grace)
}

// HardCapContext bounds a phase by the profile's hard wall-clock cap only (and the parent context).
// P6 uses it: the oracle prompts are short, but reference-KLD scoring can prefill long prompts on a
// slow CPU or an offloaded engine. Truncating that to the ordinary phase budget loses reference KLD
// and changes the measured result, so only the hard cap may cancel it. grace lets a request already in
// flight finish; the parent context still wins.
func HardCapContext(ctx context.Context, p *Planner, grace time.Duration) (context.Context, context.CancelFunc) {
	left := p.HardRemaining()
	if left < 0 {
		left = 0
	}
	return context.WithTimeout(ctx, left+grace)
}

// SetBaseline sets pp/tg at depth 0 (after warmup).
func (p *Planner) SetBaseline(pp, tg float64) {
	if pp > 0 {
		p.pp0 = pp
	}
	if tg > 0 {
		p.tg0 = tg
	}
}

func rate(r0, s float64, depth int) float64 {
	f := 1 - s*float64(depth)
	if f < rateFloor {
		f = rateFloor
	}
	return r0 * f
}

func (p *Planner) PPRate(depth int) float64 { return rate(p.pp0, p.sPP, depth) }
func (p *Planner) TGRate(depth int) float64 { return rate(p.tg0, p.sTG, depth) }

func refine(r0, s *float64, depth int, measured float64) {
	if measured <= 0 {
		return
	}
	if depth < 1024 {
		f := 1 - *s*float64(depth)
		if f < rateFloor {
			f = rateFloor
		}
		*r0 = measured / f
		return
	}
	ns := (1 - measured / *r0) / float64(depth)
	if ns < 0 {
		ns = 0
	}
	*s = ns
}

// ObservePP / ObserveTG refine the linear depth-decay model after a measurement.
func (p *Planner) ObservePP(depth int, rate float64) { refine(&p.pp0, &p.sPP, depth, rate) }
func (p *Planner) ObserveTG(depth int, rate float64) { refine(&p.tg0, &p.sTG, depth, rate) }

// ReqCost predicts the duration of one request: prompt/pp(depth) + gen/tg(depth) + overhead.
// Prefill runs over depths 0..prompt, so pp is evaluated at the midpoint.
func (p *Planner) ReqCost(prompt, gen int) time.Duration {
	s := float64(prompt) / p.PPRate(prompt/2)
	if gen > 0 {
		s += float64(gen) / p.TGRate(prompt)
	}
	return time.Duration(s*float64(time.Second)) + p.overhead
}

// RepCost is the predicted cost of one rep of an item.
func (p *Planner) RepCost(it Item) time.Duration {
	if it.Cost > 0 {
		return it.Cost
	}
	return p.ReqCost(it.PromptTokens, it.GenTokens)
}

// Decision is the planner's verdict for one item.
type Decision struct {
	Run    bool
	Reps   int
	Reason string // schema.Skip* when !Run
}

func minReps(it Item) int {
	if it.MinReps > 0 {
		return it.MinReps
	}
	return 1
}

// Plan decides whether and with how many reps to run it, leaving `reserve` of the phase
// budget for required items still to come (BENCHMARK_SPEC §10 rules 2-3, 5).
func (p *Planner) Plan(it Item, reserve time.Duration) Decision {
	per := p.RepCost(it)
	el := p.Elapsed()
	deadline := p.cap()
	if el >= deadline || el+per > deadline {
		return Decision{Reason: schema.SkipBudget}
	}
	room := p.Remaining()
	if !it.Required {
		room -= reserve
	}
	capRoom := deadline - el
	reps := it.Reps
	if reps < 1 {
		reps = 1
	}
	for reps >= minReps(it) {
		c := time.Duration(reps) * per
		if c <= room && c <= capRoom {
			return Decision{Run: true, Reps: reps}
		}
		reps--
	}
	if it.Required {
		mr := minReps(it)
		c := time.Duration(mr) * per
		if c <= 2*p.curBudget && c <= capRoom {
			return Decision{Run: true, Reps: mr}
		}
	}
	return Decision{Reason: schema.SkipBudget}
}

// ItemsPerFamily is §10 rule 4: clamp(floor(budget / mean_item_cost / n_families), 8, 40).
func ItemsPerFamily(budget, meanItemCost time.Duration, nFamilies int) int {
	if meanItemCost <= 0 || nFamilies <= 0 {
		return 8
	}
	n := int(budget / meanItemCost / time.Duration(nFamilies))
	if n < 8 {
		return 8
	}
	if n > 40 {
		return 40
	}
	return n
}

// Schedule runs items in priority order. run executes an item with the granted reps; skip records a skip.
// A run error that is not ErrCap/context is recorded as a skip with reason "error"; three in a row abort.
func (p *Planner) Schedule(ctx context.Context, items []Item,
	run func(it Item, reps int) error, skip func(it Item, reason string)) error {

	items = append([]Item(nil), items...)
	sort.SliceStable(items, func(i, j int) bool { return items[i].Priority < items[j].Priority })
	consecutive := 0
	for i, it := range items {
		if err := ctx.Err(); err != nil {
			return err
		}
		var reserve time.Duration
		for _, later := range items[i+1:] {
			if later.Required {
				reserve += time.Duration(minReps(later)) * p.RepCost(later)
			}
		}
		d := p.Plan(it, reserve)
		if !d.Run {
			skip(it, d.Reason)
			continue
		}
		err := run(it, d.Reps)
		switch {
		case err == nil:
			consecutive = 0
		case errors.Is(err, errCapPartial):
			for _, rest := range items[i+1:] {
				skip(rest, schema.SkipBudget)
			}
			return ErrCap
		case errors.Is(err, ErrCap):
			skip(it, schema.SkipBudget)
			for _, rest := range items[i+1:] {
				skip(rest, schema.SkipBudget)
			}
			return ErrCap
		case ctx.Err() != nil:
			return ctx.Err()
		default:
			skip(it, schema.SkipError)
			consecutive++
			if consecutive >= 3 {
				for _, rest := range items[i+1:] {
					skip(rest, schema.SkipError)
				}
				return ErrEngineDead
			}
		}
	}
	return nil
}
