// Package phases implements the runner phases that bridge to other packages:
// P1 microbench (BENCHMARK_SPEC §3), P6 oracle fidelity (§7.1), P7 task suite (§8) and P8 qbench accuracy (§8.5).
package phases

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/execx"
	"github.com/inferometer/inferometer/client/internal/kld"
	"github.com/inferometer/inferometer/client/internal/microbench"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/oracle"
	"github.com/inferometer/inferometer/suite/tasks"
)

// All returns the bridge phases keyed by id.
func All() map[string]runner.Phase {
	return map[string]runner.Phase{
		"P1": Microbench{},
		"P6": Oracle{},
		"P7": Tasks{},
		"P8": Accuracy{},
	}
}

// ---------- P1 ----------

type Microbench struct{}

func (Microbench) ID() string { return "P1" }

func (Microbench) Run(ctx context.Context, env *runner.Env) error {
	env.Emit("item", "ram", "measuring RAM bandwidth", 0, 2)
	opts := microbench.RAMOptions{Latency: env.Run.Profile == schema.ProfileFull}
	if l3 := env.Run.Hardware.CPU.L3MB; l3 > 0 {
		opts.L3Bytes = uint64(l3 * (1 << 20))
	}
	mb, err := microbench.RAM(ctx, opts)
	if mb == nil {
		mb = &schema.Microbench{}
	}
	env.Emit("item", "gpu", "measuring GPU bandwidth (ibgpu helper, if installed)", 1, 2)
	if g, gerr := microbench.GPU(ctx, execx.Real{Timeout: 60 * time.Second}); gerr == nil && g != nil {
		microbench.Merge(mb, g)
	}
	env.Run.Microbench = mb
	return err
}

// ---------- P6 ----------

type Oracle struct{}

func (Oracle) ID() string { return "P6" }

func greedy(req *adapters.GenRequest, caps adapters.Caps) {
	seed := oracle.Seed
	req.Temperature, req.TopK, req.TopP, req.Seed = oracle.Temperature, oracle.TopK, oracle.TopP, &seed
	req.MaxTokens = oracle.MaxTokens
	if caps.Logprobs {
		req.Logprobs, req.TopLogprobs = true, 5
	}
}

func chatReq(p oracle.Prompt) adapters.GenRequest {
	msgs := make([]adapters.Message, len(p.Chat))
	for i, m := range p.Chat {
		msgs[i] = adapters.Message{Role: m.Role, Content: m.Content}
	}
	return adapters.GenRequest{Messages: msgs, DisableThinking: true}
}

func toOutput(id, mode string, r adapters.GenResult) schema.OracleOutput {
	sum := sha256.Sum256([]byte(r.Text))
	out := schema.OracleOutput{PromptID: id, Mode: mode, Text: capUTF8(r.Text, schema.MaxOutputBytes),
		SHA256: hex.EncodeToString(sum[:]), CompletionTokens: r.CompletionTokens}
	for _, t := range r.Logprobs {
		tops := t.Top
		if len(tops) == 0 {
			tops = []schema.TokenLogprob{{T: t.Token, LP: t.Logprob}}
		}
		if len(tops) > 5 {
			tops = tops[:5]
		}
		out.TopLogprobs = append(out.TopLogprobs, tops)
	}
	return out
}

func (Oracle) Run(ctx context.Context, env *runner.Env) error {
	// The manifest/refpack download is setup, not measurement: use the parent context and pause the planner's
	// clock so a slow network cannot consume the hard cap that the actual run still needs. Load the packs
	// before deriving P6's hard-cap context; otherwise the fixed deadline would already include the download.
	env.Planner.Pause()
	selectManifestRefPack(ctx, env)
	packs := loadReferencePacks(ctx, env)
	env.Planner.Resume()

	// P6 is bounded by the hard cap only. Oracle prompts are short, but reference-KLD scoring can
	// prefill long prompts on a slow CPU or an offloaded engine: cancelling that at the ordinary phase
	// budget would silently lose reference KLD and change the measured result. The parent context still
	// wins, so an interrupt or the hard cap cancels the request in flight.
	pctx, cancel := runner.HardCapContext(ctx, env.Planner, oracleGrace)
	defer cancel()
	caps := env.Adapter.Capabilities()
	ps := oracle.Prompts()
	fid := &schema.Fidelity{}
	env.Run.Fidelity = fid
	total := len(ps)
	if caps.RawCompletions {
		total *= 2
	}
	total += len(oracle.SelfDeterminismIDs)
	canaries := 0
	if env.Run.Challenge != nil {
		canaries = oracle.CanaryCount
	}
	oracleTime := oracleCost(env)
	meter := env.Meter(total+canaries, oracleTime, 1)
	done, prompts := 0, 0
	first := map[string]string{} // chat-mode sha by id
	var errs []string
	for _, p := range ps {
		if oracleStopped(ctx, pctx, env) {
			break
		}
		if caps.RawCompletions {
			req := adapters.GenRequest{Raw: true, Prompt: p.Raw}
			greedy(&req, caps)
			if r, err := completeWithAllowance(pctx, env, req); err == nil {
				fid.Oracle = append(fid.Oracle, toOutput(p.ID, "raw", r))
			} else if pctx.Err() == nil {
				errs = append(errs, fmt.Sprintf("%s/raw: %v", p.ID, err))
			}
			done++
			meter.Step(done)
			env.Emit("item", p.ID+" raw", "", done, total)
		}
		if oracleStopped(ctx, pctx, env) {
			break
		}
		req := chatReq(p)
		greedy(&req, caps)
		if r, err := completeWithAllowance(pctx, env, req); err == nil {
			o := toOutput(p.ID, "chat", r)
			fid.Oracle = append(fid.Oracle, o)
			first[p.ID] = o.SHA256
		} else if pctx.Err() == nil {
			errs = append(errs, fmt.Sprintf("%s/chat: %v", p.ID, err))
		}
		done++
		prompts++
		meter.Step(done)
		env.Emit("item", p.ID+" chat", "", done, total)
		if ctx.Err() != nil {
			return ctx.Err()
		}
	}
	// Self-determinism: re-run a subset in chat mode and compare output hashes.
	match, n := 0, 0
	for _, id := range oracle.SelfDeterminismIDs {
		p, ok := oracle.ByID(id)
		prev, had := first[id]
		if !ok || !had || oracleStopped(ctx, pctx, env) {
			continue
		}
		req := chatReq(p)
		greedy(&req, caps)
		r, err := completeWithAllowance(pctx, env, req)
		done++
		meter.Step(done)
		env.Emit("item", id+" repeat", "", done, total)
		if err != nil {
			continue
		}
		n++
		sum := sha256.Sum256([]byte(r.Text))
		if hex.EncodeToString(sum[:]) == prev {
			match++
		}
	}
	if n > 0 {
		rate := float64(match) / float64(n)
		fid.SelfMatchRate = &rate
	}
	if ch := env.Run.Challenge; ch != nil && ctx.Err() == nil && !oracleStopped(ctx, pctx, env) {
		for _, idx := range oracle.CanaryIndexes(ch.Seed, oracle.CanaryCount) {
			if oracleStopped(ctx, pctx, env) {
				break
			}
			cp := oracle.CanaryFor(suiteMajor(), idx)
			req := chatReq(cp.Prompt)
			greedy(&req, caps)
			req.MaxTokens, req.Logprobs, req.TopLogprobs = oracle.CanaryMaxTokens, false, 0
			r, err := completeWithAllowance(pctx, env, req)
			if err != nil {
				if pctx.Err() == nil {
					errs = append(errs, fmt.Sprintf("%s: %v", cp.ID, err))
				}
				continue
			}
			sum := sha256.Sum256([]byte(r.Text))
			fid.Canaries = append(fid.Canaries, schema.CanaryOutput{Index: idx, Text: capUTF8(r.Text, schema.MaxOutputBytes), SHA256: hex.EncodeToString(sum[:]), CompletionTokens: r.CompletionTokens})
		}
	}
	if (ReferencePack != "" || ReferenceFilePack != "") && ctx.Err() == nil && !oracleStopped(ctx, pctx, env) {
		scoreReference(pctx, env, fid, packs)
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if pctx.Err() != nil || env.Planner.HardCapReached() {
		// The hard cap ran out: keep the oracle answers that completed and say why the rest are missing.
		// This is a partial phase, not a classified engine failure.
		env.Run.Complete = false
		msg := "oracle: hard cap reached; remaining fidelity requests were not run"
		env.Run.Hardware.DetectionWarnings = append(env.Run.Hardware.DetectionWarnings, msg)
		slog.Info(msg)
		return nil
	}
	if left := len(ps) - prompts; left > 0 {
		// The reserve for the concurrency tests was reached. That is planned, so the run stays complete, but a
		// shortened answer set must not look like a full one.
		env.Run.Hardware.DetectionWarnings = append(env.Run.Hardware.DetectionWarnings,
			fmt.Sprintf("oracle: %d of %d prompts not run: the remaining time is kept for the concurrency tests", left, len(ps)))
	}
	if len(errs) > 0 {
		return fmt.Errorf("oracle: %d requests failed (first: %s)", len(errs), errs[0])
	}
	return nil
}

// oracleReplyTokens is the usual length of an oracle reply (limit 128; public runs average 100).
const oracleReplyTokens = 100

// oracleCost predicts the oracle, self-determinism and canary requests.
func oracleCost(env *runner.Env) time.Duration {
	perPrompt := 1
	if env.Adapter.Capabilities().RawCompletions {
		perPrompt = 2
	}
	var d time.Duration
	for _, p := range oracle.Prompts() {
		d += env.Planner.LoadTime(runner.Load{Prompt: approxTokens(p.Raw), Gen: oracleReplyTokens, N: perPrompt})
	}
	d += env.Planner.LoadTime(runner.Load{Prompt: 200, Gen: oracleReplyTokens, N: len(oracle.SelfDeterminismIDs)})
	if env.Run.Challenge != nil {
		d += env.Planner.LoadTime(runner.Load{Prompt: 200, Gen: oracle.CanaryMaxTokens, N: oracle.CanaryCount})
	}
	return d
}

// Estimate implements runner.Estimator. Reference scoring is not included: whether a pack matches, and how many
// positions it has, is known only once it is loaded.
func (Oracle) Estimate(env *runner.Env) (runner.PhaseEstimate, bool) {
	return runner.PhaseEstimate{Time: oracleCost(env), Excludes: "reference scoring, if a pack matches"}, true
}

// approxTokens estimates the prompt tokens of a text, plus the chat template around it.
func approxTokens(s string) int { return len(s)/4 + 16 }

// oracleGrace is the small allowance after the planner's deadline for the request already in flight.
const oracleGrace = 30 * time.Second

// oracleStopped reports whether P6 must stop starting new requests: the parent context was cancelled,
// the hard-cap context expired, or the planner's reserve-aware cap leaves no room. P6 may finish the
// request in flight (the context is bounded by the hard cap), but it must not eat the P3b/P4 reserve.
func oracleStopped(ctx, pctx context.Context, env *runner.Env) bool {
	return ctx.Err() != nil || pctx.Err() != nil || env.Planner.CapReached()
}

// ReferencePack is a local path or http(s) URL of a reference pack (refpacks/FORMAT.md) for the base
// model under test. The CLI sets it; empty disables reference KLD (SPEC §7.2).
var ReferencePack string

// ReferenceFilePack is an optional file pack (kind=file, keyed by the quantized file's sha256). It is used
// when its file_sha256 equals the local model file's hash; that exact hash is the strongest identity. A
// sole file pack is also used when the run could not report a hash (the manifest matched it by alias).
var ReferenceFilePack, ReferenceFilePackSHA256 string

// ReferencePackSHA256 optionally pins the pack file hash (from the manifest).
var ReferencePackSHA256 string

// loadReferencePack is kld.Load in production; tests replace it to advance a fake clock deterministically.
var loadReferencePack = kld.Load

// loadReferencePacks resolves and verifies the optional reference pack(s). Download/cache verification is
// setup, not measured work: the caller pauses the planner around the whole call and derives P6's hard-cap
// context only after this returns, so a slow network cannot shorten the actual run. Do not pause inside the
// loop: a nested Resume would end the caller's pause after the first candidate.
func loadReferencePacks(ctx context.Context, env *runner.Env) []*kld.Pack {
	cache := ""
	if d, err := os.UserCacheDir(); err == nil {
		cache = filepath.Join(d, "inferometer", "packs")
	}
	var cands []*kld.Pack
	for _, c := range [][2]string{{ReferenceFilePack, ReferenceFilePackSHA256}, {ReferencePack, ReferencePackSHA256}} {
		if c[0] == "" {
			continue
		}
		p, err := loadReferencePack(ctx, c[0], cache, c[1])
		if err != nil {
			slog.Warn("reference pack unavailable", "err", err)
			continue
		}
		cands = append(cands, p)
	}
	return cands
}

// scoreReference runs teacher-forced reference KLD scoring and stores it in fid.Reference. It stops when
// the hard cap (or the context it was given) expires and reports positions_scored honestly. Failures are
// soft: the oracle result stands without a Reference block.
func scoreReference(ctx context.Context, env *runner.Env, fid *schema.Fidelity, cands []*kld.Pack) {
	pack := kld.SelectPack(cands, env.Run.Model.Evidence.FileSHA256)
	if pack == nil {
		// A file pack selected by alias alone is not scored: the same basename is common across quantizers.
		if len(cands) > 0 && env.Run.Model.Evidence.FileSHA256 == "" {
			slog.Info("reference KLD skipped: file pack needs an exact model-file sha256")
		}
		return
	}
	var meter *runner.Meter
	res, err := kld.Score(ctx, env.Adapter, pack, kld.Options{
		Stop: func() bool { return env.Planner.CapReached() },
		Progress: func(done, total int) {
			if meter == nil {
				meter = env.Meter(total, 0, 1) // its pace is known after the first positions
			}
			meter.Step(done)
			env.Emit("item", "reference kld", "", done, total)
		},
	})
	if err != nil {
		slog.Warn("reference kld failed", "err", err)
		return
	}
	if res.Unsupported != "" {
		slog.Info("reference kld unsupported", "reason", res.Unsupported)
		return
	}
	if res.Ref.PositionsScored > 0 {
		ref := res.Ref
		fid.Reference = &ref
	}
}

// ---------- P7 ----------

type Tasks struct {
	// Set replaces the fixed items (nil = the suite's own). Only client/tools/taskcal sets it.
	Set []tasks.Item
}

func (Tasks) ID() string { return "P7" }

// docFamily asks ten questions in a row about each of its documents.
const docFamily = "doc_qa"

// maxPerFamily is the full suite size per family (SPEC §8.3).
const maxPerFamily = tasks.FixedPerFamily

func (t Tasks) Run(ctx context.Context, env *runner.Env) error {
	// The task suite measures accuracy, not timed speed. Its wall time is paused out of the planner clock and it is
	// never truncated by the phase budget or the wall-clock cap: every item runs to completion. Only cancellation of
	// the run itself (user interrupt / outer timeout) stops it.
	if env.Planner != nil {
		env.Planner.Pause()
		defer env.Planner.Resume()
	}
	slots := max(1, env.Slots)
	out := &schema.Tasks{Summary: map[string]schema.TaskSummary{}}
	out.ForbiddenTokens = controlTokens(ctx, env.Adapter)

	// Chat-template checks (SPEC §8.4) run first: they are small and outside the task score.
	var taskTime time.Duration
	if env.Planner != nil {
		slog.Info("template checks", "predicted", templateCost(env, slots))
		taskTime = taskCost(env, slots)
	}
	out.TemplateChecks = runTemplateChecks(ctx, env, slots, out.ForbiddenTokens, taskTime)

	items := t.Set
	if items == nil {
		items = taskItems(env)
	}
	meter := env.Meter(len(items), taskTime, slots)
	results := make([]schema.TaskItem, len(items))
	ok := make([]bool, len(items))
	var mu sync.Mutex
	done := 0
	record := func(i int, ti schema.TaskItem) {
		mu.Lock()
		defer mu.Unlock()
		results[i], ok[i] = ti, true
		done++
		meter.Step(done)
		env.Emit("item", ti.Family, "", done, len(items))
	}

	// need is the context an item takes: prompt, answer budget and the retry of a reply that was all reasoning. Without
	// a known context size the pool is the largest need, so the longest prompts run alone.
	need, fits, pool := make([]int, len(items)), make([]bool, len(items)), env.NCtx
	for i, it := range items {
		if ctx.Err() != nil {
			break
		}
		base := promptTokens(ctx, env.Adapter, it.Prompt) + it.MaxTokens
		need[i], fits[i] = base+reasoningAllowance, env.NCtx <= 0 || base <= env.NCtx
		if env.NCtx <= 0 {
			pool = max(pool, need[i])
		}
	}
	gate := newContextGate(slots, pool)
	unavailable := 0
	var open inFlight
	var wg sync.WaitGroup
	for i, it := range items {
		if ctx.Err() != nil {
			break
		}
		if !fits[i] {
			record(i, failedTask(it, errKindUnavailable))
			unavailable++
			continue
		}
		if it.Family == docFamily {
			need[i] = pool // one at a time and in order, so the engine still has the document of the last question
		}
		release, err := gate.acquire(ctx, need[i])
		if err != nil {
			break
		}
		wg.Add(1)
		go func(i int, it tasks.Item) {
			defer wg.Done()
			defer release()
			seed := 1234
			// NoCache stays off: this phase measures answers, and ten questions share one long document.
			req := adapters.GenRequest{
				Messages:        []adapters.Message{{Role: "user", Content: it.Prompt}},
				MaxTokens:       it.MaxTokens,
				Temperature:     0,
				TopK:            1,
				Seed:            &seed,
				DisableThinking: true,
			}
			closed := open.begin(i)
			r, retried, err := completeTask(ctx, env, it.Family, req)
			together := closed()
			if err != nil && ctx.Err() != nil {
				return // the whole run was stopped: not a harness error, the item simply did not run
			}
			var ti schema.TaskItem
			if err != nil { // harness error (SPEC §8.3): excluded from the denominator, never scored wrong
				ti = erroredTask(it, err)
			} else {
				ti = gradeTask(it, r, out.ForbiddenTokens)
				if !ti.Errored {
					ti.Timing = runner.TimeReply(r, together)
				}
			}
			ti.TruncatedRetry = retried
			record(i, ti)
		}(i, it)
	}
	wg.Wait()
	if unavailable > 0 {
		env.Run.Hardware.DetectionWarnings = append(env.Run.Hardware.DetectionWarnings,
			fmt.Sprintf("tasks: %d items do not fit the served context of %d tokens; the task score needs all of them (serve at least 16384)", unavailable, env.NCtx))
	}

	for i, r := range results {
		if ok[i] {
			out.Items = append(out.Items, r)
		}
	}
	out.Summary = taskgrade.Summarize(out.Items)
	sort.SliceStable(out.Items, func(a, b int) bool {
		if out.Items[a].Family != out.Items[b].Family {
			return out.Items[a].Family < out.Items[b].Family
		}
		return out.Items[a].Index < out.Items[b].Index
	})
	env.Run.Tasks = out
	return ctx.Err()
}

// taskItems is every item the task phase sends.
func taskItems(env *runner.Env) []tasks.Item {
	major := suiteMajor()
	var items []tasks.Item
	for _, f := range tasks.Names(major) {
		items = append(items, tasks.Items(major, f, maxPerFamily)...)
	}
	// Challenge-seeded extras: indexes beyond the fixed range, chosen by the server's seed so
	// outputs cannot be copied from another submission (suite/tasks SeededItems).
	if ch := env.Run.Challenge; ch != nil {
		items = append(items, tasks.SeededItems(major, ch.Seed, tasks.SeededCount)...)
	}
	return items
}

// taskReplyShare is the tokens generated per item relative to its token limit. The limits are set so that few replies
// reach them. The value is an estimate; replace it with a measured one after the calibration runs (client/tools/taskcal).
const taskReplyShare = 0.5

// taskLoads is the size of the fixed task set, which never changes within a build: the questions about documents, which
// run one at a time, and all others. A document counts once, because the engine normally keeps it for the next question.
var taskLoads = sync.OnceValue(func() (l struct{ docs, rest runner.Load }) {
	for _, f := range tasks.Names(suiteMajor()) {
		to, before := &l.rest, ""
		if f == docFamily {
			to = &l.docs
		}
		for _, it := range tasks.Items(suiteMajor(), f, maxPerFamily) {
			text := it.Prompt
			if f == docFamily {
				text = text[samePrefix(before, text):]
				before = it.Prompt
			}
			to.Prompt += approxTokens(text)
			to.Gen += int(taskReplyShare * float64(it.MaxTokens))
			to.N++
		}
	}
	for _, x := range []*runner.Load{&l.docs, &l.rest} {
		if x.N > 0 {
			x.Prompt, x.Gen = x.Prompt/x.N, x.Gen/x.N
		}
	}
	return l
})

func samePrefix(a, b string) (n int) {
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

func taskCost(env *runner.Env, slots int) time.Duration {
	l := taskLoads()
	if env.Run.Challenge != nil {
		l.rest.N += tasks.SeededCount
	}
	l.docs.Parallel, l.rest.Parallel = 1, slots
	return env.Planner.LoadTime(l.docs) + env.Planner.LoadTime(l.rest)
}

// Estimate implements runner.Estimator.
func (Tasks) Estimate(env *runner.Env) (runner.PhaseEstimate, bool) {
	slots := max(1, env.Slots)
	return runner.PhaseEstimate{Time: templateCost(env, slots) + taskCost(env, slots), OwnTime: true}, true
}

func suiteMajor() int {
	major, _ := taskgrade.Version(schema.SuiteVersion)
	return major
}

func capUTF8(s string, n int) string {
	return schema.CapUTF8(s, n)
}
