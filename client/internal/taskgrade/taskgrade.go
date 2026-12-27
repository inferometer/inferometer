// Package taskgrade grades the quick questions and the long tasks of a run document (BENCHMARK_SPEC §8) and says the results in words.
// The task phase and the upload scrubber both use it, so the client's scores always describe the text that is uploaded. The server
// grades that text with the same code (suite/tasks, suite/longtasks).
package taskgrade

import (
	"fmt"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/longtasks"
	"github.com/inferometer/inferometer/suite/tasks"
)

// Version splits a suite version; a malformed one counts as 1.0.
func Version(suiteVersion string) (major, minor int) {
	if _, err := fmt.Sscanf(suiteVersion, "%d.%d", &major, &minor); err != nil || major < 1 {
		return 1, 0
	}
	return major, minor
}

// Grade sets the grade of one quick answer from its output. An errored item is left alone.
func Grade(it tasks.Item, ti *schema.TaskItem) {
	if !ti.Errored {
		ti.ClientCorrect, ti.OffForm = tasks.GradeQuick(it, ti.Output, ti.Truncated)
	}
}

// GradeLong sets the scores of the long tasks from their replies.
func GradeLong(l *schema.LongTasks) {
	scores := map[string]float64{}
	for i := range l.Tasks {
		t := &l.Tasks[i]
		replies := make([]longtasks.Reply, len(t.Rounds))
		for j, r := range t.Rounds {
			replies[j] = longtasks.Reply{Text: r.Reply, Missing: r.Error != ""}
		}
		t.ClientScore = nil
		if s, ok := longtasks.Score(longtasks.Points(t.ID, replies)); ok {
			t.ClientScore, scores[t.ID] = &s, s
		}
	}
	l.ClientScore = nil
	if s, ok := longtasks.Total(scores); ok {
		l.ClientScore = &s
	}
}

// Regrade grades a suite 2 document from its own replies and rebuilds the summary. Suite 1 documents keep the grade they
// were measured with.
func Regrade(run *schema.Run) {
	if major, _ := Version(run.SuiteVersion); major < 2 {
		return
	}
	if run.Tasks != nil {
		for i := range run.Tasks.Items {
			ti := &run.Tasks.Items[i]
			if it, ok := tasks.ItemAt(2, ti.Family, ti.Index); ok {
				Grade(it, ti)
			}
		}
		run.Tasks.Summary = Summarize(run.Tasks.Items)
	}
	if run.LongTasks != nil {
		GradeLong(run.LongTasks)
	}
}

// Summarize counts the quick answers per kind of question. Errored items count only in Errors, never in N. The
// challenge-seeded extras are left out: they differ between runs, so they are not part of the score.
func Summarize(items []schema.TaskItem) map[string]schema.TaskSummary {
	out := map[string]schema.TaskSummary{}
	for _, r := range items {
		if r.Index >= tasks.SeededBase {
			continue
		}
		s := out[r.Family]
		switch {
		case r.Errored:
			s.Errors++
		default:
			s.N++
			if r.ClientCorrect {
				s.Correct++
			}
			if r.OffForm {
				s.OffForm++
			}
		}
		out[r.Family] = s
	}
	return out // Accuracy stays nil: MarshalJSON writes Correct/N, or null when N == 0
}

// QuickLines says the result of the quick questions in words, one fact per line.
func QuickLines(t *schema.Tasks) []string {
	if t.Skipped != nil {
		why := "not run, " + *t.Skipped
		switch *t.Skipped {
		case schema.SkipThinking:
			why = "not run, this model always thinks before it answers"
		case schema.SkipTooSlow:
			why = TooSlow(seconds(t.PredictedS), QuickLimit)
		}
		return []string{"quick questions: " + why}
	}
	var rs []tasks.Result
	n, right, off, errs := 0, 0, 0, 0
	for kind, s := range t.Summary {
		rs = append(rs, tasks.Result{Family: kind, Correct: s.Correct, Total: s.N})
		n, right, off, errs = n+s.N, right+s.Correct, off+s.OffForm, errs+s.Errors
	}
	if n+errs == 0 {
		return nil
	}
	line := fmt.Sprintf("quick questions: %d of %d right", right, n)
	if off > 0 {
		line += fmt.Sprintf(", %d not in the asked form", off)
	}
	out := []string{line}
	if gap := tasks.CoverageGap(2, rs); gap != "" {
		out[0] += "; no score, because more than 2% of the answers are missing"
	}
	if errs > 0 {
		out = append(out, fmt.Sprintf("questions without an answer, because the request failed: %d (not counted as wrong)", errs))
	}
	var level, all [6]int // 1 to 5
	for _, ti := range t.Items {
		if ti.Index >= tasks.SeededBase || ti.Errored || ti.Difficulty < 1 || ti.Difficulty > 5 {
			continue
		}
		all[ti.Difficulty]++
		if ti.ClientCorrect {
			level[ti.Difficulty]++
		}
	}
	var levels, kinds []string
	for l := 1; l <= 5; l++ {
		levels = append(levels, fmt.Sprintf("%d: %d/%d", l, level[l], all[l]))
	}
	for _, k := range tasks.Names(2) {
		if s := t.Summary[k]; s.N > 0 {
			kinds = append(kinds, fmt.Sprintf("%s %d/%d", k, s.Correct, s.N))
		}
	}
	out = append(out, "right per level: "+strings.Join(levels, ", "), "right per kind: "+strings.Join(kinds, ", "))
	if t.Way == schema.WayOpened {
		how := "asked with the reply already opened"
		if t.OpenedWith != "" {
			how += " and an empty thinking block at its start"
		}
		out = append(out, how+", because in a normal chat it did not answer the trial questions at once")
	}
	return out
}

// The parts are left out when they are predicted to take longer than this. A part that runs may take longer.
const (
	QuickLimit = time.Hour
	LongLimit  = 30 * time.Minute
	// NoTimeLimitFlag is the flag of the client that runs them anyway.
	NoTimeLimitFlag = "no-time-limit"
)

// TooSlow says that a part was left out for its predicted time, 0 = not recorded.
func TooSlow(predicted, limit time.Duration) string {
	about := "too long"
	if predicted > 0 {
		about = "about " + runner.Approx(predicted)
	}
	return fmt.Sprintf("left out, they would take %s (limit %.0f; --%s runs them anyway)", about, limit.Minutes(), NoTimeLimitFlag)
}

func seconds(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }

// LongLines says the result of the long tasks in words.
func LongLines(l *schema.LongTasks) []string {
	if l.Skipped != nil {
		why := "not run, " + *l.Skipped
		switch *l.Skipped {
		case schema.SkipTooSlow:
			why = TooSlow(seconds(l.PredictedS), LongLimit)
		case schema.SkipCtx:
			why = "not run, they do not fit the served context"
			if l.NeedsCtx > 0 {
				why = fmt.Sprintf("not run, they need a context of %d tokens, more than the engine serves", l.NeedsCtx)
			}
		}
		return []string{"long tasks: " + why}
	}
	var parts []string
	failed := 0
	for _, t := range l.Tasks {
		s := t.ID + " no score"
		if t.ClientScore != nil {
			s = fmt.Sprintf("%s %.0f", t.ID, *t.ClientScore)
		}
		parts = append(parts, s)
		for _, r := range t.Rounds {
			if r.Error != "" {
				failed++
			}
		}
	}
	line := "long tasks: no score"
	if l.ClientScore != nil {
		line = fmt.Sprintf("long tasks: %.1f of 100", *l.ClientScore)
	}
	if l.Way == schema.WayThinking {
		line += ", with the model's normal thinking"
	}
	out := []string{line + " (" + strings.Join(parts, ", ") + ")"}
	if failed > 0 {
		out = append(out, fmt.Sprintf("rounds of the long tasks without a reply, because the request failed: %d (not counted as wrong)", failed))
	}
	return out
}
