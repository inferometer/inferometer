// Package taskgrade grades the task items of a run document (BENCHMARK_SPEC §8.3). The task phase and the upload
// scrubber both use it, so client_correct always describes the text that is uploaded. The server grades that text
// with the same suite/tasks.GradeReply.
package taskgrade

import (
	"fmt"

	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/tasks"
)

// Version splits a suite version; a malformed one counts as 1.0.
func Version(suiteVersion string) (major, minor int) {
	if _, err := fmt.Sscanf(suiteVersion, "%d.%d", &major, &minor); err != nil || major < 1 {
		return 1, 0
	}
	return major, minor
}

// Grade sets ClientCorrect and ForbiddenHit from ti.Output. An errored item is left alone.
func Grade(suiteVersion string, it tasks.Item, ti *schema.TaskItem, runTokens []string) {
	if ti.Errored {
		return
	}
	major, minor := Version(suiteVersion)
	ti.ClientCorrect, ti.ForbiddenHit = tasks.GradeReply(major, minor, it, ti.Output, runTokens)
}

// Regrade grades every task item of a suite 2 document from its own output and rebuilds the summary. Suite 1
// documents keep the grade they were measured with.
func Regrade(run *schema.Run) {
	major, _ := Version(run.SuiteVersion)
	if run.Tasks == nil || major < 2 {
		return
	}
	for i := range run.Tasks.Items {
		ti := &run.Tasks.Items[i]
		if it, ok := tasks.ItemAt(major, ti.Family, ti.Index); ok {
			Grade(run.SuiteVersion, it, ti, run.Tasks.ForbiddenTokens)
		}
	}
	run.Tasks.Summary = Summarize(run.Tasks.Items)
}

// Summarize builds the per-family summaries. Errored items count only in Errors, never in N. Challenge-seeded
// extras are left out: they differ between runs, so they are not part of the comparable score.
func Summarize(items []schema.TaskItem) map[string]schema.TaskSummary {
	out := map[string]schema.TaskSummary{}
	for _, r := range items {
		if r.Index >= tasks.SeededBase {
			continue
		}
		s := out[r.Family]
		if r.Errored {
			s.Errors++
			if r.ErrorKind == schema.TaskErrUnavailable {
				s.Unavailable++
			}
			out[r.Family] = s
			continue
		}
		s.N++
		for _, c := range []struct {
			on bool
			n  *int
		}{
			{r.ClientCorrect, &s.Correct},
			{r.AnswerInReasoning, &s.AnswerInReasoning},
			{r.AnswerChannel == schema.AnswerChannelReasoning, &s.ReasoningChannel},
			{r.TruncatedRetry, &s.TruncatedRetry},
			{r.Truncated, &s.Truncated},
		} {
			if c.on {
				*c.n++
			}
		}
		out[r.Family] = s
	}
	return out // Accuracy stays nil: MarshalJSON writes Correct/N, or null when N == 0
}
