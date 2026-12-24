package upload

import (
	"regexp"
	"strings"

	"github.com/inferometer/inferometer/client/internal/taskgrade"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/tasks"
)

// Task outputs are answers to public, generated prompts, and the server grades the uploaded text. The general rules
// changed correct answers: "a // 2" became "a <path> 2", TeX lost its backslashes, and a login name that is also a
// name in the puzzles was redacted. From suite 2.0 task outputs have their own rules, and the grade is taken again
// from the text that is really uploaded.

// taskPathRe matches a path with at least two named segments, as in /home/alice or C:\Users\alice.
var taskPathRe = regexp.MustCompile(`(^|[\s=("'\[,` + "`" + `])((?:~|[A-Za-z]:)?(?:[/\\][\w.@+-]+){2,}[/\\]?)`)

func gradesUploadedText(r *schema.Run) bool {
	major, _ := taskgrade.Version(r.SuiteVersion)
	return major >= 2
}

// scrubTasks replaces the task outputs of out with run's outputs scrubbed by the task rules, then grades them.
func (o ScrubOptions) scrubTasks(run, out *schema.Run) {
	if out.Tasks == nil || run.Tasks == nil || !gradesUploadedText(out) {
		return
	}
	major, _ := taskgrade.Version(out.SuiteVersion)
	limit := schema.TaskOutputLimit(out.SuiteVersion)
	for i := range out.Tasks.Items {
		ti := &out.Tasks.Items[i]
		it, ok := tasks.ItemAt(major, ti.Family, ti.Index)
		text := o.scrubTaskOutput(run.Tasks.Items[i].Output, it.Prompt)
		var clipped bool
		ti.Output, clipped = tasks.ClipReply(text, limit)
		ti.Clipped = ti.Clipped || clipped
		if ok {
			taskgrade.Grade(out.SuiteVersion, it, ti, out.Tasks.ForbiddenTokens)
		}
	}
	out.Tasks.Summary = taskgrade.Summarize(out.Tasks.Items)
}

// scrubTaskOutput removes secrets, the endpoint, local URLs, path directories, and the host and login name. A host or
// login name that the public prompt itself contains is kept: there it is a word of the puzzle.
func (o ScrubOptions) scrubTaskOutput(s, prompt string) string {
	s = o.scrubString(s, nil, false)
	s = localURLRe.ReplaceAllString(s, redacted)
	s = taskPathRe.ReplaceAllStringFunc(s, func(m string) string {
		sub := taskPathRe.FindStringSubmatch(m)
		p := strings.TrimRight(strings.ReplaceAll(sub[2], `\`, "/"), "/")
		return sub[1] + p[strings.LastIndex(p, "/")+1:]
	})
	var lits []*regexp.Regexp
	for _, re := range o.literals() {
		if !re.MatchString(prompt) {
			lits = append(lits, re)
		}
	}
	return redactLiterals(s, lits)
}
