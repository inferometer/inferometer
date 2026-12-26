// Package checks holds the graded engine checks of suite 2.0 (BENCHMARK_SPEC §6.5): a chat over several turns, tool calls and
// JSON of a fixed form. Each case uses a feature of the engine (chat template, reuse of the conversation, tool parser, JSON
// grammar). When a reply is wrong, the client asks for the same thing in one plain message. A model that gets that wrong too is the
// cause. A right plain answer alone does not convict the engine, because a model also slips by chance: see engineBroke.
//
// The cases are fixed and the same for everyone. A run document holds only replies; client and server grade them here.
package checks

import (
	"encoding/json"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

// IDs lists the checks in the order they run and are shown.
var IDs = schema.ValidEngineChecks

// Count is the number of cases of a check: 0 for an unknown check, or a suite that has none.
func Count(suiteMajor int, id string) int {
	if suiteMajor < 2 {
		return 0
	}
	switch id {
	case schema.CheckDialog:
		return Dialogs * DialogQuestions
	case schema.CheckToolCalls:
		return len(toolCases)
	case schema.CheckJSONSchema:
		return jsonItems
	}
	return 0
}

// Reasons why a reply is wrong. Some carry a detail after a colon, such as wrong_value:date.
const (
	ReasonRejected      = "rejected"       // the engine answered with an error status
	ReasonEmpty         = "empty_reply"    // no text
	ReasonCut           = "cut_off"        // stopped on the token limit
	ReasonWrong         = "wrong_value"    // tool calls and JSON: with the field
	ReasonOld           = "old_value"      // dialog: what was true before a later message changed it
	ReasonSeveral       = "several_values" // dialog: more than one candidate
	ReasonNoCall        = "no_call"
	ReasonSeveralCalls  = "several_calls"
	ReasonCalled        = "called_when_no_tool_fits"
	ReasonWrongTool     = "wrong_tool"
	ReasonArgsNotJSON   = "arguments_not_json"
	ReasonUnknownArg    = "unknown_argument"
	ReasonMissingArg    = "missing_argument"
	ReasonUnaskedArg    = "unasked_argument"
	ReasonWrongType     = "wrong_type"
	ReasonNotJSON       = "not_json"
	ReasonSchemaIgnored = "schema_ignored" // JSON, but not of the form that was asked for
)

// Causes of a wrong reply.
const (
	CauseEngine  = "engine"  // the reply shows it: see engineBroke and brokeForm
	CauseModel   = "model"   // the plain message is wrong too
	CauseUnknown = "unknown" // the plain message is right or has no usable reply, and nothing points to the engine
)

// Grade returns why a reply is wrong, or "" when it is right. plain says that it answers the plain message.
func Grade(suiteMajor int, id string, index int, r schema.CheckReply, plain bool) string {
	if r.Error != "" {
		return ReasonRejected
	}
	why := ReasonWrong
	switch id {
	case schema.CheckDialog:
		why = DialogAt(suiteMajor, index/DialogQuestions).Questions[index%DialogQuestions].grade(r.Text)
	case schema.CheckToolCalls:
		why = gradeTool(toolCases[index].want, r, plain)
	case schema.CheckJSONSchema:
		why = gradeJSON(suiteMajor, index, r.Text, plain)
	}
	if why != "" && r.Cut {
		return ReasonCut // whatever is missing was not written yet
	}
	return why
}

// counts reports whether a request says anything about the engine: a timeout or a broken stream does not.
func counts(r schema.CheckReply) bool { return r.Error == "" || r.Error == schema.CheckErrHTTP }

// brokeForm reports a failure that no model can cause: the engine promised JSON of this form.
func brokeForm(why string) bool {
	return why == ReasonNotJSON || strings.HasPrefix(why, ReasonSchemaIgnored)
}

// engineBroke reports whether a wrong reply points to the engine, given that the model got the plain message right: the request was
// refused, nothing came back, the arguments of a call are broken, or the call stands in the text because the tool parser missed it.
// A wrong value does not: Gemma 4 once added up 20 instead of 16 in a chat and got it right the next time, with the same engine.
func engineBroke(id string, index int, r schema.CheckReply, why string) bool {
	why, _, _ = strings.Cut(why, ":")
	switch why {
	case ReasonRejected, ReasonEmpty, ReasonArgsNotJSON, ReasonWrongType:
		return true
	case ReasonNoCall:
		return id == schema.CheckToolCalls && callInText(r.Text, toolCases[index].want.tool)
	}
	return false
}

// NeedsPlain reports whether the plain message has to be sent to tell the engine from the model.
func NeedsPlain(suiteMajor int, id string, index int, r schema.CheckReply) bool {
	why := Grade(suiteMajor, id, index, r, false)
	return counts(r) && why != "" && !brokeForm(why)
}

// Failure is one wrong reply.
type Failure struct {
	Index  int    `json:"index"`
	Reason string `json:"reason"`
	Cause  string `json:"cause"`
}

// Result is the outcome of one check. Total leaves out requests without a complete reply (Errors).
type Result struct {
	ID           string    `json:"id"`
	Skipped      string    `json:"skipped,omitempty"` // why the check did not run; everything else is 0 then
	Passed       int       `json:"passed"`
	Total        int       `json:"total"`
	EngineFaults int       `json:"engine_faults"`
	ModelFaults  int       `json:"model_faults"`
	Errors       int       `json:"errors,omitempty"`
	Failures     []Failure `json:"failures,omitempty"`
}

// Summary grades the checks of a run, in the order of IDs. It leaves out a check whose cases are not the ones of the suite: a
// run cannot drop the cases it got wrong. A slow machine may answer fewer dialogs, but the first ones and whole ones.
func Summary(run *schema.Run) []Result {
	major, _, _ := strings.Cut(run.SuiteVersion, ".")
	suite, _ := strconv.Atoi(major)
	var out []Result
	for _, id := range IDs {
		i := slices.IndexFunc(run.EngineChecks, func(c schema.EngineCheck) bool { return c.ID == id })
		if i < 0 {
			continue
		}
		c := run.EngineChecks[i]
		if c.Skipped != nil {
			out = append(out, Result{ID: id, Skipped: *c.Skipped})
		} else if r := grade(suite, c); r.Total+r.Errors > 0 {
			out = append(out, r)
		}
	}
	return out
}

func grade(suite int, c schema.EngineCheck) Result {
	res := Result{ID: c.ID}
	n := Count(suite, c.ID)
	items := slices.SortedFunc(slices.Values(c.Items), func(a, b schema.CheckItem) int { return a.Index - b.Index })
	whole := len(items) == n || c.ID == schema.CheckDialog && len(items) < n && len(items)%DialogQuestions == 0
	for i, it := range items {
		whole = whole && it.Index == i
	}
	if !whole {
		return res
	}
	// By dialog: wrong answers that the model knows from the plain message. A reply that names several values or was cut off
	// says that the model talks a lot, not that the conversation got lost.
	lost := map[int]int{}
	for _, it := range items {
		if c.ID != schema.CheckDialog || it.Plain == nil || !counts(it.Reply) {
			continue
		}
		why := Grade(suite, c.ID, it.Index, it.Reply, false)
		if why != "" && why != ReasonSeveral && why != ReasonCut && Grade(suite, c.ID, it.Index, *it.Plain, true) == "" {
			lost[it.Index/DialogQuestions]++
		}
	}
	for _, it := range items {
		if !counts(it.Reply) {
			res.Errors++
			continue
		}
		res.Total++
		why := Grade(suite, c.ID, it.Index, it.Reply, false)
		if why == "" {
			res.Passed++
			continue
		}
		f := Failure{Index: it.Index, Reason: why, Cause: CauseUnknown}
		switch {
		case brokeForm(why):
			f.Cause = CauseEngine
		case it.Plain == nil || it.Plain.Error != "":
		case Grade(suite, c.ID, it.Index, *it.Plain, true) != "":
			f.Cause = CauseModel
		case engineBroke(c.ID, it.Index, it.Reply, why), why != ReasonSeveral && why != ReasonCut && lost[it.Index/DialogQuestions] > 1: // two of three: the conversation got lost
			f.Cause = CauseEngine
		}
		switch f.Cause {
		case CauseEngine:
			res.EngineFaults++
		case CauseModel:
			res.ModelFaults++
		}
		res.Failures = append(res.Failures, f)
	}
	return res
}

// Right is a right reply to case index, for tests and fake engines.
func Right(suiteMajor int, id string, index int) schema.CheckReply {
	switch id {
	case schema.CheckDialog:
		return schema.CheckReply{Text: DialogAt(suiteMajor, index/DialogQuestions).Questions[index%DialogQuestions].want}
	case schema.CheckJSONSchema:
		return schema.CheckReply{Text: jsonItem(suiteMajor, index).Answer}
	}
	want := toolCases[index].want
	if want == nil {
		return schema.CheckReply{Text: "None of my tools can do that."}
	}
	args, _ := json.Marshal(want.args)
	return schema.CheckReply{Calls: []schema.CheckCall{{Name: want.tool, Arguments: string(args)}}}
}

// object decodes s when it is one JSON object and nothing else.
func object(s string) (map[string]any, bool) {
	dec := json.NewDecoder(strings.NewReader(s))
	dec.UseNumber()
	var m map[string]any
	if dec.Decode(&m) != nil || m == nil {
		return nil, false
	}
	_, err := dec.Token()
	return m, err == io.EOF
}

// quote is s as a JSON string.
func quote(s string) string { b, _ := json.Marshal(s); return string(b) }

// isInt follows JSON Schema: 45.0 is an integer.
func isInt(v any) bool {
	n, ok := v.(json.Number)
	if !ok {
		return false
	}
	f, err := n.Float64()
	return err == nil && f == math.Trunc(f)
}
