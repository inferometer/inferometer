// Package longtasks holds the three long tasks of suite 2 (BENCHMARK_SPEC §8.2) and their graders. A task is a row of rounds
// that are asked one after another. Every task begins with one worked example, and every round carries the right state
// itself, so a slip stays in its round.
//
// The prompts and the grading are those of the prototype the tasks were measured with (six.py, "six-4"); data.json was
// written by it. Changing either needs a suite MAJOR bump. Replies are untrusted: they are read with bounded patterns, and
// the programs in them run only in the small simulator of sim.go.
package longtasks

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"sync"
)

// The tasks. IDs is the order in which they are listed.
const (
	Faults  = "faults"  // find and repair three wrong lines in each of twelve programs
	Boxes   = "boxes"   // play a card game whose rules change on the way
	Cheaper = "cheaper" // make eight slow programs cheaper, with a second try for each
)

var IDs = []string{Faults, Boxes, Cheaper}

// MaxReplyBytes is how much of a reply the graders read, and what a run document may hold. The longest reply measured had
// 4,812 bytes; the largest limit is 1,600 tokens.
const MaxReplyBytes = 16384

// Message is one chat message.
type Message struct{ Role, Content string }

// Rounds is the number of rounds of a task (0 = unknown task).
func Rounds(id string) int {
	switch id {
	case Faults:
		return len(load().Faults.Programs)
	case Boxes:
		return len(load().Boxes.Turns) - 1 // the first turn is the worked example
	case Cheaper:
		return 2 * len(load().Cheaper.Programs)
	}
	return 0
}

// MaxTokens is the token limit of each reply of a task.
func MaxTokens(id string) int {
	return map[string]int{Faults: 1333, Boxes: 1600, Cheaper: 1000}[id]
}

// Messages is the conversation of a round (from 0). Only the second try at a program of "cheaper" depends on what the model
// wrote: previous is its reply to the round before ("" when there was none).
func Messages(id string, round int, previous string) []Message {
	user := func(s string) Message { return Message{"user", s} }
	model := func(s string) Message { return Message{"assistant", s} }
	d := load()
	switch id {
	case Faults:
		return []Message{user(d.Faults.Example[0]), model(d.Faults.Example[1]), user(d.Faults.Programs[round].Ask)}
	case Boxes:
		var ms []Message
		for _, t := range d.Boxes.Turns[:round+1] {
			ms = append(ms, user(t.Ask), model(t.Right))
		}
		return append(ms, user(d.Boxes.Turns[round+1].Ask))
	case Cheaper:
		ms := []Message{user(d.Cheaper.Example[0]), model(d.Cheaper.Example[1]), user(d.Cheaper.Programs[round/2].Ask)}
		if round%2 == 1 {
			shown, next := secondTry(round/2, clip(previous))
			ms = append(ms, model(shown), user(next))
		}
		return ms
	}
	return nil
}

// Reply is the answer to one round. Missing: none came back, so the round does not count.
type Reply struct {
	Text    string
	Missing bool
}

// NotCounted is the value of a round without points: its reply is missing, or it is the second try after a missing first.
const NotCounted = -1

// Points returns 0 to 1 for every round of a task, or NotCounted. Rounds beyond the end of replies are not counted.
func Points(id string, replies []Reply) []float64 {
	out := make([]float64, Rounds(id))
	for i := range out {
		out[i] = NotCounted
		if i >= len(replies) || replies[i].Missing {
			continue
		}
		text := clip(replies[i].Text)
		switch id {
		case Faults:
			out[i] = gradeFaults(i, text)
		case Boxes:
			out[i] = gradeBoxes(i, text)
		case Cheaper:
			if i%2 == 0 {
				out[i] = cheaperPoints(i/2, text)
			} else if out[i-1] != NotCounted { // the second try can only add
				out[i] = math.Max(out[i-1], cheaperPoints(i/2, text))
			}
		}
	}
	return out
}

// MaxMissing is how many rounds of a task may be without points while the task still has a score.
const MaxMissing = 1

// Score is a task's result from 0 to 100: the mean of its counted rounds. ok is false when more than MaxMissing are missing.
func Score(points []float64) (score float64, ok bool) {
	sum, n := 0.0, 0
	for _, p := range points {
		if p != NotCounted {
			sum += p
			n++
		}
	}
	if n == 0 || len(points)-n > MaxMissing {
		return 0, false
	}
	return 100 * sum / float64(n), true
}

// Total is the score of the long tasks: the mean of the three. ok is false when one of them has none.
func Total(scores map[string]float64) (total float64, ok bool) {
	for _, id := range IDs {
		s, has := scores[id]
		if !has {
			return 0, false
		}
		total += s / float64(len(IDs))
	}
	return total, true
}

// Reference is a reply that gets all points of a round, for tests and fake engines.
func Reference(id string, round int) string {
	d := load()
	switch id {
	case Faults:
		p := d.Faults.Programs[round]
		var s []string
		for _, i := range p.Wrong {
			s = append(s, fmt.Sprintf("FIX %d: %s", i+1, p.Good[i]))
		}
		return strings.Join(s, "\n")
	case Boxes:
		return d.Boxes.Turns[round+1].Right
	case Cheaper:
		return "```\n" + d.Cheaper.Programs[round/2].Best + "\n```"
	}
	return ""
}

// clip keeps the end of an overlong reply, like the client does before the upload.
func clip(s string) string {
	if len(s) > MaxReplyBytes {
		s = s[len(s)-MaxReplyBytes:]
	}
	return s
}

// ---------- data ----------

//go:embed data.json
var dataJSON []byte

type dataset struct {
	Cheaper struct {
		Example  [2]string        `json:"example"`
		Programs []cheaperProgram `json:"programs"`
	} `json:"cheaper"`
	Faults struct {
		Example  [2]string       `json:"example"`
		Programs []faultyProgram `json:"programs"`
	} `json:"faults"`
	Boxes struct {
		Start state  `json:"start"`
		Turns []turn `json:"turns"`
	} `json:"boxes"`
}

// load reads the data and runs the right programs once, which gives the expected results.
var load = sync.OnceValue(func() *dataset {
	d := &dataset{}
	if err := json.Unmarshal(dataJSON, d); err != nil {
		panic("longtasks: " + err.Error())
	}
	for i := range d.Cheaper.Programs {
		p := &d.Cheaper.Programs[i]
		p.want, p.slowCost = p.tests.expect(p.Slow)
		_, p.bestCost = p.tests.expect(p.Best)
	}
	for i := range d.Faults.Programs {
		p := &d.Faults.Programs[i]
		p.want, _ = p.tests.expect(strings.Join(p.Good, "\n"))
	}
	st := d.Boxes.Start
	for i := range d.Boxes.Turns {
		t := &d.Boxes.Turns[i]
		t.before = st
		for k := range t.Cards {
			c := &t.Cards[k]
			c.place = i*len(t.Cards) + k + 1
			st = play(st, *c, t.Rules)
			c.after = st
		}
	}
	return d
})
