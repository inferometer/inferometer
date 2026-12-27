package upload

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/longtasks"
	"github.com/inferometer/inferometer/suite/tasks"
)

// The scrubber can change a reply after it was graded. The client's grades must be those of the uploaded text, which the server grades again.
func TestUploadedGradesMatchTheServer(t *testing.T) {
	run := goldenRun(t)
	run.SuiteVersion = schema.SuiteVersion
	run.Tasks = &schema.Tasks{Way: schema.WayChat}
	for i, it := range tasks.QuickItems() {
		ti := schema.TaskItem{Family: it.Family, Index: it.Index, Difficulty: it.Difficulty, Output: tasks.QuickReply(it), ClientCorrect: true}
		switch i % 5 {
		case 1:
			ti.Output = "/home/alice/models/x.gguf"
		case 2:
			ti.Output = "sk-test-123 " + ti.Output // the secret was the reason why it is wrong
		case 3:
			ti.Truncated = true
		}
		run.Tasks.Items = append(run.Tasks.Items, ti)
	}
	run.LongTasks = &schema.LongTasks{Way: schema.WayChat}
	for _, id := range longtasks.IDs {
		task := schema.LongTask{ID: id}
		for round := range longtasks.Rounds(id) {
			reply := longtasks.Reference(id, round)
			switch round {
			case 1:
				reply = strings.Repeat("k3y! ", 3200) + reply // over the limit when the secret is replaced
			case 2:
				reply = "alice at http://192.168.1.9:8080/v1"
			}
			task.Rounds = append(task.Rounds, schema.LongRound{Reply: reply, GenTokens: 1})
		}
		run.LongTasks.Tasks = append(run.LongTasks.Tasks, task)
	}
	out, _, err := Scrub(run, ScrubOptions{Username: "alice", Hostname: "rowing", HomeDir: "/home/alice", Secrets: []string{"sk-test-123", "k3y!"}})
	if err != nil {
		t.Fatal(err)
	}
	doc, err := Check(out)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(doc), "sk-test-123") {
		t.Error("the secret is still there")
	}
	var got schema.Run
	if err := json.Unmarshal(doc, &got); err != nil {
		t.Fatal(err)
	}
	right := 0
	for _, ti := range got.Tasks.Items {
		it, _ := tasks.ItemAt(2, ti.Family, ti.Index)
		ok, off := tasks.GradeQuick(it, ti.Output, ti.Truncated)
		if ok != ti.ClientCorrect || off != ti.OffForm {
			t.Errorf("%s/%d %q: client %v %v, server %v %v", ti.Family, ti.Index, ti.Output, ti.ClientCorrect, ti.OffForm, ok, off)
		}
		if ok {
			right++
		}
	}
	client := 0
	for _, s := range got.Tasks.Summary {
		client += s.Correct
	}
	if right < 240 || right > 360 || client != right {
		t.Errorf("%d right for the server, %d in the summary", right, client)
	}
	scores := map[string]float64{}
	for _, task := range got.LongTasks.Tasks {
		var replies []longtasks.Reply
		for _, r := range task.Rounds {
			replies = append(replies, longtasks.Reply{Text: r.Reply, Missing: r.Error != ""})
		}
		s, ok := longtasks.Score(longtasks.Points(task.ID, replies))
		if scores[task.ID] = s; !ok || task.ClientScore == nil || *task.ClientScore != s || s < 50 || s == 100 || !task.Rounds[1].Clipped {
			t.Errorf("%s: client %v, server %v, clipped %v", task.ID, task.ClientScore, s, task.Rounds[1].Clipped)
		}
	}
	if s, _ := longtasks.Total(scores); got.LongTasks.ClientScore == nil || *got.LongTasks.ClientScore != s {
		t.Errorf("total: client %v, server %v", got.LongTasks.ClientScore, s)
	}
}

// Suite 1.x documents keep the old rules: their grade is history.
func TestScrubKeepsSuite1Tasks(t *testing.T) {
	run := goldenRun(t)
	run.SuiteVersion = "1.9"
	run.Tasks = &schema.Tasks{
		Items:   []schema.TaskItem{{Family: "trace", Index: 0, Output: "x // 2", ClientCorrect: true}},
		Summary: map[string]schema.TaskSummary{"trace": {N: 1, Correct: 1}},
	}
	out, _, err := Scrub(run, ScrubOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !out.Tasks.Items[0].ClientCorrect || out.Tasks.Summary["trace"].Correct != 1 {
		t.Errorf("%+v", out.Tasks)
	}
}
