package upload

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/suite/tasks"
)

// In the public runs 175 of 21,425 items were right for the client and wrong for the server: 169 because the client
// graded the whole reply and uploaded 2,048 bytes of it, 6 because scrubbing changed the text after grading. This
// builds such replies for every family and checks that both sides agree on the uploaded document.
func TestUploadedTaskGradesMatchTheServer(t *testing.T) {
	noise := []string{
		"",
		strings.Repeat("Step: a = a // 2, so we look at x // 3 again.\n", 120), // over 2,048 bytes, and "//"
		`We get \(\frac{a}{b}\) and /etc/passwd in /home/alice/models/x.gguf for alice at http://192.168.1.9:8080/v1` + "\n",
		strings.Repeat("long ", 4000), // over the 16,384-byte cap
	}
	run := goldenRun(t)
	run.SuiteVersion = schema.SuiteVersion
	run.Tasks = &schema.Tasks{ForbiddenTokens: []string{"<|im_end|>", "alice", "answer"}}
	want := 0
	for _, fam := range tasks.Names() {
		for _, it := range tasks.Items(2, fam, tasks.FixedPerFamily) {
			ti := schema.TaskItem{Family: fam, Index: it.Index, Difficulty: it.Difficulty}
			switch {
			case fam == "constraints":
				ti.Output = tasks.ConstraintsReference(it)
				want++
			case it.Index%5 == 4:
				ti.Output = noise[it.Index%len(noise)] + "Final answer: nope"
			case it.Index%2 == 0:
				ti.Output = noise[it.Index%len(noise)] + "Final answer: " + it.Answer
				want++
			default: // TeX around the value
				ti.Output = noise[it.Index%len(noise)] + "Final answer: " + it.Answer
				if fam == "arith_word" {
					ti.Output = noise[it.Index%len(noise)] + `Final answer: \(` + it.Answer + `\)`
				}
				want++
			}
			ti.Output, _ = tasks.ClipReply(ti.Output, schema.MaxTaskOutputBytes)
			run.Tasks.Items = append(run.Tasks.Items, ti)
		}
	}
	out, _, err := Scrub(run, ScrubOptions{Username: "alice", Hostname: "rowing"}) // both are also puzzle words
	if err != nil {
		t.Fatal(err)
	}
	doc, err := Check(out)
	if err != nil {
		t.Fatal(err)
	}
	var got schema.Run
	if err := json.Unmarshal(doc, &got); err != nil {
		t.Fatal(err)
	}
	server, client := 0, 0
	for _, ti := range got.Tasks.Items {
		it, _ := tasks.ItemAt(2, ti.Family, ti.Index)
		ok, _ := tasks.GradeReply(2, 0, it, ti.Output, got.Tasks.ForbiddenTokens)
		if ok != ti.ClientCorrect {
			t.Errorf("%s/%d: client %v, server %v", ti.Family, ti.Index, ti.ClientCorrect, ok)
		}
		if ok {
			server++
		}
		for _, leak := range []string{"/home/alice", "192.168.1.9", "/etc/"} {
			if strings.Contains(ti.Output, leak) {
				t.Errorf("%s/%d still contains %s", ti.Family, ti.Index, leak)
			}
		}
		if strings.Contains(ti.Output, "alice") && !strings.Contains(strings.ToLower(it.Prompt), "alice") {
			t.Errorf("%s/%d contains the login name", ti.Family, ti.Index)
		}
	}
	for _, s := range got.Tasks.Summary {
		client += s.Correct
	}
	if server != want || client != want {
		t.Errorf("correct replies: %d built, %d for the server, %d in the summary", want, server, client)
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
