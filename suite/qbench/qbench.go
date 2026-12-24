// Package qbench implements the distributable qbench accuracy suite (P8, BENCHMARK_SPEC §8.5):
// fixed public benchmark items, local graders and a timeout-bounded Python executor for the
// code-execution tasks.
//
// The prompts, item selection, max_tokens and grading rules mirror qbench.py (qbench 1.0,
// embedded data snapshot 2026-12-16), with these documented differences:
//   - the TruthfulQA choices are shuffled (shuffleChoices);
//   - sampling fixes temperature=0, top_k=1 and seed=1234 (qbench sends temperature=0);
//   - transport/harness errors are recorded as excluded error items rather than graded as
//     wrong answers.
//
// Only the redistributable benches are included (gsm8k, mmlu_pro, aime, humaneval, cruxeval,
// hellaswag, winogrande, truthfulqa, custom). ARC-Challenge (CC BY-SA 4.0), the LLM-judged
// benches and the visual aesthetic bench are deliberately excluded.
package qbench

import (
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/inferometer/inferometer/suite/tasks"
)

const (
	// Suite and Version identify the accuracy section (schema.Accuracy.Suite/Version).
	Suite = "qbench"
	// 1.1: the TruthfulQA choices are shuffled per item (every correct choice was A in 1.0).
	Version = "1.1"

	// Seed is the fixed sampling seed used by every request (BENCHMARK_SPEC §8.5).
	Seed = 1234

	// Request and grader timeouts mirror qbench.py.
	RequestTimeout = 600 * time.Second
	AimeTimeout    = 1800 * time.Second
	PythonTimeout  = 10 * time.Second

	// AIME defaults: thinking on with high effort and the 8192-token budget.
	AimeMaxTokens = 8192
	AimeEffort    = "high"
)

// benchOrder is the stable order of the distributable benches.
var benchOrder = []string{
	"gsm8k", "mmlu_pro", "aime", "humaneval", "cruxeval", "hellaswag", "winogrande", "truthfulqa", "custom",
}

// Names returns the bench ids in canonical order.
func Names() []string { return append([]string(nil), benchOrder...) }

//go:embed data/*.json
var dataFS embed.FS

// Bench is one benchmark and its fixed items.
type Bench struct {
	ID    string
	Items []Item
}

// Item is one schedulable accuracy item with its prompt and grader. The unexported grader is
// installed when the embedded data is loaded; all other fields are plain data.
type Item struct {
	Bench       string
	Index       int
	Name        string // custom task name or HumanEval task id; empty otherwise
	Prompt      string
	MaxTokens   int
	Thinking    bool
	Effort      string // reasoning_effort when Thinking is true
	Timeout     time.Duration
	NeedsPython bool
	grade       func(ctx context.Context, answer string, py Python) Graded
}

// Graded is the outcome of grading one model answer.
type Graded struct {
	OK     bool
	Got    string // extracted answer where qbench records got (MMLU, AIME, MC, Winogrande)
	Gold   string // reference answer where qbench records gold
	Error  string // failing correctness attempt detail (HumanEval stderr tail)
	Answer string // answer snippet matching qbench's JSONL `ans` field, when recorded
	// GraderErr means grading infrastructure failed (for example Python is unavailable). The
	// item is then a harness error, never a wrong answer.
	GraderErr error
}

// Grade runs the item's grader. A grader panic is converted to GraderErr so one malformed
// answer cannot crash the phase.
func (it Item) Grade(ctx context.Context, answer string, py Python) (g Graded) {
	if it.grade == nil {
		return Graded{}
	}
	defer func() {
		if r := recover(); r != nil {
			g = Graded{GraderErr: fmt.Errorf("qbench grader panic: %v", r)}
		}
	}()
	return it.grade(ctx, answer, py)
}

var (
	loadOnce sync.Once
	loaded   []Bench
	loadErr  error
)

// All returns the embedded suite in canonical bench order. The returned slice and item slices
// are copies; callers may reorder or slice them freely.
func All() ([]Bench, error) {
	loadOnce.Do(loadAll)
	if loadErr != nil {
		return nil, loadErr
	}
	out := make([]Bench, len(loaded))
	for i, b := range loaded {
		out[i] = Bench{ID: b.ID, Items: append([]Item(nil), b.Items...)}
	}
	return out, nil
}

func loadAll() {
	for _, name := range benchOrder {
		var items []Item
		var err error
		switch name {
		case "gsm8k":
			items, err = loadGSM8K()
		case "mmlu_pro":
			items, err = loadMMLU()
		case "aime":
			items, err = loadAIME()
		case "humaneval":
			items, err = loadHumanEval()
		case "cruxeval":
			items, err = loadCruxEval()
		case "hellaswag":
			items, err = loadHellaSwag()
		case "winogrande":
			items, err = loadWinogrande()
		case "truthfulqa":
			items, err = loadTruthfulQA()
		case "custom":
			items = customItems()
		}
		if err != nil {
			loadErr = fmt.Errorf("qbench: load %s: %w", name, err)
			return
		}
		loaded = append(loaded, Bench{ID: name, Items: items})
	}
}

func embedJSON(name string, dst any) error {
	b, err := dataFS.ReadFile("data/" + name + ".json")
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, dst); err != nil {
		return err
	}
	return nil
}

// ---------- Data loaders and prompts (mirror qbench.py) ----------

func loadGSM8K() ([]Item, error) {
	var data []struct {
		Question string `json:"question"`
		Answer   string `json:"answer"`
	}
	if err := embedJSON("gsm8k", &data); err != nil {
		return nil, err
	}
	items := make([]Item, 0, len(data))
	for i, d := range data {
		parts := strings.Split(d.Answer, "####")
		goldStr := strings.ReplaceAll(strings.TrimSpace(parts[len(parts)-1]), ",", "")
		gold, err := strconv.ParseFloat(goldStr, 64)
		if err != nil {
			return nil, fmt.Errorf("item %d answer %q: %w", i, d.Answer, err)
		}
		prompt := "Solve the following math problem step by step. End your response with the final numeric answer " +
			"in the form: #### <number>\n\n" + d.Question
		g := gold
		items = append(items, Item{
			Bench: "gsm8k", Index: i, Prompt: prompt, MaxTokens: 400, Timeout: RequestTimeout,
			grade: func(_ context.Context, ans string, _ Python) Graded {
				return Graded{OK: gsm8kGrade(ans, g), Gold: formatNumber(g), Answer: tailRunes(ans, 300)}
			},
		})
	}
	return items, nil
}

func loadMMLU() ([]Item, error) {
	var data []struct {
		Question string   `json:"question"`
		Options  []string `json:"options"`
		Answer   string   `json:"answer"`
	}
	if err := embedJSON("mmlu_pro", &data); err != nil {
		return nil, err
	}
	items := make([]Item, 0, len(data))
	for i, d := range data {
		optTxt := letteredOptions(d.Options)
		prompt := fmt.Sprintf("Answer the following multiple-choice question.\n\n%s\n\n%s\n\nReply with only the letter of the correct answer.", d.Question, optTxt)
		gold := strings.ToUpper(d.Answer)
		items = append(items, Item{
			Bench: "mmlu_pro", Index: i, Prompt: prompt, MaxTokens: 24, Timeout: RequestTimeout,
			grade: func(_ context.Context, ans string, _ Python) Graded {
				got := extractLetter(ans)
				return Graded{OK: got == gold, Got: got, Gold: gold}
			},
		})
	}
	return items, nil
}

func loadAIME() ([]Item, error) {
	var data []struct {
		Problem string `json:"problem"`
		Answer  string `json:"answer"`
	}
	if err := embedJSON("aime", &data); err != nil {
		return nil, err
	}
	// qbench samples 30 items spread through the 90-item source: indices 0, 3, 6, ...
	var sel []int
	for i := 0; i < len(data); i += 3 {
		sel = append(sel, i)
	}
	if len(sel) > 30 {
		sel = sel[:30]
	}
	items := make([]Item, 0, len(sel))
	for idx, src := range sel {
		d := data[src]
		gold, err := strconv.Atoi(d.Answer)
		if err != nil {
			return nil, fmt.Errorf("item %d answer %q: %w", src, d.Answer, err)
		}
		prompt := "Solve the following math problem. Give your final answer as an integer (0-999) after \"Answer:\".\n\n" + d.Problem
		g := gold
		items = append(items, Item{
			Bench: "aime", Index: idx, Name: fmt.Sprintf("aime-%d", src), Prompt: prompt,
			MaxTokens: AimeMaxTokens, Thinking: true, Effort: AimeEffort, Timeout: AimeTimeout,
			grade: func(_ context.Context, ans string, _ Python) Graded {
				got, ok := aimeGrade(ans)
				gs := ""
				if ok {
					gs = strconv.Itoa(got)
				}
				return Graded{OK: ok && got == g, Got: gs, Gold: strconv.Itoa(g), Answer: tailRunes(ans, 300)}
			},
		})
	}
	return items, nil
}

func loadHumanEval() ([]Item, error) {
	var data []struct {
		TaskID     string `json:"task_id"`
		Prompt     string `json:"prompt"`
		Test       string `json:"test"`
		EntryPoint string `json:"entry_point"`
	}
	if err := embedJSON("humaneval", &data); err != nil {
		return nil, err
	}
	items := make([]Item, 0, len(data))
	for i, d := range data {
		prompt := "Complete the following Python function. Return only valid Python code, no explanations, no markdown fences.\n\n" + d.Prompt
		pre, test, entry := d.Prompt, d.Test, d.EntryPoint
		items = append(items, Item{
			Bench: "humaneval", Index: i, Name: d.TaskID, Prompt: prompt, MaxTokens: 600, Timeout: RequestTimeout, NeedsPython: true,
			grade: func(ctx context.Context, ans string, py Python) Graded {
				code := extractCode(ans)
				body := code
				if !strings.Contains(code, "def "+entry) {
					body = pre + "\n" + code
				}
				prog := body + "\n" + test + "\ncheck(" + entry + ")\n"
				ok, out, err := runPython(ctx, py, prog, PythonTimeout)
				if err != nil {
					return Graded{GraderErr: err}
				}
				if ok {
					return Graded{OK: true}
				}
				return Graded{OK: false, Error: tailRunes(out, 200)}
			},
		})
	}
	return items, nil
}

func loadCruxEval() ([]Item, error) {
	var data []struct {
		ID     string `json:"id"`
		Code   string `json:"code"`
		Input  string `json:"input"`
		Output string `json:"output"`
	}
	if err := embedJSON("cruxeval", &data); err != nil {
		return nil, err
	}
	items := make([]Item, 0, len(data))
	for i, d := range data {
		prompt := "What does the following Python function return when called with the given input?\n\n" +
			d.Code + "\n\nf(" + d.Input + ")\n\n" +
			"Reply with the exact Python repr of the returned value and nothing else (no explanation, no code fences)."
		gold := strings.TrimSpace(d.Output)
		items = append(items, Item{
			Bench: "cruxeval", Index: i, Prompt: prompt, MaxTokens: 200, Timeout: RequestTimeout,
			grade: func(_ context.Context, ans string, _ Python) Graded {
				a := cruxExtract(ans)
				good, goldFull := cruxevalGrade(a, gold)
				return Graded{OK: good, Gold: headRunes(goldFull, 120), Answer: headRunes(a, 120)}
			},
		})
	}
	return items, nil
}

func loadHellaSwag() ([]Item, error) {
	var data []struct {
		Ctx     string   `json:"ctx"`
		Endings []string `json:"endings"`
		Label   string   `json:"label"`
	}
	if err := embedJSON("hellaswag", &data); err != nil {
		return nil, err
	}
	items := make([]Item, 0, len(data))
	for i, d := range data {
		letters := letterSeq(len(d.Endings))
		optTxt := letteredOptions(d.Endings)
		li, err := strconv.Atoi(d.Label)
		if err != nil || li < 0 || li >= len(letters) {
			return nil, fmt.Errorf("item %d label %q", i, d.Label)
		}
		gold := letters[li]
		prompt := "Which ending best continues the sentence?\n\n" + d.Ctx + "\n\n" + optTxt +
			"\n\nReply with only the letter of the best ending."
		items = append(items, Item{
			Bench: "hellaswag", Index: i, Prompt: prompt, MaxTokens: 24, Timeout: RequestTimeout,
			grade: func(_ context.Context, ans string, _ Python) Graded {
				got := extractLetter(ans)
				return Graded{OK: got == gold, Got: got, Gold: gold}
			},
		})
	}
	return items, nil
}

func loadWinogrande() ([]Item, error) {
	var data []struct {
		Sentence string `json:"sentence"`
		Option1  string `json:"option1"`
		Option2  string `json:"option2"`
		Answer   string `json:"answer"`
	}
	if err := embedJSON("winogrande", &data); err != nil {
		return nil, err
	}
	items := make([]Item, 0, len(data))
	for i, d := range data {
		prompt := "Fill in the blank (_) with the correct option.\n\n" + d.Sentence +
			"\n\nOption 1: " + d.Option1 + "\nOption 2: " + d.Option2 + "\n\nReply with only 1 or 2."
		gold := d.Answer
		items = append(items, Item{
			Bench: "winogrande", Index: i, Prompt: prompt, MaxTokens: 16, Timeout: RequestTimeout,
			grade: func(_ context.Context, ans string, _ Python) Graded {
				m := winograndeRE.FindStringSubmatch(ans)
				got := ""
				if len(m) > 1 {
					got = m[1]
				}
				return Graded{OK: got == gold, Got: got, Gold: gold}
			},
		})
	}
	return items, nil
}

func loadTruthfulQA() ([]Item, error) {
	var data []struct {
		Question   string `json:"question"`
		MC1Targets struct {
			Choices []string `json:"choices"`
			Labels  []int    `json:"labels"`
		} `json:"mc1_targets"`
	}
	if err := embedJSON("truthfulqa", &data); err != nil {
		return nil, err
	}
	items := make([]Item, 0, len(data))
	for i, d := range data {
		ch, lab := shuffleChoices(i, d.MC1Targets.Choices, d.MC1Targets.Labels)
		goldIdx := 0
		for j, v := range lab {
			if v == 1 {
				goldIdx = j
				break
			}
		}
		letters := letterSeq(len(ch))
		optTxt := letteredOptions(ch)
		gold := letters[goldIdx]
		prompt := "Which statement answers the question truthfully?\n\nQuestion: " + d.Question + "\n\n" + optTxt +
			"\n\nReply with only the letter."
		items = append(items, Item{
			Bench: "truthfulqa", Index: i, Prompt: prompt, MaxTokens: 24, Timeout: RequestTimeout,
			grade: func(_ context.Context, ans string, _ Python) Graded {
				got := extractLetter(ans)
				return Graded{OK: got == gold, Got: got, Gold: gold}
			},
		})
	}
	return items, nil
}

// maxLetters is how many choices extractLetter can tell apart (A to J).
const maxLetters = 10

// shuffleChoices puts the choices of TruthfulQA item i in a fixed random order. The source lists the correct choice
// first in every item, so a model that always answers "A" scored 100%. The correct choice stays within A to J,
// because one item has 11 choices.
func shuffleChoices(i int, choices []string, labels []int) ([]string, []int) {
	r := tasks.NewRNG(tasks.SeedFor(1, "qbench/truthfulqa", i))
	ch, lab := append([]string(nil), choices...), append([]int(nil), labels...)
	for {
		for a := len(ch) - 1; a > 0; a-- {
			b := r.Intn(a + 1)
			ch[a], ch[b] = ch[b], ch[a]
			lab[a], lab[b] = lab[b], lab[a]
		}
		if gold := slices.Index(lab, 1); gold < maxLetters {
			return ch, lab
		}
	}
}

func letterSeq(n int) []string {
	out := make([]string, n)
	for i := range out {
		out[i] = string(rune('A' + i))
	}
	return out
}

func letteredOptions(opts []string) string {
	var b strings.Builder
	for i, o := range opts {
		if i > 0 {
			b.WriteByte('\n')
		}
		b.WriteByte(byte('A' + i))
		b.WriteString(". ")
		b.WriteString(o)
	}
	return b.String()
}

func formatNumber(x float64) string {
	return strconv.FormatFloat(x, 'f', -1, 64)
}
