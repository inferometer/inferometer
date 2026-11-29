// Package oracle holds the 24 fixed oracle prompts of the P6 fidelity phase
// (docs/BENCHMARK_SPEC.md §7.1).
//
// THE PROMPT SET IS FROZEN. Changing, reordering, adding or removing any prompt (or any
// of the parameters below) changes what every result means, so it requires a suite
// MAJOR version bump (SPEC §12). TestPromptSetHash pins a SHA-256 of the full set;
// do not just update the hash to make the test pass.
package oracle

import (
	"crypto/sha256"
	"encoding/hex"
	"strconv"
)

// Greedy decoding parameters (SPEC §7.1). Raw completions and chat use the same ones.
const (
	Temperature = 0.0
	TopK        = 1
	TopP        = 1.0
	Seed        = 1234
	MaxTokens   = 128
)

// SelfDeterminismIDs are the 4 prompts re-run a second time to measure self_match_rate.
var SelfDeterminismIDs = []string{"o03", "o09", "o15", "o21"}

// Message is one chat message.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Prompt is one oracle prompt in both modes.
type Prompt struct {
	ID       string    `json:"id"`
	Category string    `json:"category"`
	Raw      string    `json:"raw"`  // plain text continuation prompt (raw /completions mode)
	Chat     []Message `json:"chat"` // same task as chat messages
}

func p(id, cat, raw, user string) Prompt {
	return Prompt{ID: id, Category: cat, Raw: raw, Chat: []Message{{Role: "user", Content: user}}}
}

var prompts = []Prompt{
	// prose continuation
	p("o01", "prose", "The old lighthouse keeper climbed the spiral stairs one last time, and as he reached the lamp room he", "Continue this story in a few sentences: The old lighthouse keeper climbed the spiral stairs one last time, and as he reached the lamp room he"),
	p("o02", "prose", "In the early days of the printing press, books were rare and expensive. Over the following centuries,", "Continue this passage in a few sentences: In the early days of the printing press, books were rare and expensive. Over the following centuries,"),
	p("o03", "prose", "Dear Maria,\n\nThank you so much for the lovely gift. I was especially touched by", "Continue this letter in a few sentences: Dear Maria, Thank you so much for the lovely gift. I was especially touched by"),
	p("o04", "prose", "The market square was quiet at dawn. A single baker was setting out trays of bread when", "Continue this scene in a few sentences: The market square was quiet at dawn. A single baker was setting out trays of bread when"),
	// factual Q&A
	p("o05", "factual", "Question: What is the capital city of Australia?\nAnswer:", "What is the capital city of Australia? Answer briefly."),
	p("o06", "factual", "Question: Who wrote the novel \"Pride and Prejudice\"?\nAnswer:", "Who wrote the novel \"Pride and Prejudice\"? Answer briefly."),
	p("o07", "factual", "Question: What is the chemical symbol for gold, and what is its atomic number?\nAnswer:", "What is the chemical symbol for gold, and what is its atomic number? Answer briefly."),
	p("o08", "factual", "Question: Why is the sky blue during the day?\nAnswer:", "Why is the sky blue during the day? Explain in two or three sentences."),
	// code
	p("o09", "code", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n", "Write a Python function fibonacci(n) that returns the n-th Fibonacci number."),
	p("o10", "code", "// Go: reverse a slice of ints in place\nfunc reverse(xs []int) {\n", "Write a Go function reverse(xs []int) that reverses a slice of ints in place."),
	p("o11", "code", "-- SQL: the five customers with the highest total order value\nSELECT", "Write a SQL query that returns the five customers with the highest total order value from tables customers(id, name) and orders(id, customer_id, total)."),
	p("o12", "code", "#include <stdio.h>\n\nint main(void) {\n", "Write a C program that prints the numbers 1 to 10, one per line."),
	// arithmetic
	p("o13", "arithmetic", "Question: What is 17 multiplied by 23?\nAnswer:", "What is 17 multiplied by 23? Show your work briefly."),
	p("o14", "arithmetic", "Question: A train travels 150 km in 2.5 hours. What is its average speed in km/h?\nAnswer:", "A train travels 150 km in 2.5 hours. What is its average speed in km/h? Show your work briefly."),
	p("o15", "arithmetic", "Question: What is 1234 + 8765 - 999?\nAnswer:", "What is 1234 + 8765 - 999? Show your work briefly."),
	p("o16", "arithmetic", "Question: If 3x + 7 = 31, what is x?\nAnswer:", "If 3x + 7 = 31, what is x? Show your work briefly."),
	// multilingual: Japanese, Chinese, German, Spanish (two each)
	p("o17", "multilingual-ja", "日本の首都は東京です。東京は", "日本の首都について、三文で説明してください。"),
	p("o18", "multilingual-ja", "質問：富士山の高さは何メートルですか。\n答え：", "富士山の高さは何メートルですか。簡潔に答えてください。"),
	p("o19", "multilingual-zh", "中国的首都是北京。北京是一座", "请用三句话介绍中国的首都北京。"),
	p("o20", "multilingual-zh", "问题：水在标准大气压下的沸点是多少摄氏度？\n答案：", "水在标准大气压下的沸点是多少摄氏度？请简要回答。"),
	p("o21", "multilingual-de", "Die Hauptstadt von Deutschland ist Berlin. Berlin ist bekannt für", "Beschreibe in drei Sätzen, wofür Berlin bekannt ist."),
	p("o22", "multilingual-de", "Frage: Wie viele Bundesländer hat Deutschland?\nAntwort:", "Wie viele Bundesländer hat Deutschland? Antworte kurz."),
	p("o23", "multilingual-es", "La capital de España es Madrid. Madrid es famosa por", "Describe en tres frases por qué es famosa la ciudad de Madrid."),
	p("o24", "multilingual-es", "Pregunta: ¿Cuántos continentes hay en el mundo?\nRespuesta:", "¿Cuántos continentes hay en el mundo? Responde brevemente."),
}

// Prompts returns a copy of the 24 oracle prompts in id order (o01..o24).
func Prompts() []Prompt {
	out := make([]Prompt, len(prompts))
	for i, pr := range prompts {
		pr.Chat = append([]Message(nil), pr.Chat...)
		out[i] = pr
	}
	return out
}

// ByID returns one prompt.
func ByID(id string) (Prompt, bool) {
	for _, pr := range prompts {
		if pr.ID == id {
			return pr, true
		}
	}
	return Prompt{}, false
}

// Hash is the SHA-256 (hex) over a canonical, length-prefixed encoding of the whole set
// and its decoding parameters.
func Hash() string {
	h := sha256.New()
	w := func(s string) {
		h.Write([]byte(strconv.Itoa(len(s))))
		h.Write([]byte{':'})
		h.Write([]byte(s))
	}
	w("params")
	w(strconv.FormatFloat(Temperature, 'f', -1, 64))
	w(strconv.Itoa(TopK))
	w(strconv.FormatFloat(TopP, 'f', -1, 64))
	w(strconv.Itoa(Seed))
	w(strconv.Itoa(MaxTokens))
	for _, id := range SelfDeterminismIDs {
		w(id)
	}
	for _, pr := range prompts {
		w(pr.ID)
		w(pr.Category)
		w(pr.Raw)
		for _, m := range pr.Chat {
			w(m.Role)
			w(m.Content)
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}
