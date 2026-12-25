// Package textspeed holds the fixed prompts of the speed-by-kind-of-text test (BENCHMARK_SPEC §6.7). Everyone gets the
// same prompts: changing one changes what the test measures and needs a suite MAJOR bump (§12).
package textspeed

import "github.com/inferometer/inferometer/schema"

// GenTokens is the length of each reply. Every prompt asks for far more, so a model that follows it is cut off here
// and does not have to be forced past its natural end, where it would write repetitive text.
const GenTokens = 256

// Prompt is the request for one kind of text.
type Prompt struct {
	Kind string // schema.Text*
	Text string
}

// Prompts returns the prompts in the order they run.
func Prompts() []Prompt {
	return []Prompt{
		{schema.TextProse, "Write a short story of about 1000 words about a lighthouse keeper who finds a locked wooden box on the beach after a storm. " +
			"Use plain paragraphs only: no title, no headings, no lists. Start directly with the first sentence of the story."},
		{schema.TextCode, "Write a Python module of about 300 lines that manages the stock of a small shop in memory. It has a class for a product, " +
			"a class for a stock movement and a class for the inventory, with methods to add, remove, move, search, sort and report, " +
			"input checks, type hints and docstrings. After the classes, write a unit test for every method. " +
			"Output only the code, without any explanation. Start directly with the first line of the code."},
		{schema.TextJSON, "Output a JSON array of 40 made-up library books. Every element is an object with exactly these keys: " +
			"\"id\" (integer), \"title\" (string), \"author\" (string), \"year\" (integer), \"genre\" (string), \"pages\" (integer), " +
			"\"available\" (boolean) and \"tags\" (array of three strings). Indent with two spaces. " +
			"Output only the JSON, without any explanation. Start directly with the character [."},
	}
}
