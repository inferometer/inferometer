// Package passages holds the texts that every decode test lets the model continue (BENCHMARK_SPEC §5).
//
// Everyone gets the same passages in the same order, so two runs of one setup write the same text. The reps of a test use different
// ones, because a drafter that learns from earlier replies would draft a second, identical one far better than the first: seen with llama.cpp, 79 tok/s for a new text and over 800 for one
// it had written before. For the same reason every context length has passages of its own. At a depth, the passage is the end of the long
// prompt, so that the reply is the same kind of text at every context length.
//
// They come from little-known novels and from public reports (see ../corpus/SOURCES.md). Changing one changes what decode measures and needs a
// suite MAJOR bump (§12).
package passages

import (
	_ "embed"
	"strings"
)

//go:embed passages.txt
var file string

var texts = strings.Split(strings.TrimSuffix(file, "\n"), "\n=====\n")

// Count is how many different passages there are.
func Count() int { return len(texts) }

// Text returns passage i, starting over after the last one. It ends inside a sentence.
func Text(i int) string { return texts[i%len(texts)] }
