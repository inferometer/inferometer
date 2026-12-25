// Package stories holds what every decode test asks the model to write (BENCHMARK_SPEC §5): a new story, whatever the length of the
// context in front of it, so that decode is measured on the same kind of text everywhere.
//
// Everyone gets the same requests in the same order, so two runs of one setup write the same text. The reps of a test use different
// ones, because a drafter that learns from earlier replies would draft a second, identical one far better than the first.
//
// A request only names the subject. Given the beginning of a story to go on with, small models copy it or fall into a loop, which a
// drafter guesses far too well. Changing a request changes what decode measures and needs a suite MAJOR bump (§12).
package stories

var subjects = []string{
	"a man who carries a sack of potatoes up the stairs of his building and finds a door open that has always been shut",
	"a woman who waits at a ferry office because the last boat has turned back and nobody will say why",
	"a boy who helps his uncle with eleven beehives on the roof of an old post office while the square below is being dug up",
	"a museum guard who is mending a stuffed heron after closing time when a broken clock in the next room starts to tick",
	"two friends whose van breaks down beside a field of cork trees, and the farmer who takes the engine apart",
	"a tenant who receives a thick letter from Montevideo for somebody who has never lived there",
	"a school that moves into a brewery for the winter because the river has frozen and only the brewery has coal",
	"an orchestra that has lost its luggage, told by the player of the triangle, who waits forty-one minutes for her first note",
}

// Count is how many different stories there are.
func Count() int { return len(subjects) }

// Request asks for story i, starting over after the last one. The story is far longer than any decode test lets the model write.
func Request(i int) string {
	return "Write a short story of about 1000 words about " + subjects[i%len(subjects)] + ". " +
		"Use plain paragraphs only: no title, no headings, no lists. Start directly with the first sentence of the story."
}

// After is Request(i) for the end of a long text that has nothing to do with it.
func After(i int) string {
	return "\n\n* * *\n\nThe text above ends here. You do not need it for this task:\n\n" + Request(i)
}
