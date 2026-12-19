package tasks

// proseStyle is a note on good writing in the output language, written in that language and put at the end of a
// system prompt: a small model follows Dutch word order and idiom better when it is told in Dutch.
var proseStyle = map[string]string{
	"nl": "\nSchrijf in gewoon, correct Nederlands, zoals een Nederlander het zou zeggen: korte, hele zinnen, het werkwoord " +
		"op de goede plek, geen Engelse woorden en geen letterlijk vertaalde uitdrukkingen.",
}

// Sampling for texts that report facts. The model's own defaults (0.7 with a presence penalty) push it off words it
// has used before, which in a summary means off the right word and into a wrong or invented one.
const factTemp = 0.2
