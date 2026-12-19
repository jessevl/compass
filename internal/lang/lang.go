// Package lang guesses the language of a text from its most common short words and names languages for prompts.
package lang

import (
	"strings"
	"unicode"
)

var stop = map[string]string{
	"en": "the a an and of is that on to in for with not are by at from it was be has have this you i we they will",
	"nl": "de het een en van is dat op te in voor met niet zijn door bij naar ook om er maar nog wel aan je ik we wij u dit die",
	"de": "der die das und ist nicht ein eine zu den von mit sich des auf für im dem auch es an als ich sie wir wird",
	"fr": "le la les et est un une des du en que qui pas pour dans sur au avec ce il elle nous vous sont aux",
	"es": "el la los las y es un una de que en no por con para se del al lo como su pero más",
	"it": "il lo la gli le e è un una di che in non per con da del della sono si ma come anche",
	"pt": "o a os as e é um uma de que em não por com para do da dos das se mais como",
	"sv": "och att det som en på är av för med till den inte har de jag om ett var men",
	"da": "og at det som en på er af for med til den ikke har de jeg om et var men",
	"nb": "og at det som en på er av for med til den ikke har de jeg om et var men",
	"pl": "i w nie na się z do że to jest jak o co ale po od za tak",
}

var words map[string]map[string]bool

func init() {
	words = map[string]map[string]bool{}
	for l, s := range stop {
		m := map[string]bool{}
		for _, w := range strings.Fields(s) {
			m[w] = true
		}
		words[l] = m
	}
}

// Guess returns the most likely language code and how sure it is (the share of stop-word hits that went to it).
// Unknown or very short text gives ("", 0).
func Guess(text string) (string, float64) {
	counts := map[string]int{}
	total := 0
	n := 0
	for _, w := range strings.FieldsFunc(strings.ToLower(text), func(r rune) bool { return !unicode.IsLetter(r) }) {
		n++
		if n > 3000 {
			break
		}
		hit := false
		for l, m := range words {
			if m[w] {
				counts[l]++
				hit = true
			}
		}
		if hit {
			total++
		}
	}
	best, bc := "", 0
	for _, l := range order {
		if counts[l] > bc {
			best, bc = l, counts[l]
		}
	}
	if bc < 2 {
		return "", 0
	}
	return best, float64(bc) / float64(total)
}

// order breaks ties between languages that share words: the first one listed wins.
var order = []string{"en", "nl", "de", "fr", "es", "it", "pt", "sv", "da", "nb", "pl"}

// Detect returns a language code, English when nothing is clear.
func Detect(text string) string {
	if l, _ := Guess(text); l != "" {
		return l
	}
	return "en"
}

var names = map[string]string{
	"en": "English", "nl": "Dutch", "de": "German", "fr": "French", "es": "Spanish", "it": "Italian",
	"pt": "Portuguese", "sv": "Swedish", "da": "Danish", "nb": "Norwegian", "no": "Norwegian", "nn": "Norwegian",
	"pl": "Polish", "fi": "Finnish", "cs": "Czech", "sk": "Slovak", "hu": "Hungarian", "ro": "Romanian",
	"el": "Greek", "tr": "Turkish", "ru": "Russian", "uk": "Ukrainian", "ja": "Japanese", "zh": "Chinese",
	"ko": "Korean", "ar": "Arabic", "he": "Hebrew", "hi": "Hindi", "id": "Indonesian", "vi": "Vietnamese",
	"th": "Thai", "fy": "Frisian", "ca": "Catalan", "hr": "Croatian", "sl": "Slovenian", "bg": "Bulgarian",
	"et": "Estonian", "lv": "Latvian", "lt": "Lithuanian",
}

// Primary reduces a BCP-47 tag to its lower-case primary subtag ("nl-BE" → "nl").
func Primary(tag string) string {
	tag = strings.ToLower(strings.TrimSpace(tag))
	if i := strings.IndexAny(tag, "-_"); i >= 0 {
		tag = tag[:i]
	}
	return tag
}

// Name is the English name of a language code; ok is false for a code Compass does not write.
func Name(code string) (string, bool) {
	n, ok := names[Primary(code)]
	return n, ok
}
