package lang

import "testing"

func TestGuess(t *testing.T) {
	cases := map[string]string{
		"De gemeente heeft besloten dat het nieuwe zwembad niet voor de zomer open gaat.": "nl",
		"The council has decided that the new pool will not open before the summer.":      "en",
		"Der Rat hat beschlossen, dass das neue Bad nicht vor dem Sommer öffnet.":         "de",
		"Le conseil a décidé que la nouvelle piscine ne sera pas ouverte pour l'été.":     "fr",
	}
	for text, want := range cases {
		if got := Detect(text); got != want {
			t.Errorf("%q: got %s, want %s", text, got, want)
		}
	}
	if n, ok := Name("nl-BE"); !ok || n != "Dutch" {
		t.Errorf("Name(nl-BE) = %s %v", n, ok)
	}
}
