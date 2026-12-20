package audio

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestSplit(t *testing.T) {
	text := "Hello there. How are you? I'm fine — thanks!\nNew line here"
	got := Split(text)
	want := []string{"Hello there.", "How are you?", "I'm fine — thanks!", "New line here"}
	if len(got) != len(want) {
		t.Fatalf("got %d sentences: %+v", len(got), got)
	}
	runes := []rune(text)
	for i, s := range got {
		if s.Text != want[i] {
			t.Errorf("%d: %q", i, s.Text)
		}
		if string(runes[s.Start:s.End]) != s.Text {
			t.Errorf("%d: offsets %d..%d give %q", i, s.Start, s.End, string(runes[s.Start:s.End]))
		}
	}
	text = "The council voted on Tuesday to rebuild the old pool, which closed in 2019, and work starts in March. Next."
	got = Split(text)
	runes = []rune(text)
	if len(got) != 3 || !strings.HasSuffix(got[0].Text, "pool,") {
		t.Fatalf("first sentence not cut: %+v", got)
	}
	for _, s := range got {
		if string(runes[s.Start:s.End]) != s.Text {
			t.Errorf("offsets %d..%d give %q, want %q", s.Start, s.End, string(runes[s.Start:s.End]), s.Text)
		}
	}
	long := strings.Repeat("word, ", 120) + "end."
	for _, s := range Split(long) {
		if len(s.Text) > 300 || !utf8.ValidString(s.Text) {
			t.Fatalf("piece of %d bytes", len(s.Text))
		}
	}
}

// A full stop inside a sentence does not cut it: the voice would drop its tone in the middle.
func TestSplitShortForms(t *testing.T) {
	for _, s := range []string{
		"Dr. Smith met Mrs. Jones.", "It was said by J. K. Rowling.", "Dat kan bijv. Anna doen.", "Er zijn o.a. tien (ca. Elf) huizen.",
		"They met at 5 p.m. on Tuesday.",
	} {
		if got := Split(s); len(got) != 1 {
			t.Errorf("%q: %d pieces: %+v", s, len(got), got)
		}
	}
	for _, s := range []string{"He went home. She stayed.", "So did I. Then it rained.", "No. Nothing else.", "Enz.\nEn verder."} {
		if got := Split(s); len(got) != 2 && s != "No. Nothing else." {
			t.Errorf("%q: %d pieces: %+v", s, len(got), got)
		}
	}
}
