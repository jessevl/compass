package tasks

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"compass/internal/llm"
)

// newsroom answers the three steps of the editor's note: the pick, the drafts in turn, and the check of each sentence
// (wrong when it holds one of the words in wrong). It keeps what it was asked.
type newsroom struct {
	pick   string
	drafts []string
	wrong  map[string]string // word in the sentence -> what is wrong
	writes []llm.Request
	picks  []llm.Request
}

func (n *newsroom) complete(_ context.Context, r llm.Request, onDelta func(string)) (llm.Result, error) {
	switch {
	case r.System == pickSystem:
		n.picks = append(n.picks, r)
		return llm.Result{Text: n.pick}, nil
	case r.System == checkSystem:
		_, text, _ := strings.Cut(r.User, "SENTENCE\n")
		for w, why := range n.wrong {
			if strings.Contains(text, w) {
				return llm.Result{Text: "WRONG: " + why}, nil
			}
		}
		return llm.Result{Text: "FINE"}, nil
	}
	n.writes = append(n.writes, r)
	return llm.Result{Text: n.drafts[min(len(n.writes), len(n.drafts))-1]}, nil
}

const coverInput = `{"date":"2026-12-13","lang":"en","stories":[
	{"n":1,"title":"Bridge closed","dek":"The old bridge in Eastport is closed for 3 months after a crack was found.","source":"Daily","told":4,
	 "facts":["Engineers found the crack on Monday. Lorries have to take the ferry until the repairs are done, the mayor says, and cyclists can cross by the new footbridge a little further on."]},
	{"n":2,"title":"New park","dek":"A park opens.","source":"Daily"},
	{"n":3,"title":"Rail strike","dek":"Rail staff stop work for a day.","source":"Post"},
	{"n":4,"title":"Museum finds sketch","dek":"A lost sketch turns up.","source":"Post"},
	{"n":5,"title":"Storks return","dek":"Storks breed in the city.","source":"Post"}]}`

const goodDraft = "[1] The old bridge in Eastport is closed after engineers found a crack.\n[1] Until it is repaired, lorries take the ferry.\n\n" +
	"[3] Rail staff stop work for a day.\n[2] A new park opens its gates.\n\n" +
	"Also in this edition: [5] storks breed in the city; [4] a museum finds a lost sketch."

func runNote(t *testing.T, n *newsroom) (string, string) {
	t.Helper()
	tk, _ := Get("cover")
	var streamed strings.Builder
	v, err := tk.Run(context.Background(), &Env{Complete: n.complete, OnText: func(d string) { streamed.WriteString(d) }}, json.RawMessage(coverInput))
	if err != nil {
		t.Fatal(err)
	}
	return asJSON(v), streamed.String()
}

func TestCoverPicksThenWrites(t *testing.T) {
	n := &newsroom{pick: "MAIN: 1\nNEXT: 3, 2\nALSO: 5, 4", drafts: []string{goodDraft}}
	got, streamed := runNote(t, n)
	want := `{"paragraphs":[[{"text":"The old bridge in Eastport is closed after engineers found a crack.","stories":[1]},` +
		`{"text":"Until it is repaired, lorries take the ferry.","stories":[1]}],` +
		`[{"text":"Rail staff stop work for a day.","stories":[3]},{"text":"A new park opens its gates.","stories":[2]}],` +
		`[{"text":"Also in this edition: storks breed in the city; a museum finds a lost sketch.","stories":[5,4]}]],"picked":[1,3,2,5,4]}`
	if got != want {
		t.Fatalf("got  %s\nwant %s", got, want)
	}
	if strings.Contains(streamed, "[") || strings.Count(streamed, "\n") != 2 {
		t.Errorf("streamed %q", streamed)
	}
	if len(n.writes) != 1 {
		t.Errorf("a clean draft was written %d times", len(n.writes))
	}
	if !strings.Contains(n.picks[0].User, "(4 sources)") {
		t.Errorf("the pick does not see how many sources tell a story: %s", n.picks[0].User)
	}
	// The writer sees the facts of the stories it writes about at length, and the grammar gives each sentence its story.
	w := n.writes[0]
	if !strings.Contains(w.User, "take the ferry") || !strings.Contains(w.Grammar, `"[1] " sent ("\n" "[1] " sent){1,1} "\n\n" "[3] " sent "\n" "[2] " sent "\n\n" "Also in this edition: " "[5] " item "; " "[4] " item "."`) {
		t.Errorf("user %s\ngrammar %s", w.User, w.Grammar)
	}
}

func TestCoverIsWrittenAgainAndToldWhy(t *testing.T) {
	bad := strings.Replace(goodDraft, "Rail staff stop work for a day.", "Rail staff stop work for good.", 1)
	n := &newsroom{pick: "MAIN: 1\nNEXT: 3, 2\nALSO: 5, 4", drafts: []string{bad, goodDraft}, wrong: map[string]string{"for good": "It is one day."}}
	got, _ := runNote(t, n)
	if len(n.writes) != 2 || !strings.Contains(n.writes[1].User, "[3] It is one day.") || !strings.Contains(got, "stop work for a day") {
		t.Fatalf("%d drafts, %s", len(n.writes), got)
	}
	// What is wrong in every draft is left out: silence is better than a mistake.
	n = &newsroom{pick: n.pick, drafts: []string{bad}, wrong: n.wrong}
	got, _ = runNote(t, n)
	if len(n.writes) != noteDrafts || strings.Contains(got, "for good") || !strings.Contains(got, "A new park") {
		t.Fatalf("%d drafts, %s", len(n.writes), got)
	}
}

func TestCoverFirstSentenceTakesTheRestAlong(t *testing.T) {
	n := &newsroom{pick: "MAIN: 1\nNEXT: 3, 2\nALSO: 5, 4", drafts: []string{goodDraft}, wrong: map[string]string{"old bridge": "It is new."}}
	got, _ := runNote(t, n)
	if len(n.writes) != noteTries {
		t.Errorf("a note without its main story was written %d times, want %d", len(n.writes), noteTries)
	}
	if strings.Contains(got, "ferry") || !strings.Contains(got, "Rail staff") {
		t.Fatal(got)
	}
}

func TestCoverWithFewStories(t *testing.T) {
	n := &newsroom{drafts: []string{"[1] A park opens in the city centre."}}
	tk, _ := Get("cover")
	v, err := tk.Run(context.Background(), &Env{Complete: n.complete}, json.RawMessage(`{"stories":[{"n":1,"title":"Park","dek":"A park opens in the city centre."}]}`))
	if err != nil || len(n.picks) != 0 {
		t.Fatalf("%v, %d picks", err, len(n.picks))
	}
	if got := asJSON(v); got != `{"paragraphs":[[{"text":"A park opens in the city centre.","stories":[1]}]],"picked":[1]}` {
		t.Fatal(got)
	}
}

func TestStrangeFigure(t *testing.T) {
	s := story{N: 7, Title: "Boete van 1,9 miljard", Dek: "The House voted 331-0 on Monday. It has 1.900 workers."}
	for text, bad := range map[string]bool{
		"The fine is 1.9 billion.":           false,
		"De Kamer stemde maandag met 331.":   false,
		"Er werken 1900 mensen.":             false,
		"De Kamer stemde dinsdag.":           true,
		"It costs 7 euros.":                  true, // the story's own number is no fact
		"The House voted 330 to 0 on Monday": true,
	} {
		if got := strangeFigure(text, s); (got != "") != bad {
			t.Errorf("%q: %q", text, got)
		}
	}
}

func TestRepeats(t *testing.T) {
	a := "The law limits the export of chip machines to China."
	if !repeats(a, "The export of chip machines to China is limited by this law.") {
		t.Error("the same said twice passed")
	}
	if repeats(a, "Beijing calls it a breach of trade rules and threatens countermeasures.") {
		t.Error("something new counts as a repeat")
	}
}

// Each story keeps its best version: what one draft gets wrong about one story costs the others nothing.
func TestCoverKeepsTheBestOfEachStory(t *testing.T) {
	first := strings.Replace(goodDraft, "Rail staff stop work for a day.", "Rail staff stop work for good.", 1)
	second := strings.Replace(goodDraft, "A new park opens its gates.", "A new park shuts its gates.", 1)
	n := &newsroom{pick: "MAIN: 1\nNEXT: 3, 2\nALSO: 5, 4", drafts: []string{first, second},
		wrong: map[string]string{"for good": "It is one day.", "shuts": "It opens."}}
	got, _ := runNote(t, n)
	if !strings.Contains(got, "Rail staff stop work for a day.") || !strings.Contains(got, "A new park opens its gates.") {
		t.Fatal(got)
	}
}
