package tasks

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"compass/internal/llm"
)

// fake answers every completion with a canned text, streamed in small pieces.
func fake(out string) Completer {
	return func(_ context.Context, r llm.Request, onDelta func(string)) (llm.Result, error) {
		for i := 0; i < len(out); i += 3 {
			if onDelta != nil {
				onDelta(out[i:min(i+3, len(out))])
			}
		}
		return llm.Result{Text: out}, nil
	}
}

func run(t *testing.T, task, input, out string) (any, string) {
	t.Helper()
	tk, ok := Get(task)
	if !ok {
		t.Fatalf("no task %s", task)
	}
	var streamed strings.Builder
	env := &Env{Complete: fake(out), Vision: true, OnText: func(d string) { streamed.WriteString(d) }}
	v, err := tk.Run(context.Background(), env, json.RawMessage(input))
	if err != nil {
		t.Fatalf("%s: %v", task, err)
	}
	return v, streamed.String()
}

func asJSON(v any) string { b, _ := json.Marshal(v); return string(b) }

func TestSummary(t *testing.T) {
	v, s := run(t, "summary", `{"title":"T","text":"`+strings.Repeat("The council met on Monday and decided things. ", 10)+`"}`,
		"D: The council decided things.\n- One fact here.\n- Two facts here.\n- Three facts here.\nT: politics, local government")
	got := asJSON(v)
	if !strings.Contains(got, `"lang":"en"`) || !strings.Contains(got, `"topics":["politics","local government"]`) {
		t.Fatal(got)
	}
	if s != "The council decided things.\nOne fact here.\nTwo facts here.\nThree facts here." {
		t.Fatalf("streamed %q", s)
	}
}

func TestDigestCites(t *testing.T) {
	in := `{"from":"2026-12-08","to":"2026-12-13","stories":[{"n":1,"title":"A","dek":"a"},{"n":2,"title":"B","dek":"b"},{"n":7,"title":"C","dek":"c"}]}`
	v, s := run(t, "digest", in, "- First line about A and C [1, 7]\n- Second line about B [2, 2]\n- Third line [9]")
	got := asJSON(v)
	if got != `{"lines":[{"text":"First line about A and C","stories":[1,7]},{"text":"Second line about B","stories":[2]}]}` {
		t.Fatal(got)
	}
	if strings.Contains(s, "[") {
		t.Fatalf("citations leaked into the stream: %q", s)
	}
}

func TestSectionOrderFillsGaps(t *testing.T) {
	in := `{"heading":"News","stories":[{"n":1,"title":"A"},{"n":2,"title":"B"},{"n":3,"title":"C"}]}`
	v, _ := run(t, "section", in, "I: An intro.\nO: 3, 3, 1")
	if got := asJSON(v); got != `{"intro":"An intro.","stories":[3,1,2]}` {
		t.Fatal(got)
	}
}

func TestFileFacts(t *testing.T) {
	v, _ := run(t, "file_facts", `{"name":"scan0001.pdf","mime":"application/pdf","text":"FACTUUR Eneco totaal 142,37"}`,
		"K: invoice\nF: Eneco\nD: 2026-11-03\nA: 142.37 EUR\nL: Eneco energy bill for October 2026\nN: Eneco factuur 2026-10.pdf")
	got := asJSON(v)
	if !strings.Contains(got, `"amount":{"currency":"EUR","value":142.37}`) || !strings.Contains(got, `"suggested_name":"Eneco factuur 2026-10"`) {
		t.Fatal(got)
	}
	v, _ = run(t, "file_facts", `{"name":"Brief belastingdienst.pdf","mime":"application/pdf","text":"Belastingdienst brief"}`,
		"K: letter\nF: Belastingdienst\nD: 2026-10\nA: -\nL: Provisional tax assessment")
	if got := asJSON(v); strings.Contains(got, "suggested_name") || strings.Contains(got, "amount") || !strings.Contains(got, `"date":"2026-10"`) {
		t.Fatal(got)
	}
}

func TestMachineNames(t *testing.T) {
	for _, n := range []string{"scan0001", "IMG_2041", "document(3)", "DSC01234", "20261103_101112", "download", "a1b2c3d4e5f6"} {
		if !machineName.MatchString(n) {
			t.Errorf("%s should look machine-made", n)
		}
	}
	for _, n := range []string{"Brief belastingdienst", "Eneco jaarafrekening 2025", "Holiday photos Lisbon"} {
		if machineName.MatchString(n) {
			t.Errorf("%s should look human", n)
		}
	}
}

func TestTranslateKeepsParagraphs(t *testing.T) {
	in := `{"text":"Dit is de eerste.\n\nEn dat is de tweede.\n\nDe derde is het niet.","to":"en"}`
	// The second paragraph has its number twice: the one the grammar gives, and one the model wrote.
	v, s := run(t, "translate", in, "[1] One.\n\n[2] [2] Two.\n\n[3] Three.")
	if got := asJSON(v); got != `{"text":"One.\n\nTwo.\n\nThree.","from":"nl"}` {
		t.Fatal(got)
	}
	if s != "One.\n\nTwo.\n\nThree." {
		t.Fatalf("streamed %q", s)
	}
	tk, _ := Get("translate")
	for _, bad := range []string{"[1] One.\n\n[2] Two.", "[1] One.\n\n[3] Three.\n\n[2] Two."} {
		if _, err := tk.Run(context.Background(), &Env{Complete: fake(bad)}, json.RawMessage(in)); err != ErrModel {
			t.Fatalf("missing or swapped paragraphs passed: %v", err)
		}
	}
}

func TestRecipeAndReplies(t *testing.T) {
	v, _ := run(t, "recipe", `{"text":"`+strings.Repeat("banana bread recipe words ", 5)+`"}`,
		"T: Banana bread\nS: 8\nI: 3 ripe bananas\nI: 75 g butter\nP: Mash the bananas.\nP: Bake for 60 minutes.")
	if got := asJSON(v); got != `{"title":"Banana bread","servings":8,"ingredients":["3 ripe bananas","75 g butter"],"steps":["Mash the bananas.","Bake for 60 minutes."]}` {
		t.Fatal(got)
	}
	tk, _ := Get("recipe")
	_, err := tk.Run(context.Background(), &Env{Complete: fake("NONE")}, json.RawMessage(`{"text":"`+strings.Repeat("no recipe here at all ", 5)+`"}`))
	if e, ok := err.(*Error); !ok || e.Code != "unsupported" {
		t.Fatalf("want unsupported, got %v", err)
	}
	v, _ = run(t, "quick_replies", `{"subject":"Q","from":"a","text":"Can you come on Friday?","me":"Sam"}`, "R: Yes, I'll be there.\nR: Sorry, I can't make it.")
	if got := asJSON(v); got != `{"replies":["Yes, I'll be there.","Sorry, I can't make it."]}` {
		t.Fatal(got)
	}
}

func TestStripQuotesAndCaps(t *testing.T) {
	s := stripQuotes("Works for me.\n\nOn Mon, Dec 8, 2026 at 10:00 Tom wrote:\n> old text")
	if s != "Works for me." {
		t.Fatalf("%q", s)
	}
	long := strings.Repeat("w ", 1000)
	if n := wordCount(capWords(long, 900, 120)); n != 901 { // 780 head + [...] + 120 tail
		t.Fatalf("capWords kept %d words", n)
	}
}

func TestQuickRepliesInnerMarker(t *testing.T) {
	v, _ := run(t, "quick_replies", `{"subject":"Q","from":"a","text":"Komt Lisa? Allergieën?","me":"Sam"}`,
		"R: Ja, Lisa komt. R: Nee, geen allergieën.\nR: Ik laat het nog weten.")
	if got := asJSON(v); got != `{"replies":["Ja, Lisa komt. Nee, geen allergieën.","Ik laat het nog weten."]}` {
		t.Error(got)
	}
}

func TestThreadGistIsTwoOrThreeSentences(t *testing.T) {
	in := `{"me":"Sam Jansen","messages":[{"from":"Koos <koos@x.nl>","sent":"2026-12-01T10:00:00Z","text":"Can you drive on Wednesday?"},{"from":"Anna <anna@x.nl>","sent":"2026-12-01T11:00:00Z","text":"I can drive back."}]}`
	v, s := run(t, "thread_gist", in, "G: 1. Koos asks who drives to the match on Wednesday\nG: Anna drives back.\nG: Sam still has to say whether Sam drives there")
	if got := asJSON(v); got != `{"gist":"Koos asks who drives to the match on Wednesday. Anna drives back. You still have to say whether you drive there."}` {
		t.Fatal(got)
	}
	if !strings.Contains(s, "Anna drives back.") {
		t.Fatalf("streamed %q", s)
	}
	tk, _ := Get("thread_gist")
	var r llm.Request
	env := &Env{Complete: func(_ context.Context, req llm.Request, _ func(string)) (llm.Result, error) {
		r = req
		return llm.Result{Text: "G: Koos asks.\nG: You answer."}, nil
	}}
	if _, err := tk.Run(context.Background(), env, json.RawMessage(in)); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(r.Grammar, "{1,2}") || r.MaxTokens < 150 || tk.Version < 4 {
		t.Fatalf("grammar %q, max %d, version %d", r.Grammar, r.MaxTokens, tk.Version)
	}
}

func TestThreadGistSaysYou(t *testing.T) {
	in := `{"me":"Sam Jansen","messages":[{"from":"Koos <koos@x.nl>","sent":"2026-12-01T10:00:00Z","text":"Can you drive on Wednesday?"},{"from":"Sam Jansen <sam@x.nl>","sent":"2026-12-01T11:00:00Z","text":"Yes, I can drive on Wednesday."}]}`
	v, _ := run(t, "thread_gist", in, "G: Koos asks who drives on Wednesday; Sam says yes, in Sam Jansen's car.")
	if got := asJSON(v); got != `{"gist":"Koos asks who drives on Wednesday; you say yes, in your car."}` {
		t.Fatal(got)
	}
	v, _ = run(t, "thread_gist", in, "G: Sam agreed to drive; Koos asked Sam twice and Sam has said yes.")
	if got := asJSON(v); got != `{"gist":"You agreed to drive; Koos asked you twice and you have said yes."}` {
		t.Fatal(got)
	}
	nl := `{"me":"Sam","messages":[{"from":"Koos","sent":"2026-12-01T10:00:00Z","text":"Kun jij woensdag rijden? Laat het even weten alsjeblieft, dan regel ik de rest."}]}`
	v, _ = run(t, "thread_gist", nl, "G: Sam rijdt woensdag; Koos vroeg Sam om te rijden.")
	if got := asJSON(v); got != `{"gist":"Je rijdt woensdag; Koos vroeg je om te rijden."}` {
		t.Fatal(got)
	}
	tk, _ := Get("thread_gist")
	var sys string
	env := &Env{Complete: func(_ context.Context, r llm.Request, _ func(string)) (llm.Result, error) {
		sys = r.System + "\n" + r.User
		return llm.Result{Text: "G: Koos asks; you answer."}, nil
	}}
	if _, err := tk.Run(context.Background(), env, json.RawMessage(in)); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(sys, "from you,") || strings.Contains(sys, "from you (") {
		t.Errorf("the reader's messages are not marked 'from you': %s", sys)
	}
}

func TestCapWordsScripts(t *testing.T) {
	cjk := strings.Repeat("東京の天気は晴れです。", 200) // no spaces at all
	if got := capWords(cjk, 100, 0); len([]rune(got)) != 100 {
		t.Fatalf("CJK cut to %d runes", len([]rune(got)))
	}
	blob := strings.Repeat("x", 100000)
	if got := capWords(blob, 10, 0); len(got) != 10*longRun {
		t.Fatalf("one long run cut to %d", len(got))
	}
	en := "one two three\nfour five six seven"
	if got := capWords(en, 5, 0); got != "one two three\nfour five" {
		t.Fatalf("english %q", got)
	}
	if got := capWords("a b c d e f g h", 6, 2); got != "a b c d\n[...]\ng h" {
		t.Fatalf("tail %q", got)
	}
}

func TestShortFieldsCapped(t *testing.T) {
	var in struct {
		Title   string
		Text    string
		Stories []struct{ Title, Dek string }
	}
	long := strings.Repeat("word ", 500)
	raw, _ := json.Marshal(map[string]any{"title": long, "text": long, "stories": []map[string]string{{"title": long, "dek": strings.Repeat("字", 5000)}}})
	if err := decode(raw, &in); err != nil {
		t.Fatal(err)
	}
	if wordCount(in.Title) != 40 || wordCount(in.Stories[0].Title) != 40 || len([]rune(in.Stories[0].Dek)) != 60 || wordCount(in.Text) != 500 {
		t.Fatalf("title %d, story title %d, dek %d, text %d", wordCount(in.Title), wordCount(in.Stories[0].Title),
			len([]rune(in.Stories[0].Dek)), wordCount(in.Text))
	}
}

func TestThreadGistDutchYou(t *testing.T) {
	for in, want := range map[string]string{
		"Sam heeft nog niet geantwoord.":           "Je hebt nog niet geantwoord.",
		"Mark brengt de sleutel naar Sam.":         "Mark brengt de sleutel naar jou.",
		"Ingrid vraagt of Sam is aangemeld.":       "Ingrid vraagt of je bent aangemeld.",
		"Ingrid vraagt Sam een cadeau te regelen.": "Ingrid vraagt je een cadeau te regelen.",
	} {
		if got := youForReader(in, "Sam", "nl"); got != want {
			t.Errorf("%q: got %q", in, got)
		}
	}
}

func TestNewWhen(t *testing.T) {
	for _, c := range []struct {
		text, source string
		want         []string
	}{
		{"Zondag kan ik!", "Zullen we koffie drinken? Laat maar weten wanneer het jou uitkomt.", []string{"Zondag"}},
		{"Ja, vrijdagavond kan ik passen.", "Kun jij vrijdagavond op Tim en Nina passen?", nil},
		{"Yes, 15:00 on Thursday works.", "can we move our 1:1 to Thursday at 3pm instead?", nil},
		{"Ik doe mee met 10 euro.", "Doet u mee? Een bijdrage is vrijwillig.", []string{"euro", "10"}},
		{"Prima, ik kom om drie.", "Kun je langskomen?", []string{"om drie"}},
		{"Sure, tomorrow morning is fine.", "Could I borrow your drill this weekend?", []string{"tomorrow", "morning"}},
		{"Graag! Welke dag past jou?", "Wanneer kun je?", nil},
		{"I may be free then.", "Lunch sometime?", nil},
		{"Graag, maar ik heb de komende weken geen tijd.", "Zullen we binnenkort koffie drinken?", []string{"weken"}},
	} {
		got := newWhen(c.text, c.source)
		if strings.Join(got, "|") != strings.Join(c.want, "|") {
			t.Errorf("%q: got %q, want %q", c.text, got, c.want)
		}
	}
}

func TestQuickRepliesRetryWithoutInventedDays(t *testing.T) {
	tk, _ := Get("quick_replies")
	var users []string
	answers := []string{"R: Zondag kan ik!\nR: Graag, welke dag past jou?", "R: Graag, welke dag past jou?\nR: Leuk, ik laat het je weten."}
	env := &Env{Complete: func(_ context.Context, r llm.Request, _ func(string)) (llm.Result, error) {
		users = append(users, r.User)
		if len(r.Shots) != 2 || !strings.Contains(r.User, "(Dagen, tijden en bedragen in deze mail: geen.)") {
			t.Errorf("shots %d, user %q", len(r.Shots), r.User)
		}
		return llm.Result{Text: answers[len(users)-1]}, nil
	}}
	v, err := tk.Run(context.Background(), env, json.RawMessage(`{"subject":"Even bijpraten?","from":"Merel","text":"Zullen we binnenkort koffie drinken? Laat maar weten wanneer het jou uitkomt.","me":"Sam"}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := asJSON(v); got != `{"replies":["Graag, welke dag past jou?","Leuk, ik laat het je weten."]}` || len(users) != 2 ||
		!strings.Contains(users[1], "does not give Zondag") {
		t.Fatalf("%s after %d calls: %q", got, len(users), users)
	}
	// When the second answer is no better, the first one's clean replies stay.
	users, answers = nil, []string{"R: Zondag kan ik!\nR: Graag, welke dag past jou?", "R: Maandag!\nR: Dinsdag!"}
	v, _ = tk.Run(context.Background(), env, json.RawMessage(`{"subject":"Even bijpraten?","from":"Merel","text":"Zullen we binnenkort koffie drinken? Laat maar weten wanneer het jou uitkomt.","me":"Sam"}`))
	if got := asJSON(v); got != `{"replies":["Graag, welke dag past jou?"]}` {
		t.Fatal(got)
	}
}
