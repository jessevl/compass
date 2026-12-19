package tasks

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"compass/internal/llm"
)

func runWith(t *testing.T, task, input, out string) (string, string, llm.Request, error) {
	t.Helper()
	tk, ok := Get(task)
	if !ok {
		t.Fatalf("no %s task", task)
	}
	var req llm.Request
	var streamed strings.Builder
	env := &Env{Complete: asking(out, &req), OnText: func(d string) { streamed.WriteString(d) }}
	v, err := tk.Run(context.Background(), env, json.RawMessage(input))
	return asJSON(v), streamed.String(), req, err
}

func TestContinueWritesOneParagraphFromTheEnd(t *testing.T) {
	page := strings.Repeat("Early words about the garden. ", 200) + "The builder starts on Monday."
	got, streamed, req, err := runWith(t, "continue", `{"title":"Kitchen","text":"`+page+`"}`, "OPEN: the tiles\nNEXT:   Before that, we still need to pick the tiles.  ")
	if err != nil || got != `{"text":"Before that, we still need to pick the tiles."}` {
		t.Fatal(got, err)
	}
	// What the model picked to write about is never shown.
	if streamed != "Before that, we still need to pick the tiles." {
		t.Fatalf("streamed %q", streamed)
	}
	// The title leads; a long page keeps its last words (the end matters most), not its first.
	if !strings.HasPrefix(req.User, "Title: Kitchen\n\n") || !strings.HasSuffix(req.User, "The builder starts on Monday.") || wordCount(req.User) > continueRead+5 {
		t.Fatalf("user %q…", req.User[:80])
	}
	if !strings.Contains(req.System, "English") || !strings.Contains(req.System, "at most 60 words") || !strings.Contains(req.Grammar, "NEXT: ") || len(req.Shots) == 0 {
		t.Fatalf("system %q grammar %q", req.System, req.Grammar)
	}
}

func TestContinueCutsARunOnAtASentence(t *testing.T) {
	long := strings.Repeat("We pick the tiles together. ", 30)
	got, _, _, err := runWith(t, "continue", `{"text":"The builder starts on Monday."}`, "OPEN: the tiles\nNEXT: "+long)
	if err != nil {
		t.Fatal(err)
	}
	var out struct{ Text string }
	_ = json.Unmarshal([]byte(got), &out)
	if n := wordCount(out.Text); n > continueWrite+20 || !strings.HasSuffix(out.Text, ".") {
		t.Fatalf("%d words: %q", n, out.Text)
	}
}

func TestContinueRefusesEmptyText(t *testing.T) {
	if _, _, _, err := runWith(t, "continue", `{"text":"  "}`, "x"); err == nil || !strings.Contains(err.Error(), "empty") {
		t.Fatal(err)
	}
}

func TestReshapeListAndToDos(t *testing.T) {
	in := `{"to":"list","blocks":["We compared three ovens.","","The Bosch costs 899 euros."]}`
	got, streamed, req, err := runWith(t, "reshape", in, "- Three ovens compared\n- Bosch: 899 euros")
	if err != nil || got != `{"items":["Three ovens compared","Bosch: 899 euros"]}` {
		t.Fatal(got, err)
	}
	if streamed != "Three ovens compared\nBosch: 899 euros" {
		t.Fatalf("streamed %q", streamed)
	}
	// Empty blocks are left out; the grammar allows at most 15 items of one line each.
	if req.User != "We compared three ovens.\nThe Bosch costs 899 euros." || !strings.Contains(req.Grammar, `{0,14}`) || !strings.Contains(req.System, "a bulleted list") {
		t.Fatalf("user %q grammar %q", req.User, req.Grammar)
	}
	got, _, req, err = runWith(t, "reshape", `{"to":"todo","blocks":["Ask Anna about the cat and call the builder."]}`, "- [ ] Ask Anna about the cat\n- Call the builder")
	if err != nil || got != `{"items":["Ask Anna about the cat","Call the builder"]}` || !strings.Contains(req.System, "to-do list") {
		t.Fatal(got, err)
	}
}

func TestReshapeTableDropsMarkdownRulesAndKeepsTheHeaderWidth(t *testing.T) {
	in := `{"to":"table","blocks":["The Bosch costs 899 euros and has steam. The AEG is 749 euros without steam."]}`
	got, _, req, err := runWith(t, "reshape", in, "Oven | Price | Steam\n--- | :---: | ---\nBosch | 899 euros | Yes\nAEG | 749 euros\nExtra | 1 | 2 | 3")
	if err != nil {
		t.Fatal(err)
	}
	if got != `{"rows":[["Oven","Price","Steam"],["Bosch","899 euros","Yes"],["AEG","749 euros",""],["Extra","1","2"]]}` {
		t.Fatal(got)
	}
	// Header plus at most 12 rows, 2 to 5 columns, cells of at most 80 characters.
	if !strings.Contains(req.Grammar, `("\n" row){1,13}`) || !strings.Contains(req.Grammar, `(" | " cell){1,4}`) || !strings.Contains(req.Grammar, `[^\n|]{0,79}`) {
		t.Fatalf("grammar %q", req.Grammar)
	}
	if !strings.Contains(req.System, "The first column names that thing") {
		t.Fatalf("system %q", req.System)
	}
}

func TestReshapeTableNeedsAHeaderAndARow(t *testing.T) {
	// Twice unreadable (one header only) is a model error.
	if _, _, _, err := runWith(t, "reshape", `{"to":"table","blocks":["Bosch 899."]}`, "Oven | Price"); err != ErrModel {
		t.Fatalf("got %v", err)
	}
	if _, err := tableRows("Oven\nBosch"); err != ErrModel {
		t.Fatalf("one column: %v", err)
	}
}

func TestReshapeRefusesBadInput(t *testing.T) {
	for _, in := range []string{`{"to":"poem","blocks":["x"]}`, `{"to":"list","blocks":[]}`, `{"to":"list","blocks":[" ",""]}`} {
		if _, _, _, err := runWith(t, "reshape", in, "- x"); err == nil {
			t.Fatalf("%s passed", in)
		}
	}
}

func TestEditorTasksAreListed(t *testing.T) {
	names := strings.Join(Names(), ",")
	if !strings.Contains(names, "rewrite") || !strings.HasSuffix(names, ",continue,reshape") {
		t.Fatal(names)
	}
}

// The writer's own to-dos carry no "I:"; somebody else's keep the name.
func TestToDosNameOnlyOthers(t *testing.T) {
	got, _, req, err := runWith(t, "reshape", `{"to":"todo","lang":"nl","blocks":["Ik moet de loodgieter bellen en Lisa kiest de verf."]}`,
		"- Ik: de loodgieter bellen\n- Lisa: de verf kiezen")
	if err != nil || got != `{"items":["De loodgieter bellen","Lisa: de verf kiezen"]}` {
		t.Fatal(got, err)
	}
	if len(req.Shots) == 0 || !strings.Contains(req.System, "takenlijstje") {
		t.Fatalf("no Dutch example or note: %q", req.System)
	}
}

// A table without a header row, or that lost a number, is written again; the whole one is what is shown.
func TestTableWithFaultsIsWrittenAgain(t *testing.T) {
	answers := []string{
		"Sem | Gym | Monday\nYara | Piano | Tuesday 16.30",
		"Who | What | When\nSem | Gym | Monday\nYara | Piano | Tuesday",
		"Who | What | When\nSem | Gym | Monday\nYara | Piano | Tuesday 16.30",
	}
	asked := 0
	var streamed strings.Builder
	env := &Env{OnText: func(d string) { streamed.WriteString(d) }, Complete: func(_ context.Context, _ llm.Request, _ func(string)) (llm.Result, error) {
		asked++
		return llm.Result{Text: answers[asked-1]}, nil
	}}
	tk, _ := Get("reshape")
	v, err := tk.Run(context.Background(), env, json.RawMessage(`{"to":"table","blocks":["Sem has gym on Monday and Yara has piano on Tuesday at 16.30."]}`))
	if err != nil || asked != 3 || streamed.String() != answers[2] {
		t.Fatalf("%v, asked %d times, showed %q", err, asked, streamed.String())
	}
	if got := asJSON(v); got != `{"rows":[["Who","What","When"],["Sem","Gym","Monday"],["Yara","Piano","Tuesday 16.30"]]}` {
		t.Fatal(got)
	}
}
