package tasks

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"compass/internal/llm"
)

// asking answers like fake and keeps the request the task made.
func asking(out string, got *llm.Request) Completer {
	f := fake(out)
	return func(ctx context.Context, r llm.Request, onDelta func(string)) (llm.Result, error) {
		*got = r
		return f(ctx, r, onDelta)
	}
}

func runRewriteWith(t *testing.T, input, out string) (string, string, llm.Request, error) {
	t.Helper()
	tk, ok := Get("rewrite")
	if !ok {
		t.Fatal("no rewrite task")
	}
	var req llm.Request
	var streamed strings.Builder
	env := &Env{Complete: asking(out, &req), OnText: func(d string) { streamed.WriteString(d) }}
	v, err := tk.Run(context.Background(), env, json.RawMessage(input))
	return asJSON(v), streamed.String(), req, err
}

func TestRewriteKeepsOneBlockPerBlock(t *testing.T) {
	in := `{"mode":"shorter","blocks":["Plans for the week","We will start the design on Wednesday, after the client has had a good look at the offer on Monday.","","Call Mark about the invoices"]}`
	got, streamed, req, err := runRewriteWith(t, in, "[1] Plans for the week\n[2] We start the design on Wednesday, after the client reviews the offer.\n[3] Call Mark about invoices")
	if err != nil {
		t.Fatal(err)
	}
	if got != `{"blocks":["Plans for the week","We start the design on Wednesday, after the client reviews the offer.","","Call Mark about invoices"]}` {
		t.Fatal(got)
	}
	if streamed != "Plans for the week\n\nWe start the design on Wednesday, after the client reviews the offer.\n\nCall Mark about invoices" {
		t.Fatalf("streamed %q", streamed)
	}
	// The empty block is not asked; the grammar holds exactly one numbered line per asked block.
	if req.Grammar != `root ::= "[1] " [^\n(] [^\n]* "\n" "[2] " [^\n(] [^\n]* "\n" "[3] " [^\n(] [^\n]*` {
		t.Fatalf("grammar %q", req.Grammar)
	}
	// Titles and list items are marked short, sentences are not.
	if !strings.Contains(req.User, "[1] (short) Plans for the week") || !strings.Contains(req.User, "[2] We will start") ||
		!strings.Contains(req.User, "[3] (short) Call Mark") || !strings.Contains(req.System, "English") {
		t.Fatalf("prompt %q / %q", req.System, req.User)
	}
}

func TestRewriteFixFallsBackPerBlock(t *testing.T) {
	in := `{"mode":"fix","blocks":["Thanks for you're message, I recieved it yesterday.","Their all in the shared folder now, see you tomorow."]}`
	got, _, _, err := runRewriteWith(t, in, "[1] Thanks for your message, I received it yesterday.\n[2] Here is the corrected text: They're all in the shared folder now, see you tomorrow. Let me know if you need anything else!")
	if err != nil {
		t.Fatal(err)
	}
	if got != `{"blocks":["Thanks for your message, I received it yesterday.","Their all in the shared folder now, see you tomorow."]}` {
		t.Fatal(got)
	}
}

func TestRewriteShorterRefusesLonger(t *testing.T) {
	long := strings.Repeat("word ", 12) + "end."
	got, _, _, err := runRewriteWith(t, `{"mode":"shorter","blocks":["`+long+`"]}`, "[1] "+long+" And then some more words were added here.")
	if err != nil || got != `{"blocks":["`+long+`"]}` {
		t.Fatal(got, err)
	}
}

func TestRewriteWrongLineCountIsModelError(t *testing.T) {
	_, _, _, err := runRewriteWith(t, `{"mode":"simpler","blocks":["One part here.","Two parts here."]}`, "[1] One part.")
	if err != ErrModel {
		t.Fatalf("got %v", err)
	}
}

func TestRewriteFormalAddressesWithU(t *testing.T) {
	_, _, req, err := runRewriteWith(t, `{"mode":"formal","blocks":["Hoi, kun je morgen even de offerte sturen? Dan kijk ik er vrijdag naar."]}`,
		"[1] Goedendag, zou u morgen de offerte willen sturen? Dan bekijk ik deze vrijdag.")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(req.System, "Dutch") || !strings.Contains(req.System, "with u") {
		t.Fatalf("system %q", req.System)
	}
}

func TestRewriteBlocksPastTheCapComeBack(t *testing.T) {
	big := strings.TrimSpace(strings.Repeat("word ", 590))
	got, _, req, err := runRewriteWith(t, `{"mode":"simpler","blocks":["`+big+`","Twelve more words that do not fit in the cap any more at all."]}`, "[1] "+big)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(req.User, "[2]") || !strings.Contains(got, "Twelve more words") {
		t.Fatalf("user %q got %q", req.User[len(req.User)-40:], got)
	}
}

func TestRewriteSummarizeWritesOneText(t *testing.T) {
	got, streamed, req, err := runRewriteWith(t, `{"mode":"summarize","blocks":["Planning","We start on Wednesday.","Mark calls the client on Friday."]}`,
		"Work starts Wednesday; Mark calls the client Friday.")
	if err != nil {
		t.Fatal(err)
	}
	if got != `{"blocks":["Work starts Wednesday; Mark calls the client Friday."]}` || streamed != "Work starts Wednesday; Mark calls the client Friday." {
		t.Fatal(got, streamed)
	}
	if !strings.Contains(req.System, "at most 25 words") || req.User != "Planning\nWe start on Wednesday.\nMark calls the client on Friday." {
		t.Fatalf("%q / %q", req.System, req.User)
	}
}

func TestRewriteBadInput(t *testing.T) {
	for _, in := range []string{`{"mode":"poem","blocks":["Some text here."]}`, `{"mode":"fix","blocks":[]}`, `{"mode":"fix","blocks":["  ",""]}`} {
		if _, _, _, err := runRewriteWith(t, in, "[1] x"); err == nil {
			t.Fatalf("%s passed", in)
		} else if e, ok := err.(*Error); !ok || e.Code != "bad_input" {
			t.Fatalf("%s: %v", in, err)
		}
	}
}
