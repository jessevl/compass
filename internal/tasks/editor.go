package tasks

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"compass/internal/llm"
)

// Drift's page editor, beside rewrite: `continue` writes the next paragraph of a page in its own voice from the text above
// the caret; `reshape` turns chosen blocks into a bulleted list, a to-do list or a table of the same facts.

// editorTasks are these tasks in the contract's order, after the others (see Names).
var editorTasks = []string{"continue", "reshape"}

func init() {
	register(&Task{Name: "continue", Version: 2, Run: runContinue})
	// A markdown rule line ("---" cells) under the header is no row.
	register(&Task{Name: "reshape", Version: 3, Run: runReshape})
}

// Caps, in words (see capWords) and items.
const (
	continueRead  = 600 // continue reads the last words above the caret
	continueWrite = 60  // and writes at most this many
	reshapeRead   = 600
	reshapeItems  = 15
	reshapeRows   = 12 // body rows, after the header
	reshapeCols   = 5
	reshapeCell   = 80 // characters
)

const continueSystem = "You help a person write a page in %s. Given the page so far, you write what comes next, in two lines:\n" +
	"OPEN: what the last sentences leave open, or what the person would think of next, in a few words.\n" +
	"NEXT: one to three sentences (at most %d words) by the same person that go on from there with something new: a " +
	"question to settle, a way to do it, a reason, a small doubt.\n" +
	"Keep the author's voice: a report stays neutral and in the third person, minutes stay minutes, a diary stays plain and " +
	"dry. Never say again what the page already says. Do not contradict the page or make its choices. Do not tell that " +
	"something happened, was said or was done beyond the page: write it as a plan, a question or a possibility. Add no " +
	"names, numbers, dates or prices. Write in %s."

// continueShots show the plain voice a small model drifts away from: plans that stay practical, a diary that stays dry.
var continueShots = map[string][][2]string{
	"en": {
		{"Title: Street party\n\nWe have the permit for 14 June. Joan asks the baker for rolls, and the Petersens lend us their " +
			"big tent. Nobody has offered to do the music yet.",
			"OPEN: who does the music\nNEXT: For the music we could ask in the group chat who has a decent speaker. If nobody does, a playlist will have to do."},
		{"Rained all day. I meant to fix the gate but ended up sorting the drawer with the screws, which nobody has ever asked for.",
			"OPEN: the gate is still broken\nNEXT: So the gate is still broken. Maybe tomorrow, if it stays dry and I run out of drawers."},
		{"Title: Choir, yearly report\n\nThe choir gave four concerts, one more than the year before. Two of them were sold out. The piano " +
			"was tuned twice and still drifts.",
			"OPEN: what to do about the piano\nNEXT: Whether the piano is worth another repair is a question for the next meeting. Renting one for the concerts may turn out cheaper."},
	},
	"nl": {
		{"Title: Straatfeest\n\nWe hebben de vergunning voor 14 juni. Joke vraagt de bakker om broodjes en van de familie Smit lenen " +
			"we de grote tent. Voor de muziek heeft nog niemand zich gemeld.",
			"OPEN: wie de muziek doet\nNEXT: Voor de muziek kunnen we in de groepsapp vragen wie een goede speaker heeft. Heeft niemand er een, dan wordt het een afspeellijst."},
		{"De hele dag regen. Ik wilde het hek maken, maar uiteindelijk heb ik de la met schroeven uitgezocht, waar niemand ooit om gevraagd heeft.",
			"OPEN: het hek is nog stuk\nNEXT: Het hek is dus nog steeds stuk. Morgen misschien, als het droog blijft en de laden op zijn."},
		{"Title: Koor, jaarverslag\n\nHet koor gaf vier concerten, een meer dan het jaar ervoor. Twee daarvan waren uitverkocht. De piano is " +
			"twee keer gestemd en loopt nog steeds weg.",
			"OPEN: wat er met de piano moet\nNEXT: Of de piano nog een reparatie waard is, is een vraag voor de volgende vergadering. Een piano huren voor de concerten is misschien goedkoper."},
	},
}

func runContinue(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct {
		Title string
		Text  string
		Lang  string
	}
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	text := strings.TrimSpace(in.Text)
	if text == "" {
		return nil, badInput("text is empty")
	}
	// The end of the page matters most: a long page keeps its last words.
	if st := wordStarts(text); len(st) > continueRead {
		text = strings.TrimSpace(text[st[len(st)-continueRead]:])
	}
	code, name, err := langOf(in.Lang, text)
	if err != nil {
		return nil, err
	}
	user := text
	if t := capLine(in.Title, 40); t != "" {
		user = "Title: " + t + "\n\n" + text
	}
	r := llm.Request{System: fmt.Sprintf(continueSystem, name, continueWrite, name) + proseStyle[code], Shots: continueShots[code], User: user,
		Grammar: "root ::= \"OPEN: \" [^\\n]{3,120} \"\\nNEXT: \" [^\\n]{10,600}", MaxTokens: 2*continueWrite + 80, Temperature: 0.4}
	// The first line only steers the model to something the page says; people get the second.
	next := func(s string) string {
		_, v, _ := strings.Cut(s, "\nNEXT: ")
		return strings.TrimSpace(v)
	}
	got, err := step(ctx, env, r, next, func(s string) (string, error) {
		if s = next(s); s == "" {
			return "", ErrModel
		}
		return s, nil
	})
	if err != nil {
		return nil, err
	}
	// A paragraph that runs on past the cap is cut at a sentence end where there is one.
	if st := wordStarts(got); len(st) > continueWrite+20 {
		cut := strings.TrimSpace(got[:st[continueWrite+20]])
		if i := strings.LastIndexAny(cut, ".!?"); i > len(cut)/2 {
			cut = cut[:i+1]
		}
		got = cut
	}
	return map[string]any{"text": got}, nil
}

const reshapeListSystem = "You turn a text a person wrote in %s into a bulleted list: one item per fact, step or request, in the " +
	"order of the text, each a few words to one short sentence. Keep names, numbers, dates and links exactly as " +
	"written; add nothing that is not in the text. Write in %s. Answer with the items, one per line, each starting with \"- \"; nothing else."

const reshapeTableSystem = "You turn a text a person wrote in %s into a small table of the same facts: a header row, then " +
	"one row per thing the text compares or lists. The first column names that thing (a product, a person, a day); the " +
	"other columns are what the text says about each, 2 to 5 columns in all, each cell a few words. Keep names, numbers, " +
	"dates and links exactly as written; add nothing that is not in the text (write \"-\" in a cell the text does not " +
	"fill). Write in %s. Answer with the rows only, one per line, cells between \" | \"; the first line is the header."

const reshapeTodoSystem = "You make a to-do list from a text a person wrote in %s: only what still has to be done, one " +
	"line per action, in the order of the text. Each line starts with \"- \" and the action, a few words to one short " +
	"sentence, with its date or deadline when the text gives one, and the name of who does it when that is someone else " +
	"than the writer (never \"I\"). Leave out everything that is already done, booked, bought, sent or arranged, and plain information. " +
	"Keep names, numbers, dates and links exactly as written; add nothing that is not in the text. Write in %s. Answer " +
	"with the to-dos only."

// Worked examples for to-dos: what is done stays out, and what somebody else does keeps that name.
var (
	todoStyle = map[string]string{
		"nl": "\nSchrijf elke taak zoals op een Nederlands takenlijstje: eerst het onderwerp, dan het hele werkwoord aan elkaar, " +
			"zoals 'de afspraak afzeggen' of 'een pakje ophalen'. Schrijf nooit 'ik'.",
	}
	todoShots = map[string][][2]string{
		"en": {{"The hall is booked and Eva has sent the invitations. Ben will bring the projector, but he has to pick it up at " +
			"school before Friday. I need to print the programme. The caterer still does not know how many we are.",
			"- Ben: pick up the projector at school before Friday\n- Print the programme\n- Tell the caterer how many we are"},
			{"Rosa needs new football boots, hers are too small. The bike's back light is broken. Tim takes the dog to the vet " +
				"on Monday at 4. The gas bill is paid, but the landlord has to know that the boiler leaks.",
				"- Buy new football boots for Rosa\n- Repair the bike's back light\n- Tim: take the dog to the vet on Monday at 4\n" +
					"- Tell the landlord that the boiler leaks"}},
		"nl": {{"De zaal is geboekt en Eva heeft de uitnodigingen verstuurd. Ben neemt de beamer mee, maar die moet hij voor " +
			"vrijdag nog op school ophalen. Ik moet het programma printen. De cateraar weet nog niet met hoeveel we zijn.",
			"- Ben: de beamer voor vrijdag op school ophalen\n- Het programma printen\n- De cateraar laten weten met hoeveel we zijn"},
			{"Rosa heeft nieuwe voetbalschoenen nodig, de oude zijn te klein. Het achterlicht van de fiets is kapot. Tim gaat " +
				"maandag om 16.00 uur met de hond naar de dierenarts. De gasrekening is betaald, maar de huisbaas moet weten dat de ketel lekt.",
				"- Nieuwe voetbalschoenen voor Rosa kopen\n- Het achterlicht van de fiets repareren\n- Tim: maandag om 16.00 uur met de hond naar de dierenarts gaan\n" +
					"- De huisbaas laten weten dat de ketel lekt"}},
	}
)

func runReshape(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct {
		To     string
		Blocks []string
		Lang   string
	}
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	if in.To != "list" && in.To != "todo" && in.To != "table" {
		return nil, badInput("to must be list, todo or table")
	}
	if len(in.Blocks) == 0 || len(in.Blocks) > rewriteBlocks {
		return nil, badInput("blocks must hold 1 to %d texts", rewriteBlocks)
	}
	var parts []string
	for _, b := range in.Blocks {
		if b = strings.Join(strings.Fields(b), " "); b != "" {
			parts = append(parts, b)
		}
	}
	if len(parts) == 0 {
		return nil, badInput("blocks are empty")
	}
	text := capWords(strings.Join(parts, "\n"), reshapeRead, 0)
	code, name, err := langOf(in.Lang, text)
	if err != nil {
		return nil, err
	}
	words := wordCount(text)
	if in.To == "table" {
		rows, err := makeTable(ctx, env, text, name)
		if err != nil {
			return nil, err
		}
		return map[string]any{"rows": rows}, nil
	}
	sys, style, shots := reshapeListSystem, "", [][2]string(nil)
	if in.To == "todo" {
		sys, style, shots = reshapeTodoSystem, todoStyle[code], todoShots[code]
	}
	r := llm.Request{System: fmt.Sprintf(sys, name, name) + style, Shots: shots, User: text,
		Grammar: fmt.Sprintf(`root ::= item ("\n" item){0,%d}
item ::= "- " [^\n] [^\n]{0,240}`, reshapeItems-1), MaxTokens: 120 + 2*words, Temperature: 0.2}
	// The items as they are written, without their "- "; a line still at its "-" is held back, so the text only grows.
	human := func(s string) string {
		lines := strings.Split(s, "\n")
		if last := lines[len(lines)-1]; last == "" || last == "-" {
			lines = lines[:len(lines)-1]
		}
		for i, l := range lines {
			lines[i] = strings.TrimPrefix(l, "- ")
		}
		return strings.Join(lines, "\n")
	}
	got, err := step(ctx, env, r, human, listItems)
	if err != nil {
		return nil, err
	}
	return map[string]any{"items": got}, nil
}

// listItems reads "- item" lines; a to-do's own box ("[ ] ") is not part of its text.
func listItems(s string) ([]string, error) {
	var out []string
	for _, l := range strings.Split(s, "\n") {
		v := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(l), "- "))
		v = strings.TrimSpace(strings.TrimPrefix(strings.TrimPrefix(v, "[ ]"), "[]"))
		for _, me := range []string{"I: ", "Ik: ", "Someone: ", "Iemand: "} { // only a name is worth showing
			if rest, ok := strings.CutPrefix(v, me); ok && rest != "" {
				r, n := utf8.DecodeRuneInString(rest)
				v = string(unicode.ToUpper(r)) + rest[n:]
			}
		}
		if v != "" {
			out = append(out, v)
		}
	}
	if len(out) == 0 {
		return nil, ErrModel
	}
	return out, nil
}

// makeTable writes the table and looks whether it is whole; one that is not is written once more, and the better counts.
func makeTable(ctx context.Context, env *Env, text, name string) ([][]string, error) {
	r := llm.Request{System: fmt.Sprintf(reshapeTableSystem, name, name), User: text,
		Grammar: fmt.Sprintf(`root ::= row ("\n" row){1,%d}
row ::= cell (" | " cell){1,%d}
cell ::= [^\n|] [^\n|]{0,%d}`, reshapeRows+1, reshapeCols-1, reshapeCell-1), MaxTokens: 160 + 3*wordCount(text), Temperature: 0.2}
	quiet := &Env{Complete: env.Complete}
	var best [][]string
	var least int
	for try := 0; try < 3; try++ {
		rows, err := step(ctx, quiet, r, nil, tableRows)
		if err != nil && best == nil {
			return nil, err
		}
		if err != nil {
			break
		}
		if n := tableFaults(text, rows); best == nil || n < least {
			best, least = rows, n
		}
		if least == 0 {
			break
		}
		r.Temperature = 0.6
	}
	// Only the table that counts is shown, all at once.
	lines := make([]string, len(best))
	for i, r := range best {
		lines[i] = strings.Join(r, " | ")
	}
	env.emit(strings.Join(lines, "\n"))
	return best, nil
}

// tableFaults counts what can be seen to be wrong: numbers and days of the text that are missing, facts where the
// headers should be, and rows that do not fill the header's columns.
func tableFaults(text string, rows [][]string) int {
	n := missingFacts(text, rows) + len(factRe.FindAllString(strings.Join(rows[0], " | "), -1))
	for _, r := range rows[1:] {
		if slices.Contains(r, "") {
			n++
		}
	}
	return n
}

// factRe is a fact that can be looked up in the table as it was written: a number (899, 18.500, 12,50, 8:15) or a day.
var factRe = regexp.MustCompile(`(?i)\d+(?:[.,:]\d+)*|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day|` +
	`\b(?:maan|dins|woens|donder|vrij|zater|zon)dag`)

// missingFacts counts the numbers and days of the text that are missing in the table, each as often as it is written.
func missingFacts(text string, rows [][]string) int {
	count := map[string]int{}
	for _, x := range factRe.FindAllString(strings.ToLower(text), -1) {
		count[x]++
	}
	for _, r := range rows {
		for _, x := range factRe.FindAllString(strings.ToLower(strings.Join(r, " | ")), -1) {
			count[x]--
		}
	}
	n := 0
	for _, c := range count {
		n += max(c, 0)
	}
	return n
}

// tableRows reads "a | b | c" lines into rows of the header's width (padded or cut). A markdown rule line ("---", ":--")
// is no row; a table needs a header and one row, and two columns.
func tableRows(s string) ([][]string, error) {
	var rows [][]string
	cols := 0
	for _, l := range strings.Split(s, "\n") {
		var row []string
		rule := true
		for _, c := range strings.Split(l, "|") {
			c = strings.TrimSpace(c)
			rule = rule && c != "" && strings.Trim(c, "-: ") == ""
			row = append(row, c)
		}
		if rule || strings.TrimSpace(l) == "" {
			continue
		}
		if len(rows) == 0 {
			cols = len(row)
		}
		for len(row) < cols {
			row = append(row, "")
		}
		rows = append(rows, row[:cols])
	}
	if len(rows) < 2 || cols < 2 {
		return nil, ErrModel
	}
	return rows, nil
}
