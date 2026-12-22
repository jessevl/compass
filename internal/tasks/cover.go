package tasks

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"compass/internal/llm"
)

// Lighthouse's editor's note, on the cover of an edition. Three steps: the model picks the stories that matter from the
// ranked list, by number; it writes about those only, with their facts at hand; and every sentence is held against the
// facts of its story, by code and by the model. A note with faults is written again, and what is still wrong is left out.

func init() {
	register(&Task{Name: "cover", Version: 6, Run: runCover})
}

const (
	coverMax   = 60 // stories read
	coverFacts = 6  // facts read per story
	coverFact  = 60 // words read per fact
	coverAlso  = 3  // stories the closing sentence may name
	noteDrafts = 2  // times the note is written when something in it is wrong
	noteTries  = 3  // times it is written at most, while its main story does not hold
)

const pickSystem = "You are the editor of a personal morning paper. You get today's stories, each with its number, source, " +
	"title and summary; '(N sources)' means that many of the reader's papers carry it. Choose what the editor's note is about.\n" +
	"MAIN: the one story with the largest consequences for many people.\n" +
	"NEXT: the two stories that matter most after it, about other events than MAIN and than each other.\n" +
	"ALSO: two or three stories that are worth a mention for another reason: surprising, cheerful, or about science, " +
	"culture or daily life.\n" +
	"MAIN and NEXT are news: something that happened or was decided. A story with '(3 sources)' or more nearly always belongs " +
	"there. Of stories about the same law, war or company take only one. Never choose a live blog, opinion, a review, buying advice, a podcast or a list. Answer with the numbers only."

// noteText is the note's instructions, headings and a worked example in one language. A small model writes better Dutch
// when it is told and shown in Dutch.
type noteText struct {
	system string
	labels [3]string // the headings over the main story, the next ones and the closing ones
	also   string    // how the closing sentence starts
	redo   string    // the heading over what was wrong in the draft before
	shot   [2]string
}

const noteSystem = "You are the editor of a personal morning paper and write the short note on its cover, in %s. A reader " +
	"who reads only this note knows what matters today.\n" +
	"You get the stories, each with its number and facts. Every sentence stands on its own line, after the number of the " +
	"story it is about, and is about that story only.\n" +
	"First the main story: what happened, then what is behind it or what it leads to. Then the next stories. The last line " +
	"names the remaining stories in a few words each. Begin each story with what is new; the title often says it best.\n" +
	"Use only facts given with that story. Every sentence adds something new; never say the same thing twice. Say who or " +
	"what a name is when the facts do. Write full, flowing sentences of at most 25 words in your own words, not headlines. " +
	"Calm and specific: no hype, no questions, no opinion, and nothing about the paper or the note itself."

var noteEnglish = noteText{
	system: fmt.Sprintf(noteSystem, "English"),
	labels: [3]string{"MAIN STORY", "NEXT STORIES", "LAST LINE"},
	also:   "Also in this edition: ",
	redo:   "WRONG IN AN EARLIER VERSION, WRITE IT RIGHT",
	shot: [2]string{"MAIN STORY\n" +
		"[4] Parliament votes to close last coal plants\n" +
		"- Parliament voted 82 to 61 to close the last four coal plants by 2030.\n" +
		"- The plants supply a tenth of the country's electricity. Minister Clara Voss counts on wind farms at sea.\n" +
		"- Unions want a guarantee for the 1,900 workers.\n\n" +
		"NEXT STORIES\n" +
		"[2] 'We will not move an inch': dock strike in third week\n" +
		"- Dock workers in Eastport want 6 percent more pay. Supermarkets are running short of fruit.\n" +
		"- Talks start again this week.\n" +
		"[7] Data of 40,000 patients stolen from hospital\n" +
		"- Hackers took the records of 40,000 patients of the Linden hospital. The hospital found out after a month.\n\n" +
		"LAST LINE\n" +
		"[5] A stork's nest above the tram stop\n" +
		"- A pair of storks is breeding in the city for the first time in forty years.\n" +
		"[9] Lost sketch was in the attic all along\n" +
		"- The Rowan Museum found a sketch that had been missing since 1951 in its own attic.",
		"[4] The last four coal plants have to close by 2030, parliament decided by 82 votes to 61.\n" +
			"[4] They still supply a tenth of the country's electricity, which wind farms at sea are meant to take over.\n" +
			"[4] For the 1,900 people who work there nothing is settled yet: the unions are asking for a guarantee.\n\n" +
			"[2] In Eastport the dock workers are in their third week of striking for higher pay, and supermarkets are running short of fruit.\n" +
			"[7] Hackers stole the records of 40,000 patients from the Linden hospital, which only noticed a month later.\n\n" +
			"Also in this edition: [5] storks are breeding in the city for the first time in forty years; " +
			"[9] a museum finds a long-lost sketch in its own attic."},
}

var noteDutch = noteText{
	system: "Je bent de redacteur van een persoonlijke ochtendkrant en schrijft het korte voorwoord op de voorpagina, in het " +
		"Nederlands. Wie alleen dit leest, weet wat er vandaag toe doet.\n" +
		"Je krijgt de verhalen, elk met een nummer en feiten. Elke zin staat op een eigen regel, achter het nummer van het " +
		"verhaal waar hij over gaat, en gaat alleen over dat verhaal.\n" +
		"Eerst het hoofdverhaal: wat er is gebeurd, en dan wat erachter zit of waar het toe leidt. Daarna de volgende " +
		"verhalen. De laatste regel noemt de overige verhalen, elk in een paar woorden. Begin elk verhaal met het nieuws; dat " +
		"staat vaak het duidelijkst in de titel.\n" +
		"Gebruik alleen feiten die bij dat verhaal staan. Elke zin voegt iets nieuws toe; zeg niets twee keer. Zeg wie of wat " +
		"een naam is als de feiten dat zeggen. Schrijf hele, vlotte zinnen van hooguit 25 woorden in je eigen woorden, geen " +
		"koppen. Rustig en precies: niet overdrijven, geen vragen, geen mening, en niets over de krant of het voorwoord zelf.\n" +
		"Sommige verhalen zijn in het Engels: vertel ze na in gewoon Nederlands, zoals een Nederlandse krant het zou " +
		"schrijven, en vertaal niet woord voor woord. Gebruik alleen woorden die echt bestaan. Zo heet het in het Nederlands: " +
		"torture = marteling, the crackdown = het harde optreden, detainees = gevangenen, strikes = aanvallen (of stakingen), " +
		"upended = ontwricht, intensified = opgevoerd, Ukrainians = Oekraïners, to sue = aanklagen, ruling = uitspraak, shelter = opvang, lawmakers = parlementariërs.",
	labels: [3]string{"HOOFDVERHAAL", "VOLGENDE VERHALEN", "LAATSTE REGEL"},
	also:   "Verder in deze editie: ",
	redo:   "FOUT IN EEN EERDERE VERSIE, SCHRIJF HET NU GOED",
	shot: [2]string{"HOOFDVERHAAL\n" +
		"[4] Kamer stemt voor sluiting laatste kolencentrales\n" +
		"- De Kamer stemde met 82 tegen 61 stemmen voor het sluiten van de laatste vier kolencentrales in 2030.\n" +
		"- De centrales leveren een tiende van de stroom. Minister Clara Vos rekent op windparken op zee.\n" +
		"- De vakbonden willen een garantie voor de 1900 werknemers.\n\n" +
		"VOLGENDE VERHALEN\n" +
		"[2] 'We will not move an inch': dock strike in third week\n" +
		"- Dock workers in Eastport want 6 percent more pay. Supermarkets are running short of fruit.\n" +
		"- Talks start again this week.\n" +
		"[7] Gegevens van 40.000 patiënten gestolen bij ziekenhuis\n" +
		"- Hackers hebben de dossiers van 40.000 patiënten van het Lindeziekenhuis buitgemaakt. Het ziekenhuis ontdekte dat pas na een maand.\n\n" +
		"LAATSTE REGEL\n" +
		"[5] Een ooievaarsnest boven de tramhalte\n" +
		"- Voor het eerst in veertig jaar broedt er een ooievaarspaar in de stad.\n" +
		"[9] Lost sketch was in the attic all along\n" +
		"- The Rowan Museum found a sketch that had been missing since 1951 in its own attic.",
		"[4] De laatste vier kolencentrales moeten in 2030 dicht, besloot de Kamer met 82 tegen 61 stemmen.\n" +
			"[4] Ze leveren nu nog een tiende van de stroom, die straks van windparken op zee moet komen.\n" +
			"[4] Voor de 1900 mensen die er werken is nog niets geregeld: de vakbonden vragen om een garantie.\n\n" +
			"[2] In Eastport staken de havenarbeiders al voor de derde week voor meer loon, en in de supermarkten raakt het fruit op.\n" +
			"[7] Hackers hebben de dossiers van 40.000 patiënten van het Lindeziekenhuis gestolen, wat pas na een maand werd ontdekt.\n\n" +
			"Verder in deze editie: [5] voor het eerst in veertig jaar broeden er ooievaars in de stad; " +
			"[9] een museum vindt een lang verloren schets terug op de eigen zolder."},
}

// noteTextFor is the note's text in a language: its own, or the English instructions without the example, which would
// pull the answer into English.
func noteTextFor(code, name string) noteText {
	switch code {
	case "en":
		return noteEnglish
	case "nl":
		return noteDutch
	}
	return noteText{system: fmt.Sprintf(noteSystem, name), labels: noteEnglish.labels, redo: noteEnglish.redo}
}

func runCover(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct {
		Date    string
		Lang    string
		Stories []story
	}
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	list, ns, _, err := storyList(in.Stories, coverMax, true, false)
	if err != nil {
		return nil, err
	}
	code, name, err := editionLang(in.Lang, in.Stories)
	if err != nil {
		return nil, err
	}
	p, err := pickStories(ctx, env, list, ns)
	if err != nil {
		return nil, err
	}
	byN := map[int]story{}
	for _, s := range in.Stories {
		byN[s.N] = s
	}
	paras, err := writeNote(ctx, env, code, name, p, byN)
	if err != nil {
		return nil, err
	}
	return map[string]any{"paragraphs": paras, "picked": p.all()}, nil
}

// picked is what the note is about.
type picked struct {
	main       int
	next, also []int
}

func (p picked) all() []int { return append(append([]int{p.main}, p.next...), p.also...) }

var pickRe = regexp.MustCompile(`\d+`)

// pickStories asks which stories the note is about. The list's own order fills what the model leaves open.
func pickStories(ctx context.Context, env *Env, list string, ns []int) (picked, error) {
	if len(ns) <= 3 {
		return picked{main: ns[0], next: ns[1:]}, nil
	}
	quiet := &Env{Complete: env.Complete}
	r := llm.Request{System: pickSystem, User: list, MaxTokens: 60, Temperature: 0.1, Grammar: fmt.Sprintf(`
root ::= "MAIN: " num "\nNEXT: " num ", " num "\nALSO: " num (", " num){1,%d}
num ::= %s
`, coverAlso-1, numsGrammar(ns))}
	got, err := step(ctx, quiet, r, nil, func(s string) ([]int, error) {
		var out []int
		for _, f := range pickRe.FindAllString(s, -1) {
			if n, _ := strconv.Atoi(f); slices.Contains(ns, n) && !slices.Contains(out, n) {
				out = append(out, n)
			}
		}
		return out, nil
	})
	if err != nil {
		return picked{}, err
	}
	for _, n := range ns {
		if len(got) >= 3 {
			break
		}
		if !slices.Contains(got, n) {
			got = append(got, n)
		}
	}
	return picked{main: got[0], next: got[1:3], also: got[3:]}, nil
}

// material renders a story for the writing step.
func material(b *strings.Builder, s story, facts bool) {
	fmt.Fprintf(b, "[%d] %s\n", s.N, strings.TrimSpace(s.Title))
	if d := strings.TrimSpace(s.Dek); d != "" {
		b.WriteString("- " + d + "\n")
	}
	if !facts {
		return
	}
	for _, f := range s.Facts[:min(len(s.Facts), coverFacts)] {
		if f = capLine(f, coverFact); f != "" {
			b.WriteString("- " + f + "\n")
		}
	}
}

// block is what a note says about one story: the sentences that hold.
type block struct {
	lines []citedOut
	wrong []string // what was wrong with the others
	names int      // names that the story does not have
}

// better reports whether a tells its story better than b: it says something at all, then the least was wrong.
func (a block) better(b block) bool {
	if (len(a.lines) > 0) != (len(b.lines) > 0) {
		return len(a.lines) > 0
	}
	if len(a.wrong) != len(b.wrong) {
		return len(a.wrong) < len(b.wrong)
	}
	return a.names < b.names
}

// writeNote writes the note, and once more when something in it is wrong, told what. Each story keeps its best version,
// so a mistake about one costs the others nothing.
func writeNote(ctx context.Context, env *Env, code, name string, p picked, byN map[int]story) ([][]citedOut, error) {
	t := noteTextFor(code, name)
	r := noteRequest(t, p, byN)
	facts := r.User
	// Only what counts in the end is shown, all at once.
	quiet := &Env{Complete: env.Complete}
	best := map[int]block{}
	for try := 0; try < noteDrafts || try < noteTries && len(best[p.main].lines) == 0; try++ {
		draft, err := step(ctx, quiet, r, nil, parseNote)
		if err != nil {
			return nil, err
		}
		var wrong []string
		for _, n := range p.all() {
			old, had := best[n]
			if had && len(old.wrong) == 0 {
				continue
			}
			b, err := checkBlock(ctx, quiet, draft[n], byN[n])
			if err != nil {
				return nil, err
			}
			if !had || b.better(old) {
				best[n] = b
			}
			for _, w := range b.wrong {
				wrong = append(wrong, fmt.Sprintf("[%d] %s", n, w))
			}
		}
		if len(wrong) == 0 {
			break
		}
		r.User = facts + "\n\n" + t.redo + "\n" + strings.Join(wrong, "\n")
	}
	paras := notePara(t, p, best)
	if len(paras) == 0 {
		return nil, ErrModel
	}
	env.emit(noteProse(paras))
	return paras, nil
}

// notePara puts the stories' sentences in the contract's shape: the main story, the next ones, and one closing sentence
// that cites all of its stories.
func notePara(t noteText, p picked, best map[int]block) [][]citedOut {
	var next []citedOut
	for _, n := range p.next {
		next = append(next, best[n].lines...)
	}
	var texts []string
	var ns []int
	for _, n := range p.also {
		for _, l := range best[n].lines {
			texts, ns = append(texts, strings.TrimSuffix(l.Text, ".")), append(ns, n)
		}
	}
	var out [][]citedOut
	for _, para := range [][]citedOut{best[p.main].lines, next} {
		if len(para) > 0 {
			out = append(out, para)
		}
	}
	if len(texts) > 0 {
		text := t.also + strings.Join(texts, "; ") + "."
		r, size := utf8.DecodeRuneInString(text)
		out = append(out, []citedOut{{string(unicode.ToUpper(r)) + text[size:], ns}})
	}
	return out
}

// noteRequest is the writing step. The grammar puts the number of its story before each sentence: the model then writes
// about that story, and the citation is right by construction.
func noteRequest(t noteText, p picked, byN map[int]story) llm.Request {
	var b, g strings.Builder
	lines := func(n, most int) {
		l := strconv.Quote(fmt.Sprintf("[%d] ", n)) + " sent"
		g.WriteString(l)
		if k := noteRoom(byN[n], most); k > 1 {
			fmt.Fprintf(&g, ` ("\n" %s){%d,%d}`, l, k/2, k-1)
		}
	}
	g.WriteString("root ::= ")
	b.WriteString(t.labels[0] + "\n")
	material(&b, byN[p.main], true)
	lines(p.main, 3)
	if len(p.next) > 0 {
		b.WriteString("\n" + t.labels[1] + "\n")
		sep := ` "\n\n" `
		for _, n := range p.next {
			material(&b, byN[n], true)
			g.WriteString(sep)
			lines(n, 2)
			sep = ` "\n" `
		}
	}
	if len(p.also) > 0 {
		b.WriteString("\n" + t.labels[2] + "\n")
		sep := ` "\n\n" ` + strconv.Quote(t.also) + " "
		for _, n := range p.also {
			material(&b, byN[n], false)
			g.WriteString(sep + strconv.Quote(fmt.Sprintf("[%d] ", n)) + " item")
			sep = ` "; " `
		}
		g.WriteString(` "."`)
	}
	// A full stop with a space after it ends the sentence, so a line never holds two; an initial (Anna B. Smit) may.
	g.WriteString(`
sent ::= (ch | [.!?] mid | " " [A-Z] ". "){20,240} "."
item ::= (ich | [.] mid | " " [A-Z] ". "){10,130}
ch ::= [^\n\[\].!?]
ich ::= [^\n\[\].!?;]
mid ::= [^\n\[\].!? ]
`)
	r := llm.Request{System: t.system, User: strings.TrimSpace(b.String()), Grammar: g.String(), MaxTokens: 700, Temperature: factTemp}
	if t.shot[0] != "" {
		r.Shots = [][2]string{t.shot}
	}
	return r
}

// noteRoom is how many sentences a story's facts carry: with little to tell, a small model says it twice.
func noteRoom(s story, most int) int {
	words := wordCount(s.Dek)
	for _, f := range s.Facts {
		words += wordCount(f)
	}
	return max(1, min(most, words/22))
}

// noteNumRe finds the numbers that stand before what is said of a story, at the start of a line or of a closing part.
var noteNumRe = regexp.MustCompile(`\[(\d+)\] `)

// parseNote reads a draft into what it says of each story: the grammar puts a story's number before every sentence and
// before every part of the closing line.
func parseNote(s string) (map[int][]string, error) {
	out := map[int][]string{}
	for _, l := range strings.Split(s, "\n") {
		at := noteNumRe.FindAllStringSubmatchIndex(l, -1)
		for i, m := range at {
			end := len(l)
			if i+1 < len(at) {
				end = at[i+1][0]
			}
			text := strings.TrimSuffix(strings.TrimSpace(l[m[1]:end]), ";")
			if n, _ := strconv.Atoi(l[m[2]:m[3]]); text != "" {
				out[n] = append(out[n], text)
			}
		}
	}
	if len(out) == 0 {
		return nil, ErrModel
	}
	return out, nil
}

// noteProse is the note as a reader sees it, one paragraph per line, without the story numbers.
func noteProse(paras [][]citedOut) string {
	out := make([]string, len(paras))
	for i, p := range paras {
		sents := make([]string, len(p))
		for j, l := range p {
			sents[j] = l.Text
		}
		out[i] = strings.Join(sents, " ")
	}
	return strings.Join(out, "\n")
}

// checkBlock keeps the sentences about a story that hold. Wrong is a figure or weekday the story does not have, and what
// the model finds wrong when it reads the sentence beside the facts. When the first sentence is wrong the rest goes too,
// as it leans on it. A sentence that says the one before it again is left out without a word. A name the story does not
// have only counts, as it can be a translation (Germany, Duitsland).
func checkBlock(ctx context.Context, env *Env, texts []string, s story) (block, error) {
	var b block
	for _, text := range texts {
		if k := len(b.lines); k > 0 && repeats(b.lines[k-1].Text, text) {
			continue
		}
		why := strangeFigure(text, s)
		if why == "" {
			var err error
			if why, err = contradicts(ctx, env, text, s); err != nil {
				return b, err
			}
		}
		if why != "" {
			b.wrong = append(b.wrong, why)
			if len(b.lines) == 0 {
				break
			}
			continue
		}
		b.names += strangeNames(text, s)
		b.lines = append(b.lines, citedOut{text, []int{s.N}})
	}
	return b, nil
}

const checkSystem = "You check a sentence of a newspaper against the facts it was written from. The sentence is a short " +
	"retelling, often a translation: other words, rounding and leaving things out are fine.\n" +
	"Compare who did what, to whom, where and how much. Answer with one line:\n" +
	"\"FINE\" when the facts say so, in any words;\n" +
	"\"SHORT\" when it only leaves something out;\n" +
	"\"WRONG: \" and at most 12 words when it says something the facts contradict or do not say."

// contradicts asks the model what a sentence says that its story does not ("" when it holds). Having a word for "leaves something
// out" keeps it from calling that wrong; saying what is wrong makes it look before it judges.
func contradicts(ctx context.Context, env *Env, text string, s story) (string, error) {
	var b strings.Builder
	b.WriteString("FACTS\n")
	material(&b, s, true)
	b.WriteString("\nSENTENCE\n" + text)
	r := llm.Request{System: checkSystem, User: b.String(), MaxTokens: 60, Temperature: 0.1,
		Grammar: `root ::= "FINE" | "SHORT" | "WRONG: " [^\n]{4,120}`}
	return step(ctx, env, r, nil, func(s string) (string, error) {
		why, _ := strings.CutPrefix(s, "WRONG: ")
		if why == s {
			return "", nil
		}
		return strings.TrimSpace(why), nil
	})
}

var (
	figureRe = regexp.MustCompile(`\d+(?:[.,:]\d+)*`)
	nameRe   = regexp.MustCompile(`\p{Lu}[\p{L}\p{N}]{3,}`)
	wordRe   = regexp.MustCompile(`\p{L}{5,}`)
	// A figure without its separators: 1,900 and 1.900 are one figure, and so are 1.9 and 1,9.
	plainFigure = strings.NewReplacer(".", "", ",", "", ":", "")
)

func storyText(s story) string {
	var b strings.Builder
	material(&b, s, true)
	_, text, _ := strings.Cut(b.String(), "] ") // the story's number is no fact
	return text
}

// weekdays are the days as the note's languages write them, Monday first.
var weekdays = [7][2]string{{"monday", "maandag"}, {"tuesday", "dinsdag"}, {"wednesday", "woensdag"}, {"thursday", "donderdag"},
	{"friday", "vrijdag"}, {"saturday", "zaterdag"}, {"sunday", "zondag"}}

// strangeFigure is the figure or weekday of a sentence that its story does not have, "" when there is none.
func strangeFigure(text string, s story) string {
	src := strings.ToLower(storyText(s))
	known := map[string]bool{}
	for _, x := range figureRe.FindAllString(src, -1) {
		known[plainFigure.Replace(x)] = true
	}
	for _, x := range figureRe.FindAllString(text, -1) {
		if !known[plainFigure.Replace(x)] {
			return "The facts do not have " + x + "."
		}
	}
	low := strings.ToLower(text)
	for _, d := range weekdays {
		for _, x := range d {
			if strings.Contains(low, x) && !strings.Contains(src, d[0]) && !strings.Contains(src, d[1]) {
				return "The facts do not say " + x + "."
			}
		}
	}
	return ""
}

// strangeNames counts the capitalised words inside a sentence that its story does not have.
func strangeNames(text string, s story) int {
	low := strings.ToLower(storyText(s))
	n := 0
	for _, at := range nameRe.FindAllStringIndex(text, -1) {
		if at[0] > 0 && !strings.Contains(low, strings.ToLower(text[at[0]:at[1]])) {
			n++
		}
	}
	return n
}

// repeats reports whether b says little that a did not: most of its longer words are in a.
func repeats(a, b string) bool {
	in := strings.ToLower(a)
	words := wordRe.FindAllString(strings.ToLower(b), -1)
	same := 0
	for _, w := range words {
		if strings.Contains(in, w) {
			same++
		}
	}
	return len(words) > 0 && same*3 >= len(words)*2
}
