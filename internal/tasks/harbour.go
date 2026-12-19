package tasks

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"compass/internal/llm"
)

// Harbour: thread gists, update lines, recipes, quick replies.

func init() {
	register(&Task{Name: "thread_gist", Version: 5, Run: runThreadGist})
	register(&Task{Name: "mail_line", Version: 3, Run: runMailLine})
	register(&Task{Name: "recipe", Version: 2, Run: runRecipe})
	register(&Task{Name: "quick_replies", Version: 4, Run: runQuickReplies})
}

// quoteCut drops quoted earlier messages from a mail body: "> " lines and everything after an "On … wrote:" line.
var quoteHeader = regexp.MustCompile(`(?im)^(on .{5,200} wrote:|op .{5,200} (schreef|geschreven).{0,40}:|am .{5,200} schrieb .{0,80}:|le .{5,200} a écrit\s*:|-{2,} ?(original message|oorspronkelijk bericht|forwarded message|doorgestuurd bericht) ?-{2,}|from: .+\n(sent|date|verzonden|datum): )`)

func stripQuotes(s string) string {
	if loc := quoteHeader.FindStringIndex(s); loc != nil && loc[0] > 0 {
		s = s[:loc[0]]
	}
	var keep []string
	for _, l := range strings.Split(s, "\n") {
		if strings.HasPrefix(strings.TrimSpace(l), ">") {
			continue
		}
		keep = append(keep, l)
	}
	return strings.TrimSpace(strings.Join(keep, "\n"))
}

const threadSystem = "You get an e-mail thread, oldest message first; each message says who wrote it. Sum it up in two " +
	"or three short sentences in %s, each on its own line after 'G: ', each at most 20 words:\n" +
	"1. who asks or proposes what (or, without a question, what the thread is about);\n" +
	"2. what was answered or decided so far, by whom;\n" +
	"3. what is still open for you (an answer you owe, a choice to make), only when something is.\n" +
	"The reader is %s and is called 'you' (messages from the reader are marked 'from you'); never write the reader's " +
	"name. Use first names for the others. Only what the messages say: no advice, no dates or names they do not give.%s"

// threadStyle is a language note in that language: a 4B model writes better Dutch when told in Dutch what good Dutch
// looks like (word order, the reader as "je", no anglicisms), together with a worked example in Dutch.
var threadStyle = map[string]string{
	"en": "\nWrite plain, natural English.",
	"nl": "\nSchrijf in gewoon, correct Nederlands, zoals een Nederlander het zou zeggen: korte zinnen, het werkwoord op " +
		"de goede plek, geen Engelse woorden of letterlijk vertaalde zinnen. Spreek de lezer aan met 'je' of 'jij' " +
		"(je hebt, je bent, heb je, kun je), nooit met 'u', 'hij', 'zij' of de naam.",
}

// threadShots are worked examples in the gist language; %[1]s is the reader.
var threadShots = map[string][2]string{
	"en": {"--- Message 1, from Priya, Mon 2 Mar 09:12\nCould someone water my plants while I'm away from 3 to 10 March?\n\n" +
		"--- Message 2, from you, Mon 2 Mar 10:05\nI can do the first weekend, but not the week after.\n\n" +
		"--- Message 3, from Owen, Mon 2 Mar 12:30\nThen I'll take the weekdays. Priya, where do you keep the key?\n\n",
		"G: Priya asks who can water her plants while she is away from 3 to 10 March.\n" +
			"G: You offered the first weekend; Owen takes the weekdays and asked Priya where the key is."},
	"nl": {"--- Message 1, from Anke, Mon 2 Nov 09:12\nWie wil er zaterdag op de clubdag achter de bar staan? We hebben nog twee " +
		"mensen nodig, van 12 tot 4 uur.\n\n--- Message 2, from Ruud, Mon 2 Nov 10:40\nIk kan van 12 tot 2. Daarna moet ik weg.\n\n" +
		"--- Message 3, from Anke, Mon 2 Nov 12:05\nTop, dank je Ruud! %[1]s, kun jij van 2 tot 4?\n\n" +
		"(%[1]s, the reader, has not written in this thread.)\n",
		"G: Anke zoekt twee mensen voor de bar op de clubdag van zaterdag, van 12 tot 4 uur.\n" +
			"G: Ruud staat er van 12 tot 2 uur.\n" +
			"G: Anke vraagt of jij van 2 tot 4 uur kunt; dat moet je haar nog laten weten."},
}

// threadGistGrammar is two or three sentences, one per line.
const threadGistGrammar = `root ::= "G: " line ("\nG: " line){1,2}
line ::= [^\n]{8,170}`

func runThreadGist(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct {
		Me       string
		Messages []struct{ From, Sent, Text string }
	}
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	if len(in.Messages) == 0 {
		return nil, badInput("messages are missing")
	}
	msgs := in.Messages
	if len(msgs) > 20 {
		msgs = msgs[len(msgs)-20:]
	}
	// At most about 3000 words in all: the newest messages in full (300 words), older ones shortened.
	bodies := make([]string, len(msgs))
	total := 0
	for i := len(msgs) - 1; i >= 0; i-- {
		limit := 300
		if total > 2400 {
			limit = 40
		}
		bodies[i] = capWords(stripQuotes(msgs[i].Text), limit, 0)
		total += wordCount(bodies[i])
	}
	me := in.Me
	if me == "" {
		me = "the reader"
	}
	var b strings.Builder
	var all strings.Builder
	wrote := false
	for i, m := range msgs {
		from := m.From
		if in.Me != "" && strings.Contains(strings.ToLower(m.From), strings.ToLower(in.Me)) {
			from, wrote = "you", true
		}
		fmt.Fprintf(&b, "--- Message %d, from %s, %s\n%s\n\n", i+1, from, sentLabel(m.Sent), bodies[i])
		all.WriteString(bodies[i] + "\n")
	}
	if !wrote {
		fmt.Fprintf(&b, "(%s, the reader, has not written in this thread.)\n", me)
	}
	code, name, err := langOf("", all.String())
	if err != nil {
		return nil, err
	}
	r := llm.Request{System: fmt.Sprintf(threadSystem, name, me, threadStyle[code]), Grammar: threadGistGrammar, MaxTokens: 200,
		Temperature: 0.2, User: b.String()}
	if shot, ok := threadShots[code]; ok {
		r.Shots = [][2]string{{strings.ReplaceAll(shot[0], "%[1]s", me), shot[1]}}
	}
	return step(ctx, env, r, humanLines([]string{"G: "}, false), func(s string) (map[string]string, error) {
		var sentences []string
		for _, v := range lineValues(s, "G: ") {
			if l := sentence(youForReader(strings.TrimSpace(v[1]), in.Me, code)); l != "" {
				sentences = append(sentences, l)
			}
		}
		if len(sentences) == 0 {
			return nil, ErrModel
		}
		return map[string]string{"gist": strings.Join(sentences[:min(len(sentences), 3)], " ")}, nil
	})
}

// sentLabel is a message's time as people read it ("Mon 8 Dec 10:00"); anything else is passed on as it is.
func sentLabel(s string) string {
	if t, err := time.Parse(time.RFC3339, s); err == nil {
		return t.Format("Mon 2 Jan 15:04")
	}
	return s
}

// gistNumber is a "1. " the model may copy from the prompt's list.
var gistNumber = regexp.MustCompile(`^\s*[1-3][.)]\s+`)

// sentence ends a gist line with a full stop when the model left it open, so the lines read as one short paragraph.
func sentence(l string) string {
	l = strings.TrimSpace(gistNumber.ReplaceAllString(l, ""))
	if l == "" {
		return ""
	}
	if r, _ := utf8.DecodeLastRuneInString(l); !strings.ContainsRune(".!?…", r) {
		l += "."
	}
	return l
}

// plainVerb is the "you" form of an English present-tense verb in the third person ("says" → "say", "has" → "have");
// any other word (a past tense, an adverb) is left as it is.
func plainVerb(w string) string {
	switch strings.ToLower(w) {
	case "is":
		return "are"
	case "was":
		return "were"
	case "has":
		return "have"
	case "does":
		return "do"
	case "goes":
		return "go"
	}
	switch {
	case len(w) > 4 && strings.HasSuffix(w, "ies"):
		return w[:len(w)-3] + "y"
	case len(w) > 4 && (strings.HasSuffix(w, "ches") || strings.HasSuffix(w, "shes") || strings.HasSuffix(w, "sses") || strings.HasSuffix(w, "xes")):
		return w[:len(w)-2]
	case len(w) > 3 && strings.HasSuffix(w, "s") && !strings.HasSuffix(w, "ss") && !strings.HasSuffix(w, "us"):
		return w[:len(w)-1]
	}
	return w
}

// youForReader puts "you" where the model still wrote the reader's name ("Koos asked if Sam could drive" →
// "Koos asked if you could drive"; Dutch "je", "jou" after a preposition), the full name before the first name. Other
// languages are left as they are.
func youForReader(gist, me, code string) string {
	you, your := map[string]string{"en": "you", "nl": "je"}[code], map[string]string{"en": "your", "nl": "je"}[code]
	names := strings.Fields(me)
	if you == "" || len(names) == 0 {
		return gist
	}
	for _, n := range []string{strings.TrimSpace(me), names[0]} {
		q := regexp.QuoteMeta(n)
		gist = regexp.MustCompile(`(?i)\b`+q+`(?:'s|’s)\b`).ReplaceAllString(gist, your)
		if code == "en" { // as the subject the verb follows: "Sam says" → "you say"
			subj := regexp.MustCompile(`(?i)(^|[;,.:]\s+|\b(?:and|but|while|if|whether|that|so|then|because|when)\s+)` + q +
				`\s+((?:still|also|already|just|now|never|always|only)\s+)?([a-z]+)\b`)
			gist = subj.ReplaceAllStringFunc(gist, func(m string) string {
				p := subj.FindStringSubmatch(m)
				return p[1] + you + " " + p[2] + plainVerb(p[3])
			})
		}
		if code == "nl" {
			// After a preposition the stressed form: "aan Sam" → "aan jou", "van Sam" → "van jou"; as the subject the
			// two verbs whose je-form differs: "Sam heeft" → "je hebt", "Sam is" → "je bent".
			gist = regexp.MustCompile(`(?i)\b(aan|voor|met|bij|van|naar|door|over|op|om|tegen|zonder|na|naast|tussen|dan)\s+`+q+`\b`).
				ReplaceAllString(gist, "$1 jou")
			gist = regexp.MustCompile(`(?i)\b`+q+`\s+heeft\b`).ReplaceAllString(gist, "je hebt")
			gist = regexp.MustCompile(`(?i)\b`+q+`\s+is\b`).ReplaceAllString(gist, "je bent")
		}
		gist = regexp.MustCompile(`(?i)\b`+q+`\b`).ReplaceAllString(gist, you)
	}
	if strings.HasPrefix(gist, you) || strings.HasPrefix(gist, your) {
		gist = strings.ToUpper(gist[:1]) + gist[1:]
	}
	return gist
}

const mailLineSystem = "You get an update or newsletter e-mail. Write one line, after 'L: ', of at most 20 words in %s " +
	"that says what is in it: the concrete news, offers or changes, two or three of them when there are more, the most useful first. " +
	"Give each its own detail: the day or date it happens, the price or the percentage. Never shorten a fact so that it " +
	"says something else ('closed on 1 January', not 'closed'); rather leave a whole fact out. Do not say " +
	"that it is a newsletter or an e-mail, do not name the sender, no hype."

func runMailLine(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct{ Subject, From, Text string }
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	text := capWords(in.Text, 600, 0)
	if text == "" && in.Subject == "" {
		return nil, badInput("text is empty")
	}
	code, name, err := langOf("", in.Subject+"\n"+text)
	if err != nil {
		return nil, err
	}
	r := llm.Request{System: fmt.Sprintf(mailLineSystem, name) + proseStyle[code], Temperature: factTemp, Grammar: `root ::= "L: " [^\n]{8,170}`, MaxTokens: 70,
		User: fmt.Sprintf("From: %s\nSubject: %s\n\n%s", in.From, in.Subject, text)}
	return step(ctx, env, r, humanLines([]string{"L: "}, false), func(s string) (map[string]string, error) {
		v, ok := strings.CutPrefix(strings.TrimSpace(s), "L: ")
		if !ok {
			return nil, ErrModel
		}
		return map[string]string{"line": strings.TrimSpace(v)}, nil
	})
}

const recipeSystem = "You copy a recipe from a web page or e-mail into a clean form, in the text's language. Lines:\n" +
	"T: the recipe's name.\n" +
	"S: the number of servings as a number, or - when the text gives none.\n" +
	"I: one line per ingredient, with its quantity and unit exactly as the text gives them; never add a quantity, unit " +
	"or ingredient the text does not give.\n" +
	"P: one line per step, in order, in the text's words, shortened where long.\n" +
	"Leave out stories, ads, comments and nutrition facts. If the text holds no recipe, write NONE."

const recipeGrammar = `
root ::= "NONE" | "T: " [^\n]+ "\nS: " ("-" | [1-9] [0-9]?) ing+ step+
ing ::= "\nI: " [^\n]+
step ::= "\nP: " [^\n]+
`

func runRecipe(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct{ Text, URL string }
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	text := capWords(in.Text, 2000, 0)
	if wordCount(text) < 15 {
		return nil, badInput("text is too short for a recipe")
	}
	r := llm.Request{System: recipeSystem, Grammar: recipeGrammar, MaxTokens: 1500, Temperature: 0.2, User: text}
	type out struct {
		Title       string   `json:"title"`
		Servings    int      `json:"servings,omitempty"`
		Ingredients []string `json:"ingredients"`
		Steps       []string `json:"steps"`
	}
	human := func(s string) string {
		var b []string
		for _, l := range strings.Split(s, "\n") {
			switch {
			case strings.HasPrefix(l, "T: "):
				b = append(b, l[3:])
			case strings.HasPrefix(l, "I: "):
				b = append(b, "• "+l[3:])
			case strings.HasPrefix(l, "P: "):
				b = append(b, l[3:])
			}
		}
		return strings.Join(b, "\n")
	}
	var none bool
	o, err := step(ctx, env, r, human, func(s string) (out, error) {
		if strings.TrimSpace(s) == "NONE" {
			none = true
			return out{}, nil
		}
		var o out
		for _, v := range lineValues(s, "T: ", "S: ", "I: ", "P: ") {
			switch v[0] {
			case "T: ":
				o.Title = v[1]
			case "S: ":
				o.Servings, _ = strconv.Atoi(v[1])
			case "I: ":
				o.Ingredients = append(o.Ingredients, v[1])
			case "P: ":
				o.Steps = append(o.Steps, v[1])
			}
		}
		o.Ingredients = o.Ingredients[:min(len(o.Ingredients), 60)]
		o.Steps = o.Steps[:min(len(o.Steps), 40)]
		if o.Title == "" || len(o.Ingredients) == 0 || len(o.Steps) == 0 {
			return o, ErrModel
		}
		return o, nil
	})
	if err != nil {
		return nil, err
	}
	if none {
		return nil, unsupported("the text holds no recipe")
	}
	return o, nil
}

const repliesSystem = "You suggest short replies the reader, %s, could send to an e-mail. Only when the mail asks the " +
	"reader something (a question, a request, an invitation, a choice) suggest 2 or 3 replies, one per line after 'R: ', " +
	"each at most 12 words, written as the reader in %s, without greeting or signature. Each reply is one clear, " +
	"consistent answer: a yes, a no, or a question back; never yes and no in one reply. Answer what the mail asks.\n" +
	"Never add a fact: no day, date, time, place, amount, name or plan that the mail does not give. When the mail " +
	"proposes a day or time, accept or decline that one. When it asks the reader to choose a day, time or amount, do " +
	"not choose one (you do not know the reader's calendar): ask which suits them, or say the reader will let them " +
	"know. Below the mail are the days, times and amounts it gives; only those may appear in a reply. When the mail " +
	"asks the reader nothing (news, a notice, a receipt, a newsletter), write NONE."

const repliesGrammar = `root ::= "NONE" | "R: " [^\n]{2,90} ("\nR: " [^\n]{2,90}){1,2}`

// repliesSystemNL is the same brief in Dutch: told in English to write Dutch, the 4B model writes stilted, half
// translated replies ("Welke som zou u willen vragen?") and sometimes answers as the sender; told in Dutch, in the
// reader's own voice, it writes plain short Dutch.
const repliesSystemNL = "Je bedenkt korte antwoorden die %[1]s, de ontvanger van de mail, kan terugsturen. Alleen als de " +
	"mail %[1]s iets vraagt (een vraag, een verzoek, een uitnodiging, een keuze) geef je 2 of 3 antwoorden, elk op een " +
	"eigen regel na 'R: ', elk hooguit 12 woorden, door %[1]s zelf geschreven in de ik-vorm, zonder aanhef of " +
	"afsluiting. Elk antwoord is één duidelijk antwoord: ja, nee of een wedervraag; nooit ja en nee in één antwoord. " +
	"Beantwoord wat de mail vraagt.\nVerzin niets: geen dag, datum, tijd, plaats, bedrag, naam of plan dat niet in de " +
	"mail staat. Stelt de mail een dag of tijd voor, zeg dan ja of nee op die dag of tijd. Vraagt de mail om een dag, " +
	"tijd of bedrag te kiezen, kies dan niets (je kent de agenda niet): vraag wat de afzender uitkomt, of zeg dat je het " +
	"laat weten. Onder de mail staan de dagen, tijden en bedragen die erin staan; alleen die mogen in een antwoord " +
	"staan. Vraagt de mail niets (nieuws, een mededeling, een bon, een nieuwsbrief), schrijf dan NONE.\nSchrijf kort, " +
	"gewoon en correct Nederlands, zoals je een berichtje stuurt. Gebruikt de mail 'u', antwoord dan met 'u'; anders " +
	"met 'je'."

// repliesShots show, in the reply language, a mail that proposes a day (answered about that day) and one that asks
// the reader to pick a day (answered with a question back, never a made-up day).
var repliesShots = map[string][][2]string{
	"en": {
		{"From: Ben\nTo: %s\nSubject: Coffee\n\nAre you free for a coffee on Thursday morning? I can bring the draft.\n\n" +
			"(Days, times and amounts in this mail: Thursday, morning.)",
			"R: Yes, Thursday morning works for me!\nR: Sorry, I can't make Thursday morning.\nR: Sounds good, what time suits you?"},
		{"From: Ruth\nTo: %s\nSubject: Ladder\n\nCould I come and fetch the ladder sometime? Tell me when suits you.\n\n" +
			"(Days, times and amounts in this mail: none.)",
			"R: Sure! Which day suits you best?\nR: Of course, I'll let you know when I'm home."},
	},
	"nl": {
		{"From: Linda\nTo: %s\nSubject: Etentje\n\nHoi! Zin om zaterdagavond bij ons te komen eten? Neem je de kinderen ook mee?\n\n" +
			"(Dagen, tijden en bedragen in deze mail: zaterdagavond.)",
			"R: Gezellig, we komen graag, met de kinderen!\nR: Wat jammer, zaterdagavond kunnen we niet.\nR: Leuk! Hoe laat verwachten jullie ons?"},
		{"From: Ruud\nTo: %s\nSubject: Ladder\n\nKan ik binnenkort de ladder komen ophalen? Laat maar weten wanneer het jou uitkomt.\n\n" +
			"(Dagen, tijden en bedragen in deze mail: geen.)",
			"R: Prima! Welke dag komt jou het best uit?\nR: Natuurlijk, ik laat je weten wanneer ik thuis ben."},
	},
}

func runQuickReplies(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct{ Subject, From, Text, Me, Lang string }
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	text := capWords(stripQuotes(in.Text), 600, 0)
	if text == "" {
		return nil, badInput("text is empty")
	}
	code, name, err := langOf(in.Lang, in.Subject+"\n"+text)
	if err != nil {
		return nil, err
	}
	me := in.Me
	if me == "" {
		me = "the recipient"
	}
	source := in.Subject + "\n" + text
	given := "none"
	if w := mailWhen(source); len(w) > 0 {
		given = strings.Join(w, ", ")
	}
	label := "Days, times and amounts in this mail"
	if code == "nl" {
		label = "Dagen, tijden en bedragen in deze mail"
		if given == "none" {
			given = "geen"
		}
	}
	system := fmt.Sprintf(repliesSystem, me, name)
	if code == "nl" {
		system = fmt.Sprintf(repliesSystemNL, me)
	}
	r := llm.Request{System: system, MaxTokens: 120, Grammar: repliesGrammar, Temperature: 0.3, PresencePenalty: 0.3,
		User: fmt.Sprintf("From: %s\nTo: %s\nSubject: %s\n\n%s\n\n(%s: %s.)", in.From, me, in.Subject, text, label, given)}
	for _, shot := range repliesShots[code] {
		r.Shots = append(r.Shots, [2]string{fmt.Sprintf(shot[0], me), shot[1]})
	}
	parse := func(s string) ([]string, error) {
		out := []string{}
		for _, v := range lineValues(s, "R: ") {
			// The model sometimes answers two questions in one line with a second marker inside it.
			out = append(out, strings.TrimSpace(strings.ReplaceAll(v[1], " R: ", " ")))
		}
		return out, nil
	}
	// The replies are checked before anyone sees them, so they are not streamed as they are written.
	quiet := &Env{Complete: env.Complete}
	replies, err := step(ctx, quiet, r, nil, parse)
	if err != nil {
		return nil, err
	}
	// A reply that names a day, time or amount the mail does not give is dropped; when one was, the replies are
	// written again once, told what to leave out, and the set with more clean replies wins.
	clean := func(rs []string) ([]string, []string) {
		kept, bad := []string{}, []string{}
		for _, rep := range rs {
			if w := newWhen(rep, source); len(w) > 0 {
				bad = append(bad, w...)
			} else {
				kept = append(kept, rep)
			}
		}
		return kept, bad
	}
	kept, bad := clean(replies)
	if len(bad) > 0 {
		r.User += fmt.Sprintf("\n\nThe mail does not give %s: leave that out.", strings.Join(bad, ", "))
		r.Temperature, r.PresencePenalty = 0.3, 0
		if again, err := step(ctx, quiet, r, nil, parse); err == nil {
			if k, _ := clean(again); len(k) >= len(kept) {
				kept = k
			}
		} else if ctx.Err() != nil {
			return nil, err
		}
	}
	env.emit(strings.Join(kept, "\n"))
	return map[string]any{"replies": kept}, nil
}
