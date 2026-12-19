package tasks

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"compass/internal/lang"
	"compass/internal/llm"
)

// Lighthouse: article summaries and the written parts of an edition.

const summarySystem = "You summarise articles for a calm reading app. Use only facts stated in the article; never add numbers, " +
	"names or claims that are not there. Plain, specific sentences, no hype.\n" +
	"Write five lines. Line 1, after 'D: ', is one sentence of at most 25 words on what happened or what the " +
	"piece argues. Lines 2 to 4, each after '- ', give three further facts from the article, one short sentence of at most 20 words " +
	"each. Line 5, after 'T: ', gives 1 to 3 lowercase topic tags in English (also for articles in other languages), comma separated."

const summaryGrammar = `
root ::= "D: " dek "\n- " pt "\n- " pt "\n- " pt "\nT: " tag (", " tag){0,2}
dek ::= [^\n]{10,220}
pt ::= [^\n]{10,170}
tag ::= [a-z0-9] [a-z0-9 '-]{1,30}
`

var summaryRe = regexp.MustCompile(`^D: (.*)\n- (.*)\n- (.*)\n- (.*)\nT: (.*)$`)

func init() {
	register(&Task{Name: "summary", Version: 3, Run: runSummary})
	register(&Task{Name: "cover", Version: 3, Run: runCover})
	register(&Task{Name: "section", Version: 1, Run: runSection})
	register(&Task{Name: "digest", Version: 2, Run: runDigest})
	register(&Task{Name: "translate", Version: 3, Run: runTranslate})
}

func runSummary(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct{ Title, Text, Lang string }
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	if wordCount(in.Text) < 20 {
		return nil, badInput("text is too short to summarise")
	}
	text := capWords(in.Text, 900, 120)
	code, name, err := langOf(in.Lang, in.Title+"\n"+in.Text)
	if err != nil {
		return nil, err
	}
	r := llm.Request{System: summarySystem + proseStyle[code], Grammar: summaryGrammar, MaxTokens: 400, Temperature: factTemp,
		User: fmt.Sprintf("Write the summary in %s.\n\nTitle: %s\n\n%s", name, in.Title, text)}
	type out struct {
		Lang   string   `json:"lang"`
		Dek    string   `json:"dek"`
		Points []string `json:"points"`
		Topics []string `json:"topics"`
	}
	return step(ctx, env, r, humanLines([]string{"D: ", "- "}, false), func(s string) (out, error) {
		m := summaryRe.FindStringSubmatch(strings.TrimSpace(s))
		if m == nil {
			return out{}, ErrModel
		}
		o := out{Lang: code, Dek: m[1], Points: []string{m[2], m[3], m[4]}}
		seen := map[string]bool{}
		for _, t := range strings.Split(m[5], ",") {
			t = strings.TrimSpace(t)
			if t != "" && !seen[t] {
				seen[t] = true
				o.Topics = append(o.Topics, t)
			}
		}
		return o, nil
	})
}

type story struct {
	N      int    `json:"n"`
	Title  string `json:"title"`
	Dek    string `json:"dek"`
	Source string `json:"source"`
	Date   string `json:"date"`
}

type citedOut struct {
	Text    string `json:"text"`
	Stories []int  `json:"stories"`
}

// storyList checks the stories and renders them for the prompt.
func storyList(st []story, max int, withSource, withDate bool) (string, []int, map[int]bool, error) {
	if len(st) == 0 {
		return "", nil, nil, badInput("stories are missing")
	}
	if len(st) > max {
		st = st[:max]
	}
	var b strings.Builder
	valid := map[int]bool{}
	var ns []int
	for _, s := range st {
		if s.N <= 0 || valid[s.N] {
			return "", nil, nil, badInput("every story needs its own positive number n")
		}
		valid[s.N] = true
		ns = append(ns, s.N)
		fmt.Fprintf(&b, "%d. ", s.N)
		if withSource && s.Source != "" {
			fmt.Fprintf(&b, "(%s) ", s.Source)
		}
		if withDate && s.Date != "" {
			fmt.Fprintf(&b, "[%s] ", s.Date)
		}
		b.WriteString(strings.TrimSpace(s.Title))
		if d := strings.TrimSpace(s.Dek); d != "" {
			b.WriteString(": " + d)
		}
		b.WriteString("\n")
	}
	return b.String(), ns, valid, nil
}

// editionLang is the reader's language for edition texts: given, else the stories' main language.
func editionLang(given string, st []story) (string, string, error) {
	var all strings.Builder
	for _, s := range st {
		all.WriteString(s.Title + " " + s.Dek + "\n")
	}
	return langOf(given, all.String())
}

func citedGrammar(ns []int, lines int) string {
	return fmt.Sprintf(`
root ::= ln ("\n" ln){0,%d}
ln ::= "- " %s{10,200} " [" num (", " num)? "]"
num ::= %s
`, lines-1, proseChars, numsGrammar(ns))
}

func parseCited(valid map[int]bool, max int) func(string) ([]citedOut, error) {
	return func(s string) ([]citedOut, error) {
		var out []citedOut
		for _, v := range lineValues(s, "- ") {
			t, ns := citedLine(v[1], valid)
			if t == "" || len(ns) == 0 {
				continue
			}
			out = append(out, citedOut{t, ns})
		}
		if len(out) == 0 {
			return nil, ErrModel
		}
		if len(out) > max {
			out = out[:max]
		}
		return out, nil
	}
}

const coverSystem = "You write the cover of a personal morning paper. You get today's stories, each with its number, " +
	"source, title and one-line summary, already ranked by importance, most important first. Write %d lines, most " +
	"important first. Each line starts with '- ' and is about ONE subject: one story, or two stories about the very same " +
	"event. It is one sentence of at most 22 words built only from facts in that story's summary, and ends with the " +
	"number of that story (or both numbers) in square brackets, like [2] or [2, 5]. Never join unrelated stories in one " +
	"line; never cite a story the line does not describe. Lines are about different stories. Write in %s only: translate " +
	"names of things and words from other languages. Say what happened; do not talk about the paper, the front page or " +
	"'top stories'. Plain and specific, no hype, no exclamation marks, no links."

func runCover(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct {
		Date    string
		Lang    string
		Stories []story
	}
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	list, ns, valid, err := storyList(in.Stories, 60, true, false)
	if err != nil {
		return nil, err
	}
	_, name, err := editionLang(in.Lang, in.Stories)
	if err != nil {
		return nil, err
	}
	n := min(3, len(ns))
	r := llm.Request{System: fmt.Sprintf(coverSystem, n, name), Grammar: citedGrammar(ns, n), MaxTokens: 100 * n,
		User: fmt.Sprintf("Edition of %s.\n\n%s", in.Date, list)}
	lines, err := step(ctx, env, r, humanLines([]string{"- "}, true), parseCited(valid, n))
	if err != nil {
		return nil, err
	}
	return map[string]any{"lines": lines}, nil
}

const digestSystem = "You write 'While you were away' for a personal reading app: the reader was away from %s to %s. " +
	"You get the stories of that time, each with its number, source, date, title and one-line summary, ranked by " +
	"importance, most important first. Write up to %d lines on what the reader missed, most important first. Each line " +
	"starts with '- ' and is about ONE subject: one story, or two stories about the very same event. It is one sentence " +
	"of at most 25 words built only from facts in that story's summary, and ends with the number of that story (or both " +
	"numbers) in square brackets, like [2] or [2, 5]. Never join unrelated stories in one line; never cite a story the " +
	"line does not describe. Lines are about different stories. Write in %s only: translate words from other languages. " +
	"Plain and specific, no hype, no exclamation marks, no links."

func runDigest(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct {
		From, To, Lang string
		Stories        []story
	}
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	list, ns, valid, err := storyList(in.Stories, 80, true, true)
	if err != nil {
		return nil, err
	}
	_, name, err := editionLang(in.Lang, in.Stories)
	if err != nil {
		return nil, err
	}
	n := min(5, len(ns))
	r := llm.Request{System: fmt.Sprintf(digestSystem, in.From, in.To, n, name), Grammar: citedGrammar(ns, n),
		MaxTokens: 100 * n, User: list}
	lines, err := step(ctx, env, r, humanLines([]string{"- "}, true), parseCited(valid, n))
	if err != nil {
		return nil, err
	}
	return map[string]any{"lines": lines}, nil
}

const sectionSystem = "You are the editor of one section of a personal morning paper. You get the section's heading and " +
	"its stories, each with its number, title and one-line summary. Write two lines. Line 1, after 'I: ', is an intro of " +
	"one or two sentences (at most 40 words in total) in %s that connects the most important stories, using only facts " +
	"given, without repeating the heading. Line 2, after 'O: ', lists every story number once, in the order to show " +
	"them: the most important first, related stories next to each other. Plain and specific, no hype."

var orderRe = regexp.MustCompile(`\d+`)

func runSection(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct {
		Heading, Lang string
		Stories       []story
	}
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	list, ns, valid, err := storyList(in.Stories, 60, false, false)
	if err != nil {
		return nil, err
	}
	_, name, err := editionLang(in.Lang, in.Stories)
	if err != nil {
		return nil, err
	}
	g := fmt.Sprintf(`
root ::= "I: " [^\n]{10,300} "\nO: " num (", " num){0,%d}
num ::= %s
`, len(ns)-1, numsGrammar(ns))
	r := llm.Request{System: fmt.Sprintf(sectionSystem, name), Grammar: g, MaxTokens: 120 + 4*len(ns),
		User: fmt.Sprintf("Section: %s\n\n%s", in.Heading, list)}
	type out struct {
		Intro   string `json:"intro"`
		Stories []int  `json:"stories"`
	}
	return step(ctx, env, r, humanLines([]string{"I: "}, false), func(s string) (out, error) {
		var o out
		for _, v := range lineValues(s, "I: ", "O: ") {
			if v[0] == "I: " {
				o.Intro = v[1]
				continue
			}
			seen := map[int]bool{}
			for _, f := range orderRe.FindAllString(v[1], -1) {
				n, _ := strconv.Atoi(f)
				if valid[n] && !seen[n] {
					seen[n] = true
					o.Stories = append(o.Stories, n)
				}
			}
			// Stories the model left out keep the app's order after the ones it placed.
			for _, n := range ns {
				if !seen[n] {
					o.Stories = append(o.Stories, n)
				}
			}
		}
		if o.Intro == "" || len(o.Stories) == 0 {
			return o, ErrModel
		}
		return o, nil
	})
}

const translateSystem = "You translate text into %s. Translate faithfully and completely: keep every sentence, name and " +
	"number, and keep Markdown formatting (headings, lists, links, emphasis) as it is. Do not add notes, explanations or " +
	"a title. The text comes in %d numbered paragraph(s). Answer with the translation of every paragraph, in order, each " +
	"starting with its own number in brackets like the input: paragraph [1] translates paragraph [1] and nothing else, " +
	"however short it is."

// translateChunk is the most words translated in one step: about a page, which keeps each step's context small
// and lets a long text stream paragraph by paragraph.
const translateChunk = 350

func runTranslate(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct{ Text, To, From string }
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	toName, ok := lang.Name(in.To)
	if !ok {
		return nil, unsupported("cannot translate into %q", in.To)
	}
	text := capWords(strings.ReplaceAll(in.Text, "\r\n", "\n"), 4000, 0)
	// An unclear language is translated anyway and reported as "und" (undetermined).
	from := lang.Primary(in.From)
	if from == "" {
		from, _ = lang.Guess(text)
	}
	if from == "" {
		from = "und"
	}
	paras := splitParas(text)
	if len(paras) == 0 {
		return nil, badInput("text is empty")
	}
	type out struct {
		Text string `json:"text"`
		From string `json:"from"`
	}
	if from == lang.Primary(in.To) {
		env.emit(strings.Join(paras, "\n\n"))
		return out{strings.Join(paras, "\n\n"), from}, nil
	}
	var done []string
	for i := 0; i < len(paras); {
		j, words := i, 0
		for j < len(paras) && (j == i || words+wordCount(paras[j]) <= translateChunk) {
			words += wordCount(paras[j])
			j++
		}
		chunk := paras[i:j]
		if i > 0 {
			env.emit("\n\n")
		}
		k := len(chunk)
		// Every paragraph carries its number, in the text and in the answer: with only their count to go by, a model
		// that joins two paragraphs makes one up at the end.
		var user, g strings.Builder
		g.WriteString("root ::= ")
		for n, p := range chunk {
			user.WriteString(tag(n+1) + p + "\n\n")
			if n > 0 {
				g.WriteString(` "\n\n" `)
			}
			g.WriteString(strconv.Quote(tag(n+1)) + " para")
		}
		g.WriteString("\npara ::= [^\\n]+ (\"\\n\" [^\\n]+)*\n")
		r := llm.Request{System: fmt.Sprintf(translateSystem, toName, k), Grammar: g.String(), MaxTokens: 400 + words*3 + 6*k,
			User: strings.TrimSpace(user.String()), Temperature: 0.1}
		got, err := step(ctx, env, r, untagParas, func(s string) ([]string, error) {
			p := splitParas(s)
			if len(p) != k {
				return nil, ErrModel
			}
			for n := range p {
				v, ok := untag(p[n], n+1)
				if !ok {
					return nil, ErrModel
				}
				p[n] = strings.TrimSpace(v)
			}
			return p, nil
		})
		if err != nil {
			return nil, err
		}
		done = append(done, got...)
		i = j
	}
	return out{strings.Join(done, "\n\n"), from}, nil
}

func tag(n int) string { return "[" + strconv.Itoa(n) + "] " }

// untag cuts paragraph n's number off, twice when the model wrote it again after the one the grammar gives.
func untag(p string, n int) (string, bool) {
	v, ok := strings.CutPrefix(p, tag(n))
	return strings.TrimPrefix(v, tag(n)), ok
}

// untagParas is a translation as it is written, without the paragraphs' numbers: a paragraph shows once its number is
// complete, so the text only grows.
func untagParas(s string) string {
	var out []string
	for n, p := range strings.Split(s, "\n\n") {
		v, ok := untag(p, n+1)
		if !ok || v == "" || strings.HasPrefix(tag(n+1), v) {
			break // the number, or a second one, is still being written
		}
		out = append(out, v)
	}
	return strings.TrimRight(strings.Join(out, "\n\n"), " \n")
}

// splitParas splits on blank lines and drops empty paragraphs.
func splitParas(s string) []string {
	var out []string
	for _, p := range regexp.MustCompile(`\n[ \t]*\n+`).Split(strings.TrimSpace(s), -1) {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}
