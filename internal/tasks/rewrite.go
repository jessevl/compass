package tasks

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"compass/internal/llm"
)

// rewrite: Drift's page editor rewrites a selection of text blocks (paragraphs, headings, list items). Every mode but
// summarize gives one block back for each block in, so the page keeps its headings and lists; summarize writes one
// new text about all of them.

func init() {
	register(&Task{Name: "rewrite", Version: 1, Run: runRewrite})
}

// Rewrite caps, in words (see capWords): the blocks rewritten in one call, and what summarize reads.
const (
	rewriteWords   = 600
	summarizeWords = 1500
	rewriteBlocks  = 100
)

// rewriteModes are the modes, each with what the model is asked to do to every part.
var rewriteModes = map[string]string{
	"fix": "Correct only spelling mistakes, typos, grammar and punctuation. Keep the author's words, word order and tone; " +
		"do not rephrase, shorten or add anything. A part with nothing wrong stays exactly as it is.",
	"shorter": "Make each part shorter: say the same in fewer words, about half as long where that is possible, by " +
		"dropping filler and repetition. Keep every fact, name, number, date and request. A part that is already short " +
		"(a title, a few words) stays as it is.",
	"simpler": "Make each part simpler to read: plain everyday words, short sentences, no jargon. Keep every fact, name, " +
		"number, date and request; do not add explanations.",
	"formal": "Make each part formal and polite, as in a letter to a client or an authority: complete sentences, no slang " +
		"or contractions%s. Keep every fact, name, number, date and request; do not add greetings or new sentences.",
	"casual": "Make each part casual and friendly, as in a chat message to a colleague you know well: short sentences and " +
		"everyday spoken words instead of official ones%s. Change the wording of every formal sentence. Keep every fact, " +
		"name, number, date and request; do not add greetings, emoji or new sentences.",
}

// rewriteYou is how the formal and casual modes address the reader in languages that have a polite and a familiar you.
var rewriteYou = map[string][2]string{
	"nl": {", addressing the reader with u", ", addressing the reader with je"},
	"de": {", addressing the reader with Sie", ", addressing the reader with du"},
	"fr": {", addressing the reader with vous", ", addressing the reader with tu"},
}

const rewriteSystem = "You edit a text a person wrote in %s. It is split into numbered parts (paragraphs, headings and " +
	"list items). %s\nParts marked (short) are titles or list items: keep each one short and in the same form, a title " +
	"stays a title and a to-do stays a to-do, never a full sentence or a request.\nWrite every word in %s, the " +
	"language of the text. Keep names, numbers, dates, e-mail addresses and links exactly as written. Answer with every part, in order, " +
	"on one line each, starting with its number in brackets like the input (without the (short) mark); nothing else."

// shortPart says whether a block reads as a title or a list item: a few words, no sentence end.
func shortPart(s string) bool {
	return wordCount(s) <= 10 && !strings.HasSuffix(s, ".") && !strings.HasSuffix(s, "!") && !strings.HasSuffix(s, "?")
}

const summarizeSystem = "You summarize a text a person wrote in %s, for the person themselves: what it says, its " +
	"decisions, dates and requests, in at most %d words and in plain sentences. Write in %s, the language of the text. " +
	"Do not start with 'This text' or 'The author'; write the summary itself. Answer with the summary only, on one line."

// rewriteLimits are the length ratios (rewritten : original) a part may have; outside them the part is the model
// talking instead of rewriting, and the original comes back. Parts under 40 characters are only checked by the cap.
var rewriteLimits = map[string][2]float64{
	"fix":     {0.8, 1.25},
	"shorter": {0.15, 1.05},
	"simpler": {0.3, 1.8},
	"formal":  {0.5, 2.2},
	"casual":  {0.4, 1.8},
}

func runRewrite(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct {
		Mode   string
		Blocks []string
		Lang   string
	}
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	if len(in.Blocks) == 0 || len(in.Blocks) > rewriteBlocks {
		return nil, badInput("blocks must hold 1 to %d texts", rewriteBlocks)
	}
	// One line per block: line breaks inside a block become spaces.
	blocks := make([]string, len(in.Blocks))
	for i, b := range in.Blocks {
		blocks[i] = strings.Join(strings.Fields(b), " ")
	}
	all := strings.TrimSpace(strings.Join(blocks, "\n"))
	if all == "" {
		return nil, badInput("blocks are empty")
	}
	code, name, err := langOf(in.Lang, all)
	if err != nil {
		return nil, err
	}
	if in.Mode == "summarize" {
		return summarize(ctx, env, blocks, name)
	}
	how, ok := rewriteModes[in.Mode]
	if !ok {
		return nil, badInput("mode must be fix, shorter, simpler, formal, casual or summarize")
	}
	if in.Mode == "formal" || in.Mode == "casual" {
		you := ""
		if y, ok := rewriteYou[code]; ok {
			you = y[0]
			if in.Mode == "casual" {
				you = y[1]
			}
		}
		how = fmt.Sprintf(how, you)
	}

	// The parts the model sees: the non-empty blocks, whole, while they fit the cap. Empty blocks and blocks past the
	// cap come back as they are.
	var asked []int
	words := 0
	for i, b := range blocks {
		if b == "" {
			continue
		}
		n := wordCount(b)
		if words+n > rewriteWords {
			break
		}
		words += n
		asked = append(asked, i)
	}
	out := append([]string(nil), blocks...)
	if len(asked) == 0 {
		return map[string]any{"blocks": out}, nil
	}
	var user, g strings.Builder
	g.WriteString("root ::= ")
	for k, i := range asked {
		tag := "[" + strconv.Itoa(k+1) + "] "
		mark := ""
		if shortPart(blocks[i]) {
			mark = "(short) "
		}
		user.WriteString(tag + mark + blocks[i] + "\n")
		if k > 0 {
			g.WriteString(` "\n" `)
		}
		// The first character is no "(": the mark is never copied into the answer.
		g.WriteString(strconv.Quote(tag) + ` [^\n(] [^\n]*`)
	}
	r := llm.Request{System: fmt.Sprintf(rewriteSystem, name, how, name), User: strings.TrimSpace(user.String()),
		Grammar: g.String(), MaxTokens: 200 + 3*words, Temperature: 0.3}
	if in.Mode == "fix" {
		r.Temperature = 0.2
	}
	human := func(s string) string {
		lines := strings.Split(s, "\n")
		var parts []string
		for k, l := range lines {
			tag := "[" + strconv.Itoa(k+1) + "] "
			v, ok := strings.CutPrefix(l, tag)
			if !ok {
				break // the number is still being written
			}
			if k == len(lines)-1 {
				// Hold back a trailing space so the next delta never has to take it back.
				v = strings.TrimRight(v, " ")
			}
			parts = append(parts, v)
		}
		return strings.Join(parts, "\n\n")
	}
	got, err := step(ctx, env, r, human, func(s string) ([]string, error) {
		lines := strings.Split(s, "\n")
		if len(lines) != len(asked) {
			return nil, ErrModel
		}
		for k, l := range lines {
			v, ok := strings.CutPrefix(l, "["+strconv.Itoa(k+1)+"] ")
			if !ok {
				return nil, ErrModel
			}
			lines[k] = strings.TrimSpace(v)
		}
		return lines, nil
	})
	if err != nil {
		return nil, err
	}
	limits := rewriteLimits[in.Mode]
	for k, i := range asked {
		v := got[k]
		if v == "" {
			continue
		}
		if len(blocks[i]) >= 40 {
			ratio := float64(len(v)) / float64(len(blocks[i]))
			if ratio < limits[0] || ratio > limits[1] {
				continue
			}
		} else if len(v) > 3*len(blocks[i])+20 {
			continue
		}
		out[i] = v
	}
	return map[string]any{"blocks": out}, nil
}

// summarize writes one text about all the blocks.
func summarize(ctx context.Context, env *Env, blocks []string, name string) (any, error) {
	var parts []string
	for _, b := range blocks {
		if b != "" {
			parts = append(parts, b)
		}
	}
	text := capWords(strings.Join(parts, "\n"), summarizeWords, 0)
	most := min(max(wordCount(text)/4, 25), 120)
	r := llm.Request{System: fmt.Sprintf(summarizeSystem, name, most, name), User: text,
		Grammar: `root ::= [^\n]{10,1200}`, MaxTokens: 2*most + 60, Temperature: 0.3}
	got, err := step(ctx, env, r, nil, func(s string) (string, error) {
		s = strings.TrimSpace(s)
		if s == "" {
			return "", ErrModel
		}
		return s, nil
	})
	if err != nil {
		return nil, err
	}
	return map[string]any{"blocks": []string{got}}, nil
}
