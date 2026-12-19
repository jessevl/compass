package tasks

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"compass/internal/llm"
)

// Drift's page editor, beside rewrite: `continue` writes the next paragraph of a page in its own voice from the text above
// the caret; `reshape` turns chosen blocks into a bulleted list, a to-do list or a table of the same facts.

// editorTasks are these tasks in the contract's order, after the others (see Names).
var editorTasks = []string{"continue", "reshape"}

func init() {
	register(&Task{Name: "continue", Version: 1, Run: runContinue})
	// A markdown rule line ("---" cells) under the header is no row.
	register(&Task{Name: "reshape", Version: 2, Run: runReshape})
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

const continueSystem = "You help a person write a page in %s. Given the page so far, write the one paragraph that comes " +
	"next: continue the last thought in the author's own voice and tone, with at most %d words. Do not repeat or sum up " +
	"what is already written, do not invent names, numbers or dates that are not in the text, and do not address the " +
	"reader about the text. Write in %s. Answer with the paragraph only, on one line."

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
	_, name, err := langOf(in.Lang, text)
	if err != nil {
		return nil, err
	}
	user := text
	if t := capLine(in.Title, 40); t != "" {
		user = "Title: " + t + "\n\n" + text
	}
	r := llm.Request{System: fmt.Sprintf(continueSystem, name, continueWrite, name), User: user,
		Grammar: `root ::= [^\n]{10,700}`, MaxTokens: 2*continueWrite + 40, Temperature: 0.5}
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

const reshapeListSystem = "You turn a text a person wrote in %s into %s: one item per fact, step or request, in the " +
	"order of the text, each a few words to one short sentence. Keep names, numbers, dates and links exactly as " +
	"written; add nothing that is not in the text. Write in %s. Answer with %s, one per line, each starting with \"- \"; nothing else."

const reshapeTableSystem = "You turn a text a person wrote in %s into a small table of the same facts: a header row, then " +
	"one row per thing the text compares or lists. The first column names that thing (a product, a person, a day); the " +
	"other columns are what the text says about each, 2 to 5 columns in all, each cell a few words. Keep names, numbers, " +
	"dates and links exactly as written; add nothing that is not in the text (write \"-\" in a cell the text does not " +
	"fill). Write in %s. Answer with the rows only, one per line, cells between \" | \"; the first line is the header."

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
	_, name, err := langOf(in.Lang, text)
	if err != nil {
		return nil, err
	}
	words := wordCount(text)
	if in.To == "table" {
		r := llm.Request{System: fmt.Sprintf(reshapeTableSystem, name, name), User: text,
			Grammar: fmt.Sprintf(`root ::= row ("\n" row){1,%d}
row ::= cell (" | " cell){1,%d}
cell ::= [^\n|] [^\n|]{0,%d}`, reshapeRows+1, reshapeCols-1, reshapeCell-1), MaxTokens: 160 + 3*words, Temperature: 0.2}
		rows, err := step(ctx, env, r, nil, tableRows)
		if err != nil {
			return nil, err
		}
		return map[string]any{"rows": rows}, nil
	}
	what, items := "a bulleted list", "the items"
	if in.To == "todo" {
		what, items = "a to-do list (each item something to do, starting with the action)", "the to-dos"
	}
	r := llm.Request{System: fmt.Sprintf(reshapeListSystem, name, what, name, items), User: text,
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
		if v != "" {
			out = append(out, v)
		}
	}
	if len(out) == 0 {
		return nil, ErrModel
	}
	return out, nil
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
