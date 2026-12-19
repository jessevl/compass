package tasks

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"regexp"
	"strconv"
	"strings"
	"time"

	"compass/internal/llm"
)

// Drift: file facts (rewrite.go has the page editor's rewrites).

func init() {
	register(&Task{Name: "file_facts", Version: 2, Run: runFileFacts})
}

// ImagePrep turns an uploaded image into the JPEG the vision model reads (set by the server: decode, downscale).
var ImagePrep func([]byte) ([]byte, error)

var kinds = []string{"invoice", "receipt", "letter", "contract", "statement", "ticket", "manual", "form", "photo_of_document", "other"}

const fileFactsSystem = "You read the first page of a document a person stored and note its facts for their file list. " +
	"Use only what the document says; never guess a sender, date or amount.\n" +
	"Write these lines:\n" +
	"K: the kind, one of: invoice (a bill asking payment for goods or services), receipt (proof of a payment made), " +
	"letter (including letters from a tax office, government, school or bank), contract, statement (an account or " +
	"annual overview), ticket, manual, form, photo_of_document (a photographed or scanned paper that fits no other kind), other.\n" +
	"F: who sent or issued it (a company, organisation or person, as named in the document), or - when unclear.\n" +
	"D: the document's own date (invoice date, letter date, issue date) as YYYY-MM-DD, or YYYY-MM when only the month is " +
	"given, or - when there is none.\n" +
	"A: for an invoice, receipt or statement, the total amount as a number with a dot for decimals and the ISO currency " +
	"code, like 1234.50 EUR; otherwise -.\n" +
	"L: one line of at most 12 words in %s saying what it is about, specific (who, what, for which period), not just its " +
	"kind.\n"

const fileFactsNameLine = "N: a short file name for it in the document's language without extension, of the form " +
	"'<from> <what> <period>', like 'Eneco jaarafrekening 2025' or 'Ziggo invoice 2026-11'.\n"

var fileFactsRe = regexp.MustCompile(`(?m)^([KFDALN]): (.*)$`)

// machineName says whether a file name looks made by a scanner, camera, browser or program rather than a person.
var machineName = regexp.MustCompile(`(?i)^(img|dsc|dscn|pxl|scan|scanned|document|doc|file|download|untitled|image|photo|` +
	`screenshot|whatsapp|attachment|bijlage|naamloos|invoice|factuur|pdf)?[ _\-.]*[\d_\-. ()]*(copy|kopie)?[ _\-.()\d]*$|` +
	`^[0-9a-f]{8,}|^[\d_\-. ]+$|^[a-z]{0,4}\d{5,}`)

func runFileFacts(ctx context.Context, env *Env, raw json.RawMessage) (any, error) {
	var in struct {
		Name, Mime, Text, Image string
	}
	if err := decode(raw, &in); err != nil {
		return nil, err
	}
	base := strings.TrimSuffix(path.Base(in.Name), path.Ext(in.Name))
	askName := base == "" || base == "." || machineName.MatchString(base)
	docLang := "the document's language"
	if t := strings.TrimSpace(in.Text); t != "" {
		if _, n, err := langOf("", t); err == nil {
			docLang = n
		}
	}
	sys := fmt.Sprintf(fileFactsSystem, docLang)
	g := `root ::= "K: " kind "\nF: " val "\nD: " date "\nA: " amount "\nL: " [^\n]{5,110}`
	if askName {
		sys += fileFactsNameLine
		g += ` "\nN: " [^\n/\\:*?"<>|]{3,60}`
	}
	g += "\nkind ::= " + numsGrammarStrings(kinds) + `
val ::= "-" | [^\n]{2,80}
date ::= "-" | [12] [0-9] [0-9] [0-9] "-" [01] [0-9] ("-" [0-3] [0-9])?
amount ::= "-" | "-"? [0-9]{1,9} ("." [0-9]{1,2})? " " [A-Z] [A-Z] [A-Z]
`
	r := llm.Request{System: sys, Grammar: g, MaxTokens: 160, Temperature: 0.3}
	text := strings.TrimSpace(capWords(in.Text, 600, 0))
	switch {
	case text != "":
		r.User = fmt.Sprintf("File name: %s\nType: %s\n\n%s", in.Name, in.Mime, text)
	case in.Image != "":
		if !env.Vision || ImagePrep == nil {
			return nil, unsupported("reading images is not available")
		}
		b, err := base64.StdEncoding.DecodeString(in.Image)
		if err != nil {
			return nil, badInput("image is not base64")
		}
		img, err := ImagePrep(b)
		if err != nil {
			var te *Error
			if errors.As(err, &te) {
				return nil, err // e.g. too_large
			}
			return nil, badInput("image: %v", err)
		}
		r.Image = img
		r.User = fmt.Sprintf("File name: %s\nType: %s\n\nThe document's first page is the image above.", in.Name, in.Mime)
		r.MaxTokens = 200
	default:
		return nil, badInput("text or image is needed")
	}
	return step(ctx, env, r, humanLines([]string{"L: "}, false), func(s string) (map[string]any, error) {
		out := map[string]any{}
		for _, m := range fileFactsRe.FindAllStringSubmatch(s, -1) {
			v := strings.TrimSpace(m[2])
			if v == "-" || v == "" {
				continue
			}
			switch m[1] {
			case "K":
				out["kind"] = v
			case "F":
				out["from"] = v
			case "D":
				if okDate(v) {
					out["date"] = v
				}
			case "A":
				f := strings.Fields(v)
				if len(f) == 2 {
					if n, err := strconv.ParseFloat(f[0], 64); err == nil {
						out["amount"] = map[string]any{"value": n, "currency": f[1]}
					}
				}
			case "L":
				out["line"] = v
			case "N":
				if askName {
					out["suggested_name"] = strings.TrimSpace(strings.TrimSuffix(v, path.Ext(v)))
				}
			}
		}
		if out["kind"] == nil || out["line"] == nil {
			return nil, ErrModel
		}
		return out, nil
	})
}

func okDate(s string) bool {
	if len(s) == 7 {
		_, err := time.Parse("2006-01", s)
		return err == nil
	}
	_, ok := parseDate(s)
	return ok
}

func numsGrammarStrings(ss []string) string {
	q := make([]string, len(ss))
	for i, s := range ss {
		q[i] = strconv.Quote(s)
	}
	return strings.Join(q, " | ")
}
