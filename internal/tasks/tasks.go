// Package tasks holds every text task: its input checks and caps, prompt, grammar, and the parsing of the model's
// line output into the documented JSON shape. Prompts change only with a task version bump (the cache key).
package tasks

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"reflect"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"

	"compass/internal/lang"
	"compass/internal/llm"
)

// Error is an input problem with its API code (bad_input, unsupported).
type Error struct {
	Code string
	Msg  string
}

func (e *Error) Error() string { return e.Msg }

func badInput(f string, a ...any) error    { return &Error{"bad_input", fmt.Sprintf(f, a...)} }
func unsupported(f string, a ...any) error { return &Error{"unsupported", fmt.Sprintf(f, a...)} }

// debugRaw logs unreadable answers in full; for development only (logs never hold text otherwise).
var debugRaw = os.Getenv("COMPASS_DEBUG_RAW") == "1"

// ErrModel means the model's answer could not be read even after a retry.
var ErrModel = errors.New("the model's answer could not be read")

// Completer runs one completion; Env wraps it for streaming.
type Completer func(ctx context.Context, r llm.Request, onDelta func(string)) (llm.Result, error)

// Env is what a task run gets: the model and the stream of human-readable text.
type Env struct {
	Complete Completer
	Vision   bool
	// OnText gets the human-readable output as it grows (nil when not streaming).
	OnText func(delta string)

	sent string // human text sent in earlier steps
}

// Task is one text task.
type Task struct {
	Name    string
	Version int
	Run     func(ctx context.Context, env *Env, in json.RawMessage) (any, error)
}

var registry = map[string]*Task{}

func register(t *Task) { registry[t.Name] = t }

// Get returns a task by name.
func Get(name string) (*Task, bool) {
	t, ok := registry[name]
	return t, ok
}

// Names lists the task names in the contract's order.
func Names() []string {
	order := []string{"summary", "cover", "section", "digest", "translate", "file_facts", "rewrite",
		"thread_gist", "mail_line", "recipe", "quick_replies"}
	var out []string
	order = append(order, editorTasks...)
	for _, n := range order {
		if _, ok := registry[n]; ok {
			out = append(out, n)
		}
	}
	return out
}

// emit sends text that follows everything sent so far.
func (e *Env) emit(s string) {
	if e.OnText != nil && s != "" {
		e.OnText(s)
	}
	e.sent += s
}

// step runs one completion; human maps the raw text written so far to its readable form (nil: raw as is).
// The parse function turns the final raw text into the step's value; a failed parse is retried once.
func step[T any](ctx context.Context, env *Env, r llm.Request, human func(string) string, parse func(string) (T, error)) (T, error) {
	var zero T
	for attempt := 0; attempt < 2; attempt++ {
		base := env.sent
		shown := ""
		var raw strings.Builder
		onDelta := func(d string) {
			raw.WriteString(d)
			if env.OnText == nil {
				return
			}
			h := raw.String()
			if human != nil {
				h = human(h)
			}
			if strings.HasPrefix(h, shown) && len(h) > len(shown) {
				env.OnText(h[len(shown):])
				shown = h
			}
		}
		res, err := env.Complete(ctx, r, onDelta)
		if err != nil {
			return zero, err
		}
		v, err := parse(res.Text)
		if err == nil {
			final := res.Text
			if human != nil {
				final = human(final)
			}
			if strings.HasPrefix(final, shown) {
				env.emit(final[len(shown):])
				env.sent = base + final
			} else {
				env.sent = base + shown
			}
			return v, nil
		}
		env.sent = base + shown
		if debugRaw {
			slog.Warn("unreadable model answer (COMPASS_DEBUG_RAW)", "raw", res.Text)
		}
		r.Temperature, r.PresencePenalty = 0.3, 0
	}
	return zero, ErrModel
}

// decode reads the input object into v.
func decode(in json.RawMessage, v any) error {
	if len(in) == 0 {
		return badInput("input is missing")
	}
	if err := json.Unmarshal(in, v); err != nil {
		return badInput("input: %v", err)
	}
	capShort(reflect.ValueOf(v))
	return nil
}

// shortFields are the one-line inputs of every task (titles, subjects, names) and the most words of each the model
// sees; longer ones are cut, like the texts.
var shortFields = map[string]int{"Title": 40, "Dek": 60, "Subject": 40, "Heading": 20, "From": 20, "To": 20, "Name": 20,
	"Me": 10, "Source": 10, "Mime": 10, "URL": 40, "Lang": 4, "Tz": 6, "Today": 4, "Sent": 6, "Date": 6}

// capShort cuts the short fields of a decoded input, in nested structs and slices too.
func capShort(v reflect.Value) {
	switch v.Kind() {
	case reflect.Pointer:
		if !v.IsNil() {
			capShort(v.Elem())
		}
	case reflect.Slice:
		for i := 0; i < v.Len(); i++ {
			capShort(v.Index(i))
		}
	case reflect.Struct:
		t := v.Type()
		for i := 0; i < t.NumField(); i++ {
			f := v.Field(i)
			if !t.Field(i).IsExported() {
				continue
			}
			if n, ok := shortFields[t.Field(i).Name]; ok && f.Kind() == reflect.String && f.CanSet() {
				if wordCount(f.String()) > n {
					f.SetString(capLine(f.String(), n))
				}
				continue
			}
			capShort(f)
		}
	}
}

// Input caps count "words" the way the model's tokens grow: a run of letters between spaces is one word, but each
// CJK, kana, Hangul or Thai character (scripts written without spaces) is one word of its own, and a very long run
// (a URL, a base64 blob) counts one word per longRun characters. So a cap in words bounds the prompt in every
// language, and long input is cut, never rejected (docs/api.md).
const longRun = 12

func ownWord(r rune) bool {
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul, unicode.Thai, unicode.Lao,
		unicode.Khmer, unicode.Myanmar)
}

// wordStarts returns the byte offset where each word of text starts.
func wordStarts(text string) []int {
	var out []int
	run := 0 // characters in the current run, 0 between runs
	for i, r := range text {
		switch {
		case unicode.IsSpace(r):
			run = 0
		case ownWord(r):
			out = append(out, i)
			run = 0
		default:
			if run%longRun == 0 {
				out = append(out, i)
			}
			run++
		}
	}
	return out
}

// capWords keeps at most n words: the head, and for long reads a tail of `tail` words after a [...] marker. Line
// breaks in the head are kept.
func capWords(text string, n, tail int) string {
	st := wordStarts(text)
	if len(st) <= n {
		return strings.TrimSpace(text)
	}
	if tail <= 0 || tail >= n {
		return strings.TrimSpace(text[:st[n]])
	}
	return strings.TrimSpace(text[:st[n-tail]]) + "\n[...]\n" + strings.Join(strings.Fields(text[st[len(st)-tail]:]), " ")
}

// capLine is capWords for a one-line field (a title, a subject, a name): line breaks become spaces.
func capLine(text string, n int) string {
	return strings.Join(strings.Fields(capWords(text, n, 0)), " ")
}

func wordCount(s string) int { return len(wordStarts(s)) }

// langOf picks the language: the given tag, else detection on the text.
func langOf(given, text string) (code, name string, err error) {
	code = lang.Primary(given)
	if code == "" {
		code = lang.Detect(text)
	}
	name, ok := lang.Name(code)
	if !ok {
		return "", "", unsupported("language %q is not supported", given)
	}
	return code, name, nil
}

// parseDate checks a YYYY-MM-DD date.
func parseDate(s string) (time.Time, bool) {
	t, err := time.Parse("2006-01-02", s)
	return t, err == nil
}

// numsGrammar is a GBNF rule body matching any of the numbers.
func numsGrammar(ns []int) string {
	s := append([]int(nil), ns...)
	sort.Slice(s, func(i, j int) bool { return s[i] > s[j] })
	parts := make([]string, len(s))
	for i, n := range s {
		parts[i] = strconv.Quote(strconv.Itoa(n))
	}
	return strings.Join(parts, " | ")
}

// lineValues splits raw line output into (prefix, value) pairs for lines that start with one of the prefixes.
func lineValues(raw string, prefixes ...string) [][2]string {
	var out [][2]string
	for _, l := range strings.Split(raw, "\n") {
		for _, p := range prefixes {
			if strings.HasPrefix(l, p) {
				out = append(out, [2]string{p, strings.TrimSpace(l[len(p):])})
				break
			}
		}
	}
	return out
}

// humanLines is the readable form of line output: the values of the kept prefixes, one per line. A last line
// that is still being written shows only once its prefix is complete; cites strips a trailing " [1, 2]".
func humanLines(keep []string, cites bool) func(string) string {
	return func(raw string) string {
		lines := strings.Split(raw, "\n")
		var out []string
		for i, l := range lines {
			partial := i == len(lines)-1
			for _, p := range keep {
				if !strings.HasPrefix(l, p) {
					continue
				}
				v := l[len(p):]
				if cites {
					if j := strings.LastIndex(v, " ["); j >= 0 {
						v = v[:j]
					} else if partial && strings.HasSuffix(v, " ") {
						v = strings.TrimRight(v, " ")
					}
				}
				if partial {
					// Hold back a trailing space so the next delta never has to take it back.
					v = strings.TrimRight(v, " ")
				}
				out = append(out, v)
				break
			}
		}
		return strings.Join(out, "\n")
	}
}

var citeRe = regexp.MustCompile(`^(.*?)\s*\[([0-9, ]+)\]\s*$`)

// citedLine splits "text [3, 5]" into the text and its unique story numbers that exist in valid.
func citedLine(v string, valid map[int]bool) (string, []int) {
	m := citeRe.FindStringSubmatch(v)
	if m == nil {
		return strings.TrimSpace(v), nil
	}
	var ns []int
	seen := map[int]bool{}
	for _, f := range strings.Split(m[2], ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err == nil && valid[n] && !seen[n] {
			seen[n] = true
			ns = append(ns, n)
		}
	}
	return strings.TrimSpace(m[1]), ns
}

// sentenceGrammar is a line of prose without line breaks or brackets.
const proseChars = `[^\n\[\]]`
