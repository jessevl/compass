// Package audio splits text into sentences for speech, encodes PCM to Ogg Opus or MP3 with opusenc or lame as it
// arrives, and keeps the results in a size-capped cache directory (least recently used files go first).
package audio

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"
)

// Sentence is one piece of text spoken in one go; Start and End are rune offsets into the whole text.
type Sentence struct {
	Text       string
	Start, End int
}

var boundary = regexp.MustCompile(`[.!?…]+["'”’)\]]*\s+|\n\s*`)

// Split cuts text into sentences; long ones are cut again at commas and semicolons, very long ones at spaces.
func Split(text string) []Sentence {
	var out []Sentence
	add := func(bs, be int) {
		seg := text[bs:be]
		trimmed := strings.TrimSpace(seg)
		if trimmed == "" {
			return
		}
		lead := len(seg) - len(strings.TrimLeft(seg, " \t\r\n"))
		s := bs + lead
		e := s + len(trimmed)
		for _, p := range cutLong(trimmed, 300) {
			ps := s + p[0]
			pe := s + p[1]
			out = append(out, Sentence{Text: text[ps:pe], Start: utf8.RuneCountInString(text[:ps]), End: utf8.RuneCountInString(text[:pe])})
		}
		_ = e
	}
	last := 0
	for _, m := range boundary.FindAllStringIndex(text, -1) {
		if !strings.Contains(text[m[0]:m[1]], "\n") && goesOn(text[last:m[0]], text[m[0]:m[1]], text[m[1]:]) {
			continue
		}
		add(last, m[1])
		last = m[1]
	}
	add(last, len(text))
	return shortFirst(text, out)
}

// shortForms are words whose full stop does not end a sentence.
var shortForms = func() map[string]bool {
	m := map[string]bool{}
	for _, w := range strings.Fields("mr mrs ms dr prof st sr jr vs e.g i.e no fig vol approx gen sen rep gov lt col sgt rev " +
		"dhr mevr drs ir ing mw nr ca bijv bv o.a d.w.z m.b.t i.v.m t.o.v n.a.v m.a.w z.s.m resp incl excl max min") {
		m[w] = true
	}
	return m
}()

// goesOn reports whether the full stop after before belongs to a short form or an initial ("Dr. Smith", "J. Bakker",
// "bijv. hier"), so the sentence goes on.
func goesOn(before, stop, after string) bool {
	if strings.TrimSpace(stop) != "." {
		return false
	}
	if r, _ := utf8.DecodeRuneInString(after); unicode.IsLower(r) {
		return true
	}
	word := strings.TrimLeft(before[strings.LastIndexAny(before, " \t\n")+1:], "(\"'“‘[")
	if r, n := utf8.DecodeRuneInString(word); n == len(word) && unicode.IsUpper(r) && r != 'I' {
		return true
	}
	return shortForms[strings.ToLower(word)]
}

// shortFirst cuts a long first sentence at its first comma after 30 characters, so the first audio is ready sooner.
func shortFirst(text string, s []Sentence) []Sentence {
	if len(s) == 0 || len(s[0].Text) <= 90 {
		return s
	}
	first := s[0].Text
	i := strings.IndexAny(first[30:], ",;:")
	if i < 0 || 30+i+1 >= len(first)-10 {
		return s
	}
	cut := 30 + i + 1
	head, tail := first[:cut], strings.TrimLeft(first[cut:], " ")
	hr := utf8.RuneCountInString(head)
	a := Sentence{Text: head, Start: s[0].Start, End: s[0].Start + hr}
	b := Sentence{Text: tail, Start: s[0].End - utf8.RuneCountInString(tail), End: s[0].End}
	return append([]Sentence{a, b}, s[1:]...)
}

// cutLong returns byte ranges of s, each at most max bytes where it can be cut at a comma, semicolon or space.
func cutLong(s string, max int) [][2]int {
	if len(s) <= max {
		return [][2]int{{0, len(s)}}
	}
	var out [][2]int
	start := 0
	for len(s)-start > max {
		window := s[start : start+max]
		cut := strings.LastIndexAny(window, ",;:")
		if cut < max/3 {
			cut = strings.LastIndex(window, " ")
		}
		if cut <= 0 {
			cut = max - 1
			for cut > 0 && !utf8.RuneStart(s[start+cut]) {
				cut--
			}
		}
		end := start + cut + 1
		out = append(out, [2]int{start, start + len(strings.TrimRight(s[start:end], " "))})
		start = end
		for start < len(s) && s[start] == ' ' {
			start++
		}
	}
	if start < len(s) {
		out = append(out, [2]int{start, len(s)})
	}
	return out
}

// Formats maps a format name to its content type and file extension.
var Formats = map[string][2]string{"opus": {"audio/ogg", "ogg"}, "mp3": {"audio/mpeg", "mp3"}}

// Encoder turns 16-bit mono PCM into an audio stream.
type Encoder struct {
	cmd    *exec.Cmd
	In     io.WriteCloser
	Out    io.ReadCloser
	errBuf strings.Builder

	waitOnce sync.Once
	waitErr  error
}

// NewEncoder starts opusenc or lame reading PCM at rate Hz from In and writing the encoded stream to Out.
func NewEncoder(format string, rate int) (*Encoder, error) {
	var cmd *exec.Cmd
	switch format {
	case "opus":
		cmd = exec.Command("opusenc", "--quiet", "--raw", "--raw-rate", fmt.Sprint(rate), "--raw-chan", "1", "--raw-bits", "16",
			"--bitrate", "32", "--speech", "--max-delay", "100", "-", "-")
	case "mp3":
		cmd = exec.Command("lame", "--quiet", "-r", "-s", fmt.Sprintf("%g", float64(rate)/1000), "-m", "m", "--bitwidth", "16",
			"--signed", "--little-endian", "-b", "48", "--flush", "-", "-")
	default:
		return nil, fmt.Errorf("unknown format %q", format)
	}
	e := &Encoder{cmd: cmd}
	var err error
	if e.In, err = cmd.StdinPipe(); err != nil {
		return nil, err
	}
	if e.Out, err = cmd.StdoutPipe(); err != nil {
		return nil, err
	}
	cmd.Stderr = &limitedWriter{&e.errBuf, 2000}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	return e, nil
}

// Wait waits for the encoder to finish after In is closed and Out drained. It may be called more than once and
// together with Kill.
func (e *Encoder) Wait() error {
	e.waitOnce.Do(func() {
		if err := e.cmd.Wait(); err != nil {
			e.waitErr = fmt.Errorf("%w: %s", err, strings.TrimSpace(e.errBuf.String()))
		}
	})
	return e.waitErr
}

// Kill stops the encoder; a write to In or a read from Out that blocks returns. Safe to call more than once, from
// any goroutine.
func (e *Encoder) Kill() {
	_ = e.In.Close()
	if e.cmd.Process != nil {
		_ = e.cmd.Process.Kill()
	}
	_ = e.Wait()
}

type limitedWriter struct {
	b *strings.Builder
	n int
}

func (l *limitedWriter) Write(p []byte) (int, error) {
	if l.b.Len() < l.n {
		l.b.Write(p[:min(len(p), l.n-l.b.Len())])
	}
	return len(p), nil
}

// Meta describes a cached audio file.
type Meta struct {
	Format     string      `json:"format"`
	DurationMs int64       `json:"duration_ms"`
	Sentences  []Alignment `json:"sentences"`
}

// Alignment is a sentence's place in the audio and the text.
type Alignment struct {
	StartMs   int64 `json:"start_ms"`
	EndMs     int64 `json:"end_ms"`
	CharStart int   `json:"char_start"`
	CharEnd   int   `json:"char_end"`
}

// Cache keeps audio files by id.
type Cache struct {
	Dir      string
	MaxBytes int64
	mu       sync.Mutex
}

// NewCache opens the directory and clears unfinished files.
func NewCache(dir string, maxBytes int64) (*Cache, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	tmp, _ := filepath.Glob(filepath.Join(dir, "*.tmp"))
	for _, t := range tmp {
		_ = os.Remove(t)
	}
	return &Cache{Dir: dir, MaxBytes: maxBytes}, nil
}

// Path is where a finished file lives.
func (c *Cache) Path(id, format string) string {
	return filepath.Join(c.Dir, id+"."+Formats[format][1])
}

// Get returns the meta of a cached file and marks it used.
func (c *Cache) Get(id string) (Meta, string, bool) {
	var m Meta
	b, err := os.ReadFile(filepath.Join(c.Dir, id+".json"))
	if err != nil || json.Unmarshal(b, &m) != nil {
		return m, "", false
	}
	p := c.Path(id, m.Format)
	if _, err := os.Stat(p); err != nil {
		return m, "", false
	}
	now := time.Now()
	_ = os.Chtimes(p, now, now)
	return m, p, true
}

// Temp makes a file to write a new audio stream into.
func (c *Cache) Temp(id string) (*os.File, error) {
	return os.CreateTemp(c.Dir, id+"-*.tmp")
}

// Commit moves a finished temp file into place with its meta and trims the cache.
func (c *Cache) Commit(id string, tmp string, m Meta) error {
	b, _ := json.Marshal(m)
	if err := os.WriteFile(filepath.Join(c.Dir, id+".json"), b, 0o644); err != nil {
		return err
	}
	if err := os.Rename(tmp, c.Path(id, m.Format)); err != nil {
		return err
	}
	c.trim()
	return nil
}

func (c *Cache) trim() {
	c.mu.Lock()
	defer c.mu.Unlock()
	files, _ := filepath.Glob(filepath.Join(c.Dir, "*.*"))
	type f struct {
		path string
		size int64
		mod  time.Time
	}
	var audio []f
	var total int64
	for _, p := range files {
		ext := filepath.Ext(p)
		if ext != ".ogg" && ext != ".mp3" {
			continue
		}
		st, err := os.Stat(p)
		if err != nil {
			continue
		}
		audio = append(audio, f{p, st.Size(), st.ModTime()})
		total += st.Size()
	}
	sort.Slice(audio, func(i, j int) bool { return audio[i].mod.Before(audio[j].mod) })
	for _, a := range audio {
		if total <= c.MaxBytes {
			break
		}
		_ = os.Remove(a.path)
		_ = os.Remove(strings.TrimSuffix(a.path, filepath.Ext(a.path)) + ".json")
		total -= a.size
	}
}
