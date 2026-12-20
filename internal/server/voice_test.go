package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"testing/iotest"
	"time"

	"compass/internal/speech"
)

// The text's language picks the voice; a voice asked for speaks its own language only.
func TestPickVoice(t *testing.T) {
	s, _, _, _ := testServer(t)
	const en, nl, de = "The house is on the hill and it has a garden.", "Het huis staat op de heuvel en het heeft een tuin.", "Das Haus ist auf dem Hügel und es hat einen Garten mit der Bank."
	if _, _, status, _ := s.pickVoice("", "", en); status != 503 {
		t.Fatalf("before the voices are there: %d", status)
	}
	fakeVoice(t, s, 10, nil)
	for _, c := range []struct {
		id, lang, text string
		status         int
		want           string
	}{
		{"", "", en, 0, "en-charles"}, {"", "", nl, 0, "nl-alba"}, {"", "", "Hello", 0, "en-charles"}, {"", "nl-BE", "Hello", 0, "nl-alba"},
		{"nl-anna", "", nl, 0, "nl-anna"}, {"en-george", "", "Hoi", 0, "en-george"}, {"en-george", "en", nl, 0, "en-george"},
		{"en-george", "", nl, 422, ""}, {"", "", de, 422, ""}, {"", "de", "Hallo", 422, ""}, {"af_heart", "", en, 400, ""},
	} {
		v, vo, status, msg := s.pickVoice(c.id, c.lang, c.text)
		if status != c.status || v.ID != c.want && status == 0 || status == 0 && (vo == nil || msg != "") || status != 0 && msg == "" {
			t.Errorf("%+v: voice %q, %d %q", c, v.ID, status, msg)
		}
	}
}

// Dutch reaches the program with its numbers written out, and with the voice's address.
func TestSayDutch(t *testing.T) {
	s, h, app, _ := testServer(t)
	fakeVoice(t, s, 4800, nil)
	var mu sync.Mutex
	var texts, urls []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			return
		}
		_ = r.ParseForm()
		mu.Lock()
		texts, urls = append(texts, r.Form.Get("text")), append(urls, r.Form.Get("voice_url"))
		mu.Unlock()
		_, _ = w.Write(append(wavHeader(24000), make([]byte, 4800)...))
	}))
	defer srv.Close()
	for _, v := range s.voices {
		v.url = srv.URL
	}
	w := do(h, "POST", "/v1/speak?alignment=1", app, `{"text":"Het is 22.30 uur in de stad. Er zijn nog 12 mensen op het plein."}`)
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	if len(texts) != 2 || texts[0] != "Het is tweeëntwintig uur dertig in de stad." || texts[1] != "Er zijn nog twaalf mensen op het plein." || !strings.Contains(urls[0], "/dutch/embeddings/alba.") {
		t.Fatalf("%q %q", texts, urls)
	}
	// The offsets are those of the text as sent.
	var a struct {
		Sentences []struct {
			CharEnd int `json:"char_end"`
		} `json:"sentences"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &a); err != nil || len(a.Sentences) != 2 || a.Sentences[0].CharEnd != 28 {
		t.Fatalf("%v %+v", err, a)
	}
	if w := do(h, "POST", "/v1/speak", app, `{"text":"Hello there.","speed":1.5}`); w.Code != 400 {
		t.Fatalf("speed: %d", w.Code)
	}
}

func TestVoiceCapabilities(t *testing.T) {
	s, h, app, _ := testServer(t)
	read := func() (n int, title string) {
		var c struct {
			Voices []speech.Voice
			Models map[string]string
		}
		if err := json.Unmarshal(do(h, "GET", "/v1/capabilities", app, "").Body.Bytes(), &c); err != nil || c.Voices == nil {
			t.Fatalf("%v %+v", err, c)
		}
		return len(c.Voices), c.Models["voice"]
	}
	if n, m := read(); n != 0 || m != "" {
		t.Fatalf("%d voices before they are there (%s)", n, m)
	}
	fakeVoice(t, s, 10, nil)
	if n, m := read(); n != len(speech.Languages[0].Voices)+len(speech.Languages[1].Voices) || m != speech.Title {
		t.Fatalf("%d voices of %s", n, m)
	}
}

// What the voice program says about a text never reaches the log.
func TestQuietVoice(t *testing.T) {
	for line, keep := range map[string]bool{
		"WARNING: Chunk has 60 tokens (max 50), generation may skip words: 'Dear Anna...'": false, "INFO: Generated": false,
		"ERROR: Error in generation: out of memory": true, "thread 'main' panicked at src/main.rs:1": true,
	} {
		if quietVoice([]byte(line)) != keep {
			t.Errorf("%q", line)
		}
	}
}

func TestReadWAV(t *testing.T) {
	read := func(r io.Reader) (pcm []byte, rate int, err error) {
		err = readWAV(r, func(b []byte, hz int) error {
			if len(b)%2 != 0 {
				t.Errorf("half a sample in %d bytes", len(b))
			}
			pcm, rate = append(pcm, b...), hz
			return nil
		})
		return pcm, rate, err
	}
	whole := append(wavHeader(24000), 1, 2, 3, 4, 5, 6, 7)
	for name, r := range map[string]io.Reader{"at once": bytes.NewReader(whole), "byte by byte": iotest.OneByteReader(bytes.NewReader(whole))} {
		if pcm, rate, err := read(r); err != nil || rate != 24000 || !bytes.Equal(pcm, []byte{1, 2, 3, 4, 5, 6}) {
			t.Errorf("%s: %v %d %v", name, pcm, rate, err)
		}
	}
	for _, b := range [][]byte{nil, []byte("no audio"), wavHeader(24000)} {
		if _, _, err := read(bytes.NewReader(b)); err == nil {
			t.Errorf("%d bytes taken for audio", len(b))
		}
	}
	broken := io.MultiReader(bytes.NewReader(whole), iotest.ErrReader(errors.New("gone")))
	if pcm, _, err := read(broken); err == nil || len(pcm) == 0 {
		t.Errorf("broken off: %v %v", pcm, err)
	}
}

// The first audio goes out while the sentence is still being made.
func TestSpeechStreamsWithinASentence(t *testing.T) {
	s, _, _, _ := testServer(t)
	fakeVoice(t, s, 4800, nil)
	finish := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			return
		}
		_, _ = w.Write(append(wavHeader(24000), make([]byte, 4800)...))
		w.(http.Flusher).Flush()
		<-finish
		_, _ = w.Write(make([]byte, 4800))
	}))
	defer srv.Close()
	s.voices[0].url = srv.URL
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	sp, err := s.sayOne(ctx, true, "One sentence.", s.voices[0], speech.Languages[0].Voices[0])
	if err != nil || sp.rate != 24000 {
		t.Fatalf("%+v %v", sp, err)
	}
	n := len(<-sp.pcm)
	close(finish)
	for b := range sp.pcm {
		n += len(b)
	}
	if sp.err != nil || n != 9600 {
		t.Fatalf("%d bytes, %v", n, sp.err)
	}
}

// Files of the voice Compass used before are removed, and nothing else.
func TestRetiredModels(t *testing.T) {
	s, _, _, _ := testServer(t)
	for _, n := range []string{"kokoro-v1.0.onnx", "kokoro-voices-v1.0.bin.part", "pocket-en.safetensors"} {
		if err := os.WriteFile(filepath.Join(s.models.Dir, n), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	s.models.RemoveRetired()
	ents, _ := os.ReadDir(s.models.Dir)
	if len(ents) != 1 || ents[0].Name() != "pocket-en.safetensors" {
		t.Fatalf("%v", ents)
	}
}

func TestVoiceMetrics(t *testing.T) {
	s, _, _, _ := testServer(t)
	find := func() ComponentView {
		for _, c := range s.metricsView(context.Background(), nil).Components {
			if c.Name == "voice_nl" {
				return c
			}
		}
		t.Fatal("no Dutch voice")
		return ComponentView{}
	}
	if c := find(); c.Ready || c.Asleep {
		t.Fatalf("before its files are there: %+v", c)
	}
	fakeVoice(t, s, 10, nil)
	if c := find(); !c.Ready || !c.Asleep || c.Running {
		t.Fatalf("asleep: %+v", c)
	}
	release, err := s.voices[1].proc.Use(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	if c := find(); !c.Ready || c.Asleep || c.Restarts != 0 {
		t.Fatalf("awake: %+v", c)
	}
}
