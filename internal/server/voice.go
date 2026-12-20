package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"compass/internal/child"
	"compass/internal/lang"
	"compass/internal/speech"
)

// speechVersion is part of the audio cache's key: raise it when the same text is to sound different.
const speechVersion = "1"

// voice is one language's Pocket TTS process. It starts in well under a second and holds half a gigabyte or more, so it
// runs only while something is read aloud and a few minutes after.
type voice struct {
	lang   *speech.Language
	proc   *child.OnDemand
	port   int
	url    string
	client *http.Client
}

func newVoice(l *speech.Language, path string, port int) *voice {
	u := fmt.Sprintf("http://127.0.0.1:%d", port)
	return &voice{lang: l, port: port, url: u, client: &http.Client{Timeout: 5 * time.Minute}, proc: &child.OnDemand{
		Child: &child.Child{Name: l.ModelID, Path: path, Health: u + "/health",
			Log: &child.PrefixWriter{Prefix: "[" + l.ModelID + "] ", W: os.Stderr, Keep: quietVoice}},
		Idle: 5 * time.Minute, Wait: 30 * time.Second}}
}

// quietVoice keeps the voice program's errors only: its warnings can quote the text it reads.
func quietVoice(line []byte) bool {
	return bytes.HasPrefix(line, []byte("ERROR")) || bytes.Contains(line, []byte("panicked at"))
}

// open makes the voice usable once its files are there.
func (v *voice) open(ctx context.Context, dir string, paths map[string]string, threads int) error {
	args, env, err := v.lang.Setup(dir, paths, v.port, threads)
	if err != nil {
		return err
	}
	v.proc.Args, v.proc.Env = args, env
	v.proc.Open(ctx)
	return nil
}

func (v *voice) ready() bool { return v.proc.Opened() }

// say speaks one sentence and hands its audio to emit as it is made: whole 16-bit mono samples and their rate.
func (v *voice) say(ctx context.Context, vo speech.Voice, text string, emit func(pcm []byte, rate int) error) error {
	release, err := v.proc.Use(ctx)
	if err != nil {
		return err
	}
	defer release()
	form := url.Values{"text": {v.lang.Prepare(text)}, "voice_url": {v.lang.VoiceURL(vo)}}
	req, err := http.NewRequestWithContext(ctx, "POST", v.url+"/tts", strings.NewReader(form.Encode()))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	resp, err := v.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return fmt.Errorf("the voice answered %d", resp.StatusCode)
	}
	return readWAV(resp.Body, emit)
}

// readWAV hands on the samples of a streamed WAV file, whose header cannot know the length yet.
func readWAV(r io.Reader, emit func(pcm []byte, rate int) error) error {
	h := make([]byte, 44)
	if _, err := io.ReadFull(r, h); err != nil || string(h[:4]) != "RIFF" || string(h[36:40]) != "data" || binary.LittleEndian.Uint16(h[22:]) != 1 || binary.LittleEndian.Uint16(h[34:]) != 16 {
		return errNoAudio
	}
	rate := int(binary.LittleEndian.Uint32(h[24:]))
	heard := false
	for {
		b := make([]byte, 16<<10)
		n, err := io.ReadAtLeast(r, b, 2)
		if n%2 == 1 && err == nil { // half a sample: its other half is next
			var m int
			m, err = io.ReadFull(r, b[n:n+1])
			n += m
		}
		if n &^= 1; n > 0 {
			heard = true
			if err := emit(b[:n], rate); err != nil {
				return err
			}
		}
		switch {
		case errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF):
			if !heard {
				return errNoAudio
			}
			return nil
		case err != nil:
			return err
		}
	}
}

var errNoAudio = errors.New("the voice gave no audio")

// pickVoice finds the voice for a text: the one asked for, or the first of the text's language. status is 0, or the
// answer's status with what to say.
func (s *Server) pickVoice(id, code, text string) (v speech.Voice, vo *voice, status int, msg string) {
	code = lang.Primary(code)
	if code == "" {
		if l, sure := lang.Guess(text); sure > 0.5 {
			code = l
		}
	}
	l := speech.ByCode(code)
	switch {
	case code != "" && l == nil:
		return v, nil, 422, "no voice speaks this language"
	case id != "":
		var of *speech.Language
		var ok bool
		if v, of, ok = speech.Find(id); !ok {
			return v, nil, 400, "unknown voice"
		}
		if l != nil && l != of {
			return v, nil, 422, "this voice speaks another language than the text"
		}
		l = of
	default:
		if l == nil {
			l = speech.Languages[0]
		}
		v = l.Voices[0]
	}
	for _, x := range s.voices {
		if x.lang == l && x.ready() {
			return v, x, 0, ""
		}
	}
	return v, nil, 503, "the voice is loading"
}
