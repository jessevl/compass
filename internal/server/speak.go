package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"strings"
	"time"
	"unicode/utf8"

	"compass/internal/audio"
	"compass/internal/queue"
	"compass/internal/speech"
	"compass/internal/store"
)

// workerClient calls the ONNX worker.
type workerClient struct {
	url    string
	client *http.Client
}

func (c *workerClient) post(ctx context.Context, path string, body any) (*http.Response, error) {
	b, _ := json.Marshal(body)
	req, err := http.NewRequestWithContext(ctx, "POST", c.url+path, bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.client.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != 200 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 500))
		resp.Body.Close()
		return nil, &workerError{path, resp.StatusCode, strings.TrimSpace(string(msg))}
	}
	return resp, nil
}

// workerError is the worker's own error answer (it ran and failed), as opposed to no answer at all.
type workerError struct {
	path   string
	status int
	msg    string
}

func (e *workerError) Error() string { return fmt.Sprintf("worker %s: %d %s", e.path, e.status, e.msg) }

func (c *workerClient) vectors(ctx context.Context, path, field string, items []string) ([][]float32, error) {
	resp, err := c.post(ctx, path, map[string]any{field: items})
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var out struct {
		Vectors [][]float32 `json:"vectors"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	if len(out.Vectors) != len(items) {
		return nil, fmt.Errorf("worker returned %d vectors for %d inputs", len(out.Vectors), len(items))
	}
	return out.Vectors, nil
}

const maxSpeakChars = 20000

func (s *Server) speak(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Text   string  `json:"text"`
		Voice  string  `json:"voice"`
		Lang   string  `json:"lang"`
		Speed  float64 `json:"speed"`
		Format string  `json:"format"`
	}
	if !decodeBody(w, r, &body) {
		return
	}
	if isNow(r) {
		defer s.gate.Enter()()
	}
	body.Text = strings.TrimSpace(body.Text)
	if body.Speed == 0 {
		body.Speed = 1
	}
	if body.Format == "" {
		body.Format = "opus"
	}
	switch {
	case body.Text == "":
		apiError(w, 400, "bad_input", "text is empty", 0)
		return
	case utf8.RuneCountInString(body.Text) > maxSpeakChars:
		apiError(w, 413, "too_large", "text is longer than 20,000 characters", 0)
		return
	case body.Speed != 1:
		apiError(w, 400, "bad_input", "the voices speak at one speed: change it in the player", 0)
		return
	case audio.Formats[body.Format] == [2]string{}:
		apiError(w, 400, "bad_input", "format is opus or mp3", 0)
		return
	}
	v, vo, status, msg := s.pickVoice(body.Voice, body.Lang, body.Text)
	if status != 0 {
		code := map[int]string{400: "bad_input", 422: "unsupported", 503: "loading"}[status]
		apiError(w, status, code, msg, map[int]int{503: 30}[status])
		return
	}
	align := r.URL.Query().Get("alignment") == "1"
	id := store.Key("speak", speech.Title, speechVersion, v.ID, body.Format, body.Text)[:32]
	if meta, path, ok := s.audio.Get(id); ok {
		callOf(r.Context()).Cached()
		if align {
			writeJSON(w, alignResp(meta))
			return
		}
		s.serveAudio(w, r, path, meta)
		return
	}
	sentences := audio.Split(body.Text)
	if len(sentences) == 0 {
		apiError(w, 400, "bad_input", "text has nothing to say", 0)
		return
	}
	tmp, err := s.audio.Temp(id)
	if err != nil {
		apiError(w, 500, "internal", "cannot write audio", 0)
		return
	}
	defer os.Remove(tmp.Name()) // a no-op once committed
	defer tmp.Close()

	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	now := isNow(r)
	start := time.Now()

	// The first sentence decides the sample rate the encoder needs.
	said, err := s.sayOne(ctx, now, sentences[0].Text, vo, v)
	if err != nil {
		s.speakFailed(w, r, err, now)
		return
	}
	rate := said.rate
	callOf(r.Context()).FirstOutput()
	slog.Info("speech first audio ready", "ms", time.Since(start).Milliseconds())
	enc, err := audio.NewEncoder(body.Format, rate)
	if err != nil {
		apiError(w, 500, "internal", "no audio encoder", 0)
		return
	}
	// The encoder dies with the request: a client that goes away (or any return below) never leaves a write to the
	// encoder blocked with nobody reading its output, which would hold the now gate forever.
	stopKill := context.AfterFunc(ctx, enc.Kill)
	defer stopKill()
	defer enc.Kill()
	var out io.Writer = tmp
	streamed := !align
	if streamed {
		w.Header().Set("Content-Type", audio.Formats[body.Format][0])
		w.Header().Set("X-Compass-Model", speech.Title)
		w.Header().Set("Cache-Control", "no-store")
		w.WriteHeader(200)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		out = io.MultiWriter(tmp, flushWriter{w})
	}
	// abort ends an answer that cannot be finished: a streamed one is broken off (the client sees a broken response,
	// never a clean end with the audio cut short), an alignment one answers 500. Nothing is cached (the temp file is
	// removed by the defer above).
	abort := func(msg string, err error) {
		if r.Context().Err() != nil {
			return
		}
		slog.Warn(msg, "err", err)
		if !streamed {
			apiError(w, 500, "internal", msg, 0)
			return
		}
		cancel()
		panic(http.ErrAbortHandler)
	}
	copied := make(chan error, 1)
	go func() {
		_, err := io.Copy(out, enc.Out)
		if err != nil {
			// The client (or the temp file) took no more: stop the speech and keep the encoder from blocking.
			cancel()
			_, _ = io.Copy(io.Discard, enc.Out)
		}
		copied <- err
	}()
	meta := audio.Meta{Format: body.Format}
	var samples int64
	for i, sen := range sentences {
		if i > 0 {
			if said, err = s.sayOne(ctx, now, sen.Text, vo, v); err != nil {
				enc.Kill()
				<-copied
				if !streamed {
					s.speakFailed(w, r, err, now)
					return
				}
				abort("speech stopped", err)
				return
			}
		}
		from := samples
		pause := audio.NewPause(rate, 100, 400)
		write := func(pcm []byte) bool {
			if _, err := enc.In.Write(pcm); err != nil {
				enc.Kill()
				cerr := <-copied
				abort("audio encoding failed", errors.Join(err, cerr))
				return false
			}
			samples += int64(len(pcm) / 2)
			return true
		}
		for pcm := range said.pcm {
			if !write(pause.Next(pcm)) {
				return
			}
		}
		if said.err != nil {
			enc.Kill()
			<-copied
			abort("speech stopped", said.err)
			return
		}
		if !write(pause.End()) {
			return
		}
		callOf(r.Context()).Items(1)
		meta.Sentences = append(meta.Sentences, audio.Alignment{StartMs: from * 1000 / int64(rate),
			EndMs: samples * 1000 / int64(rate), CharStart: sen.Start, CharEnd: sen.End})
	}
	_ = enc.In.Close()
	cerr := <-copied
	if err := enc.Wait(); err != nil || cerr != nil {
		abort("audio encoding failed", errors.Join(err, cerr))
		return
	}
	meta.DurationMs = samples * 1000 / int64(rate)
	if err := tmp.Close(); err != nil {
		slog.Warn("audio cache write failed", "err", err) // e.g. a full disk: keep nothing half-written
	} else if err := s.audio.Commit(id, tmp.Name(), meta); err != nil {
		slog.Warn("audio cache write failed", "err", err)
	}
	if align {
		writeJSON(w, alignResp(meta))
	}
}

// spoken is a sentence being said. pcm closes when it is finished or broken off; err counts from then on.
type spoken struct {
	rate int
	pcm  chan []byte
	err  error
}

// sayOne starts one sentence and returns at its first audio. It holds a voice slot only while that sentence is made, so
// people waiting can go between; the audio waits in memory, so a slow listener does not keep the slot. Cancel ctx to
// stop it.
func (s *Server) sayOne(ctx context.Context, now bool, text string, vo *voice, v speech.Voice) (*spoken, error) {
	call := callOf(ctx)
	start := time.Now()
	if !now {
		if err := s.gate.WaitIdle(ctx); err != nil {
			return nil, err
		}
	}
	release, err := s.voiceQ.Acquire(ctx, now, appOf(ctx))
	call.Waited(time.Since(start))
	if err != nil {
		return nil, err
	}
	release = call.Hold(release)
	// Room for minutes of audio: a sentence is seconds long and comes in pieces of at least 80 ms.
	sp := &spoken{pcm: make(chan []byte, 4096)}
	first := make(chan struct{})
	go func() {
		started := false
		sp.err = vo.say(ctx, v, text, func(pcm []byte, rate int) error {
			if !started {
				sp.rate, started = rate, true
				close(first)
			}
			select {
			case sp.pcm <- pcm:
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		})
		release()
		close(sp.pcm)
		if !started {
			close(first)
		}
	}()
	<-first
	if sp.rate == 0 {
		return nil, sp.err
	}
	return sp, nil
}

func (s *Server) speakFailed(w http.ResponseWriter, r *http.Request, err error, now bool) {
	if r.Context().Err() != nil {
		return
	}
	if errors.Is(err, queue.ErrBusy) || strings.Contains(err.Error(), "busy") {
		apiError(w, 503, "busy", "too much work is waiting", retryFor(now))
		return
	}
	slog.Warn("speech failed", "err", err)
	apiError(w, 503, "loading", "the voice model is not answering", 10)
}

type flushWriter struct{ w http.ResponseWriter }

func (f flushWriter) Write(b []byte) (int, error) {
	n, err := f.w.Write(b)
	if fl, ok := f.w.(http.Flusher); ok {
		fl.Flush()
	}
	return n, err
}

func alignResp(m audio.Meta) map[string]any {
	return map[string]any{"format": m.Format, "duration_ms": m.DurationMs, "sentences": m.Sentences}
}

func (s *Server) serveAudio(w http.ResponseWriter, r *http.Request, path string, m audio.Meta) {
	f, err := os.Open(path)
	if err != nil {
		apiError(w, 404, "not_found", "no such audio", 0)
		return
	}
	defer f.Close()
	st, _ := f.Stat()
	w.Header().Set("Content-Type", audio.Formats[m.Format][0])
	w.Header().Set("X-Compass-Model", speech.Title)
	w.Header().Set("X-Compass-Duration-Ms", fmt.Sprint(m.DurationMs))
	http.ServeContent(w, r, "", st.ModTime(), f)
}
