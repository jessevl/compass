package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/gif"
	"image/jpeg"
	_ "image/png"
	"io"
	"log/slog"
	"math"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"golang.org/x/image/draw"
	_ "golang.org/x/image/webp"

	"compass/internal/llm"
	"compass/internal/models"
	"compass/internal/queue"
	"compass/internal/store"
	"compass/internal/tasks"
)

const maxBody = 8 << 20

type ctxKey int

const appKey ctxKey = 0

// appOf is the app (token name) a request came from; the queues let apps take turns by it.
func appOf(ctx context.Context) string {
	app, _ := ctx.Value(appKey).(string)
	return app
}

// Handler is the whole API.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/health", s.health)
	mux.Handle("GET /v1/capabilities", s.auth(s.capabilities, false))
	mux.Handle("POST /v1/text/{task}", s.auth(s.measured(textFn, s.text), false))
	mux.Handle("POST /v1/embed", s.auth(s.measured(embedFn, s.embedHandler), false))
	mux.Handle("POST /v1/faces", s.auth(s.measured(fixed("faces"), s.facesHandler), false))
	mux.Handle("POST /v1/speak", s.auth(s.measured(fixed("speak"), s.speak), false))
	mux.Handle("GET /v1/tokens", s.auth(s.tokenList, true))
	mux.Handle("POST /v1/tokens/{app}", s.auth(s.tokenAdd, true))
	mux.Handle("DELETE /v1/tokens/{app}", s.auth(s.tokenRevoke, true))
	mux.Handle("GET /v1/metrics", s.auth(s.metricsHandler, true))
	mux.Handle("GET /v1/usage", s.auth(s.usageHandler, false))
	return logRequests(mux)
}

// apiError writes the contract's error shape.
func apiError(w http.ResponseWriter, status int, code, msg string, retry int) {
	if retry > 0 {
		w.Header().Set("Retry-After", fmt.Sprint(retry))
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"code": code, "message": msg}})
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func (s *Server) auth(h http.HandlerFunc, admin bool) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		tok, _ := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
		app, isAdmin, ok := s.tokens.Check(strings.TrimSpace(tok))
		if !ok || (admin && !isAdmin) {
			apiError(w, 401, "unauthorized", "a valid token is needed", 0)
			return
		}
		r.Body = http.MaxBytesReader(w, r.Body, maxBody)
		if lw, ok := w.(*logWriter); ok {
			lw.app = app
		}
		h(w, r.WithContext(context.WithValue(r.Context(), appKey, app)))
	})
}

// logWriter records status and size; the log keeps counts and timings, never input text.
type logWriter struct {
	http.ResponseWriter
	status int
	bytes  int
	app    string
}

func (l *logWriter) WriteHeader(c int) { l.status = c; l.ResponseWriter.WriteHeader(c) }
func (l *logWriter) Write(b []byte) (int, error) {
	if l.status == 0 {
		l.status = 200
	}
	n, err := l.ResponseWriter.Write(b)
	l.bytes += n
	return n, err
}
func (l *logWriter) Flush() {
	if f, ok := l.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func logRequests(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		lw := &logWriter{ResponseWriter: w}
		h.ServeHTTP(lw, r)
		if r.URL.Path == "/v1/health" || r.URL.Path == "/v1/metrics" {
			return // asked every few seconds by health checks and Yard's sampling
		}
		slog.Info("request", "method", r.Method, "path", r.URL.Path, "app", lw.app, "priority", r.Header.Get("X-Priority"),
			"status", lw.status, "in", r.ContentLength, "out", lw.bytes, "ms", time.Since(start).Milliseconds())
	})
}

func isNow(r *http.Request) bool {
	return strings.EqualFold(strings.TrimSpace(r.Header.Get("X-Priority")), "now")
}

func retryFor(now bool) int {
	if now {
		return 2
	}
	return 30
}

// acquire takes a model slot or answers busy.
func acquire(w http.ResponseWriter, r *http.Request, q *queue.Queue) (func(), bool) {
	now := isNow(r)
	call := callOf(r.Context())
	start := time.Now()
	release, err := q.Acquire(r.Context(), now, appOf(r.Context()))
	call.Waited(time.Since(start))
	if err != nil {
		if errors.Is(err, queue.ErrBusy) {
			apiError(w, 503, "busy", "too much work is waiting", retryFor(now))
		}
		return nil, false
	}
	return call.Hold(release), true
}

func (s *Server) loadingStatus() bool {
	return !ready(s.chatChild) || !ready(s.embedChild) || !ready(s.workerChild) || s.faces.Load() == nil
}

func (s *Server) health(w http.ResponseWriter, r *http.Request) {
	st, ready := "ok", true
	if s.loadingStatus() {
		st, ready = "loading", false
	}
	writeJSON(w, map[string]any{"status": st, "ready": ready, "version": s.Version})
}

var voices = []struct {
	ID, Name, Lang, Gender string
}{
	{"af_heart", "Heart", "en-US", "female"}, {"af_bella", "Bella", "en-US", "female"}, {"af_nicole", "Nicole", "en-US", "female"},
	{"af_aoede", "Aoede", "en-US", "female"}, {"af_kore", "Kore", "en-US", "female"}, {"af_sarah", "Sarah", "en-US", "female"},
	{"af_nova", "Nova", "en-US", "female"}, {"af_sky", "Sky", "en-US", "female"}, {"af_alloy", "Alloy", "en-US", "female"},
	{"af_jessica", "Jessica", "en-US", "female"}, {"af_river", "River", "en-US", "female"},
	{"am_michael", "Michael", "en-US", "male"}, {"am_fenrir", "Fenrir", "en-US", "male"}, {"am_puck", "Puck", "en-US", "male"},
	{"am_echo", "Echo", "en-US", "male"}, {"am_eric", "Eric", "en-US", "male"}, {"am_liam", "Liam", "en-US", "male"},
	{"am_onyx", "Onyx", "en-US", "male"}, {"am_adam", "Adam", "en-US", "male"},
	{"bf_emma", "Emma", "en-GB", "female"}, {"bf_isabella", "Isabella", "en-GB", "female"}, {"bf_alice", "Alice", "en-GB", "female"},
	{"bf_lily", "Lily", "en-GB", "female"},
	{"bm_george", "George", "en-GB", "male"}, {"bm_fable", "Fable", "en-GB", "male"}, {"bm_lewis", "Lewis", "en-GB", "male"},
	{"bm_daniel", "Daniel", "en-GB", "male"},
}

func voiceKnown(id string) bool {
	for _, v := range voices {
		if v.ID == id {
			return true
		}
	}
	return false
}

func (s *Server) capabilities(w http.ResponseWriter, r *http.Request) {
	ms := map[string]string{}
	out := map[string]any{"version": s.Version, "device": s.cfg.Device, "tasks": []string{}, "vision": false,
		"embed": map[string]any{}, "voices": []any{}, "faces": false}
	if s.deviceNote != "" {
		out["device_note"] = s.deviceNote
	}
	textOK := ready(s.chatChild)
	if textOK {
		ms["text"] = s.titles["text"]
		out["tasks"] = tasks.Names()
		out["vision"] = s.vision.Load()
	}
	embed := map[string]any{}
	if ready(s.embedChild) {
		ms["embed_text"] = s.titles["embed_text"]
		embed["text"] = map[string]int{"dims": 384}
	}
	if ready(s.workerChild) {
		ms["embed_image"] = s.titles["embed_image"]
		embed["image"] = map[string]int{"dims": 768}
		ms["voice"] = s.titles["voice"]
		vs := make([]map[string]string, len(voices))
		for i, v := range voices {
			vs[i] = map[string]string{"id": v.ID, "name": v.Name, "lang": v.Lang, "gender": v.Gender}
		}
		out["voices"] = vs
	}
	out["embed"] = embed
	if s.faces.Load() != nil {
		ms["faces"] = s.titles["faces"]
		out["faces"] = true
	}
	out["models"] = ms
	loading := s.models.Loading()
	if loading == nil {
		loading = []models.Progress{}
	}
	out["loading"] = loading
	writeJSON(w, out)
}

// canonical re-encodes JSON with sorted keys so equal inputs share a cache key.
func canonical(raw json.RawMessage) string {
	var v any
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	if err := d.Decode(&v); err != nil {
		return string(raw)
	}
	b, _ := json.Marshal(v)
	return string(b)
}

// textFn names a known task's function; an unknown task is not counted (its name is the caller's text).
func textFn(r *http.Request) string {
	if t, ok := tasks.Get(r.PathValue("task")); ok {
		return "text/" + t.Name
	}
	return ""
}

func (s *Server) text(w http.ResponseWriter, r *http.Request) {
	call := callOf(r.Context())
	task, ok := tasks.Get(r.PathValue("task"))
	if !ok {
		apiError(w, 404, "unknown_task", "no task "+r.PathValue("task"), 0)
		return
	}
	var body struct {
		Input  json.RawMessage `json:"input"`
		Stream bool            `json:"stream"`
		Cache  *bool           `json:"cache"`
	}
	if !decodeBody(w, r, &body) {
		return
	}
	if !ready(s.chatChild) {
		apiError(w, 503, "loading", "the text model is loading", 30)
		return
	}
	model := s.titles["text"]
	useCache := body.Cache == nil || *body.Cache
	key := store.Key("text", task.Name, fmt.Sprint(task.Version), model, canonical(body.Input))
	start := time.Now()
	var sse *sseWriter
	if body.Stream {
		sse = newSSE(w)
	}
	if useCache {
		if v, ok := s.cache.Get(key); ok {
			call.Cached()
			resp := map[string]any{"task": task.Name, "model": model, "output": json.RawMessage(v), "ms": time.Since(start).Milliseconds(), "cached": true}
			if sse != nil {
				sse.event("done", resp)
			} else {
				writeJSON(w, resp)
			}
			return
		}
	}
	fail := func(status int, code, msg string, retry int) {
		if sse != nil && sse.started {
			call.Fail()
			sse.event("error", map[string]any{"error": map[string]string{"code": code, "message": msg}})
			return
		}
		apiError(w, status, code, msg, retry)
	}
	now := isNow(r)
	if now {
		defer s.gate.Enter()()
	}
	var out any
	var err error
	for {
		// Background work waits while anyone waits on Compass, and a non-streamed run is stopped and started again
		// when a now call begins (streamed text cannot be taken back).
		waitStart := time.Now()
		if !now {
			if err := s.gate.WaitIdle(r.Context()); err != nil {
				return
			}
		}
		pre := s.gate.Preempted()
		var release func()
		release, err = s.chatQ.Acquire(r.Context(), now, appOf(r.Context()))
		call.Waited(time.Since(waitStart))
		if err != nil {
			if errors.Is(err, queue.ErrBusy) {
				fail(503, "busy", "too much work is waiting", retryFor(now))
			}
			return
		}
		if !now && s.gate.Active() {
			release()
			continue
		}
		release = call.Hold(release)
		ctx, cancel := context.WithCancel(r.Context())
		var preempted atomic.Bool
		if !now && sse == nil {
			go func() {
				select {
				case <-pre:
					preempted.Store(true)
					slog.Info("stopping a background task for a now call", "task", task.Name)
					cancel()
				case <-ctx.Done():
				}
			}()
		}
		complete := func(ctx context.Context, req llm.Request, onDelta func(string)) (llm.Result, error) {
			t0 := time.Now()
			res, err := s.chat.Complete(ctx, req, onDelta)
			// Tokens per second count the writing only, not the reading of the prompt before the first token.
			call.Generated(res.PromptTokens, res.CompletionTokens, time.Since(t0)-res.FirstToken)
			return res, err
		}
		env := &tasks.Env{Complete: complete, Vision: s.vision.Load()}
		if sse != nil {
			env.OnText = func(d string) {
				call.FirstOutput()
				sse.event("delta", map[string]string{"text": d})
			}
		}
		out, err = task.Run(ctx, env, body.Input)
		cancel()
		release()
		if err != nil && preempted.Load() && r.Context().Err() == nil {
			call.Preempted()
			slog.Info("background task paused for a now call", "task", task.Name)
			continue
		}
		break
	}
	if err != nil {
		var te *tasks.Error
		switch {
		case errors.As(err, &te):
			status := 400
			switch te.Code {
			case "unsupported":
				status = 422
			case "too_large":
				status = 413
			}
			fail(status, te.Code, te.Msg, 0)
		case r.Context().Err() != nil:
		case errors.Is(err, tasks.ErrModel), strings.Contains(err.Error(), "llama-server 400"):
			slog.Warn("text task failed", "task", task.Name, "err", err)
			fail(500, "model_error", "the model's answer could not be read", 0)
		default:
			slog.Warn("text task failed", "task", task.Name, "err", err)
			fail(503, "loading", "the text model is not answering", 10)
		}
		return
	}
	b, _ := json.Marshal(out)
	if useCache {
		s.cache.Put(key, "text/"+task.Name, b)
	}
	resp := map[string]any{"task": task.Name, "model": model, "output": json.RawMessage(b), "ms": time.Since(start).Milliseconds(), "cached": false}
	if sse != nil {
		sse.event("done", resp)
	} else {
		writeJSON(w, resp)
	}
}

type sseWriter struct {
	w       http.ResponseWriter
	started bool
}

func newSSE(w http.ResponseWriter) *sseWriter { return &sseWriter{w: w} }

func (s *sseWriter) event(name string, v any) {
	if !s.started {
		h := s.w.Header()
		h.Set("Content-Type", "text/event-stream")
		h.Set("Cache-Control", "no-cache")
		h.Set("X-Accel-Buffering", "no")
		s.w.WriteHeader(200)
		s.started = true
	}
	b, _ := json.Marshal(v)
	fmt.Fprintf(s.w, "event: %s\ndata: %s\n\n", name, b)
	if f, ok := s.w.(http.Flusher); ok {
		f.Flush()
	}
}

// decodeBody reads a JSON body; false means the answer (413 above 8 MiB, else 400) has been written.
func decodeBody(w http.ResponseWriter, r *http.Request, v any) bool {
	err := json.NewDecoder(r.Body).Decode(v)
	drain(r)
	if err == nil {
		return true
	}
	var mbe *http.MaxBytesError
	if errors.As(err, &mbe) {
		apiError(w, 413, "too_large", "the body is larger than 8 MiB", 0)
		return false
	}
	apiError(w, 400, "bad_input", "the body is not JSON: "+err.Error(), 0)
	return false
}

// drain reads the rest of a request body: the server notices a client that goes away (and cancels the request's
// context, which stops the model) only once the body has been read to the end.
func drain(r *http.Request) { _, _ = io.Copy(io.Discard, io.LimitReader(r.Body, maxBody)) }

// Embeddings.

func (s *Server) embedHandler(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Space  string   `json:"space"`
		Mode   string   `json:"mode"`
		Texts  []string `json:"texts"`
		Images []string `json:"images"`
		Cache  *bool    `json:"cache"`
	}
	if ct := r.Header.Get("Content-Type"); strings.HasPrefix(ct, "image/") {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			apiError(w, 413, "too_large", "the body is larger than 8 MiB", 0)
			return
		}
		body.Space, body.Images = "image", []string{base64.StdEncoding.EncodeToString(b)}
	} else if !decodeBody(w, r, &body) {
		return
	}
	if isNow(r) {
		defer s.gate.Enter()()
	}
	useCache := body.Cache == nil || *body.Cache
	var model string
	var dims int
	var run func(ctx context.Context) ([][]float32, error)
	var q *queue.Queue
	switch body.Space {
	case "text":
		if !ready(s.embedChild) {
			apiError(w, 503, "loading", "the text embedding model is loading", 30)
			return
		}
		if len(body.Texts) == 0 || len(body.Texts) > 64 {
			apiError(w, 400, "bad_input", "texts must hold 1 to 64 strings", 0)
			return
		}
		prefix := "passage: "
		switch body.Mode {
		case "", "passage":
		case "query":
			prefix = "query: "
		default:
			apiError(w, 400, "bad_input", "mode is passage or query", 0)
			return
		}
		in := make([]string, len(body.Texts))
		for i, t := range body.Texts {
			in[i] = prefix + t
		}
		model, dims, q = s.titles["embed_text"], 384, s.embedQ
		run = func(ctx context.Context) ([][]float32, error) { return s.embed.Embed(ctx, in) }
	case "image":
		callOf(r.Context()).SetFn("embed/image")
		if !ready(s.workerChild) {
			apiError(w, 503, "loading", "the image embedding model is loading", 30)
			return
		}
		model, dims, q = s.titles["embed_image"], 768, s.imageQ
		switch {
		case len(body.Images) > 0 && len(body.Texts) > 0:
			apiError(w, 400, "bad_input", "send images or texts, not both", 0)
			return
		case len(body.Images) > 16:
			apiError(w, 400, "bad_input", "at most 16 images", 0)
			return
		case len(body.Images) > 0:
			for _, im := range body.Images {
				b, err := base64.StdEncoding.DecodeString(im)
				if err != nil {
					apiError(w, 400, "bad_input", "an image is not base64", 0)
					return
				}
				if err := checkImage(b); err != nil {
					imageError(w, err)
					return
				}
			}
			run = func(ctx context.Context) ([][]float32, error) {
				return s.worker.vectors(ctx, "/embed/image", "images", body.Images)
			}
		case len(body.Texts) > 0 && len(body.Texts) <= 64:
			run = func(ctx context.Context) ([][]float32, error) {
				return s.worker.vectors(ctx, "/embed/text", "texts", body.Texts)
			}
		default:
			apiError(w, 400, "bad_input", "images (1 to 16) or texts (1 to 64) are needed", 0)
			return
		}
	default:
		apiError(w, 400, "bad_input", "space is text or image", 0)
		return
	}
	key := store.Key("embed", body.Space, body.Mode, model, strings.Join(body.Texts, "\x00"), strings.Join(body.Images, "\x00"))
	callOf(r.Context()).Items(len(body.Texts) + len(body.Images))
	if useCache {
		if v, ok := s.cache.Get(key); ok {
			callOf(r.Context()).Cached()
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(v)
			return
		}
	}
	release, ok := acquire(w, r, q)
	if !ok {
		return
	}
	vecs, err := run(r.Context())
	release()
	if err != nil {
		if r.Context().Err() == nil {
			// The input was checked above; a failure here is the model's (or its process's), not the caller's.
			slog.Warn("embed failed", "space", body.Space, "err", err)
			modelFailed(w, err)
		}
		return
	}
	b, _ := json.Marshal(map[string]any{"model": model, "dims": dims, "vectors": vecs})
	if useCache {
		s.cache.Put(key, "embed/"+body.Space, b)
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(b)
}

// Faces.

func (s *Server) facesHandler(w http.ResponseWriter, r *http.Request) {
	if isNow(r) {
		defer s.gate.Enter()()
	}
	eng := s.faces.Load()
	if eng == nil {
		apiError(w, 503, "loading", "the face models are loading", 30)
		return
	}
	withImage := r.URL.Query().Get("image_embedding") == "1"
	if withImage && !ready(s.workerChild) {
		apiError(w, 503, "loading", "the image embedding model is loading", 30)
		return
	}
	data, err := io.ReadAll(r.Body)
	if err != nil {
		apiError(w, 413, "too_large", "the body is larger than 8 MiB", 0)
		return
	}
	if strings.HasPrefix(r.Header.Get("Content-Type"), "application/json") {
		var body struct {
			Image string `json:"image"`
		}
		if json.Unmarshal(data, &body) != nil || body.Image == "" {
			apiError(w, 400, "bad_input", "send the image as the body or as base64 in {\"image\"}", 0)
			return
		}
		if data, err = base64.StdEncoding.DecodeString(body.Image); err != nil {
			apiError(w, 400, "bad_input", "image is not base64", 0)
			return
		}
	}
	useCache := r.URL.Query().Get("cache") != "0"
	key := store.Key("faces", s.titles["faces"], fmt.Sprint(withImage), string(data))
	call := callOf(r.Context())
	call.Items(1)
	if useCache {
		if v, ok := s.cache.Get(key); ok {
			call.Cached()
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(v)
			return
		}
	}
	img, err := decodeImage(data)
	if err != nil {
		imageError(w, err)
		return
	}
	t0 := time.Now()
	found, err := eng.Analyze(img)
	call.Computed(time.Since(t0))
	if err != nil {
		apiError(w, 400, "bad_input", "face analysis failed: "+err.Error(), 0)
		return
	}
	type face struct {
		Box       [4]float64    `json:"box"`
		Landmarks [5][2]float64 `json:"landmarks"`
		Score     float32       `json:"score"`
		Quality   float32       `json:"quality"`
		Embedding string        `json:"embedding"`
	}
	out := map[string]any{"model": s.titles["faces"], "width": img.Bounds().Dx(), "height": img.Bounds().Dy()}
	fs := make([]face, 0, len(found))
	for _, f := range found {
		x := face{Box: [4]float64{f.X, f.Y, f.W, f.H}, Score: f.Score, Quality: f.Quality, Embedding: f32b64(f.Embedding[:])}
		for i := 0; i < 5; i++ {
			x.Landmarks[i] = [2]float64{f.Landmarks[2*i], f.Landmarks[2*i+1]}
		}
		fs = append(fs, x)
	}
	out["faces"] = fs
	if withImage {
		release, ok := acquire(w, r, s.imageQ)
		if !ok {
			return
		}
		vecs, err := s.worker.vectors(r.Context(), "/embed/image", "images", []string{base64.StdEncoding.EncodeToString(data)})
		release()
		if err != nil {
			if r.Context().Err() == nil {
				slog.Warn("image embedding failed", "err", err)
				modelFailed(w, err)
			}
			return
		}
		out["image_embedding"] = map[string]any{"model": s.titles["embed_image"], "vector": f32b64(vecs[0])}
	}
	b, _ := json.Marshal(out)
	if useCache {
		s.cache.Put(key, "faces", b)
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(b)
}

// maxPixels bounds the images Compass decodes: a few kilobytes of PNG can claim a picture of gigapixels.
const maxPixels = 16_000_000

var (
	errImageTooLarge = fmt.Errorf("the image is larger than %d megapixels", maxPixels/1_000_000)
	errImageBad      = errors.New("the image cannot be decoded (JPEG, PNG or WebP)")
)

// checkImage reads only an image's header and refuses one that is unreadable or too large.
func checkImage(b []byte) error {
	c, _, err := image.DecodeConfig(bytes.NewReader(b))
	if err != nil || c.Width <= 0 || c.Height <= 0 {
		return errImageBad
	}
	if int64(c.Width)*int64(c.Height) > maxPixels {
		return errImageTooLarge
	}
	return nil
}

// decodeImage decodes an image after checkImage.
func decodeImage(b []byte) (image.Image, error) {
	if err := checkImage(b); err != nil {
		return nil, err
	}
	img, _, err := image.Decode(bytes.NewReader(b))
	if err != nil {
		return nil, errImageBad
	}
	return img, nil
}

func imageError(w http.ResponseWriter, err error) {
	if errors.Is(err, errImageTooLarge) {
		apiError(w, 413, "too_large", err.Error(), 0)
		return
	}
	apiError(w, 400, "bad_input", err.Error(), 0)
}

// modelFailed answers a model (or model process) failure: 500 model_error when the process answered with an error,
// 503 loading when it did not answer at all (it is starting or restarting).
func modelFailed(w http.ResponseWriter, err error) {
	var we *workerError
	if errors.As(err, &we) || strings.Contains(err.Error(), "llama-server") {
		apiError(w, 500, "model_error", "the model could not process the input", 0)
		return
	}
	apiError(w, 503, "loading", "the model is not answering", 10)
}

// f32b64 encodes float32 values little endian, base64.
func f32b64(v []float32) string {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return base64.StdEncoding.EncodeToString(b)
}

// prepDocImage decodes a document page and scales it to at most 1024 px on its long side as a JPEG.
func prepDocImage(b []byte) ([]byte, error) {
	img, err := decodeImage(b)
	if errors.Is(err, errImageTooLarge) {
		return nil, &tasks.Error{Code: "too_large", Msg: err.Error()}
	}
	if err != nil {
		return nil, errors.New("cannot decode the image (JPEG, PNG or WebP)")
	}
	bw, bh := img.Bounds().Dx(), img.Bounds().Dy()
	const side = 1024
	if bw > side || bh > side {
		w, h := side, bh*side/bw
		if bh > bw {
			w, h = bw*side/bh, side
		}
		dst := image.NewRGBA(image.Rect(0, 0, max(w, 1), max(h, 1)))
		draw.ApproxBiLinear.Scale(dst, dst.Bounds(), img, img.Bounds(), draw.Src, nil)
		img = dst
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 88}); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// Tokens (admin).

func (s *Server) tokenList(w http.ResponseWriter, r *http.Request) {
	l, err := s.tokens.List()
	if err != nil {
		apiError(w, 500, "internal", err.Error(), 0)
		return
	}
	writeJSON(w, map[string]any{"tokens": l})
}

// tokenAdd creates or replaces an app's token. Admin tokens (and the name "admin") are managed with the CLI only, so
// an admin token cannot be used to replace another admin's token, or its own.
func (s *Server) tokenAdd(w http.ResponseWriter, r *http.Request) {
	app, err := store.NormApp(r.PathValue("app"))
	if err != nil {
		apiError(w, 400, "bad_input", err.Error(), 0)
		return
	}
	if app == "admin" || s.tokens.IsAdmin(app) {
		apiError(w, 403, "forbidden", "admin tokens are managed with the compass command, not over the API", 0)
		return
	}
	tok, err := s.tokens.Add(app, false)
	if err != nil {
		apiError(w, 500, "internal", err.Error(), 0)
		return
	}
	writeJSON(w, map[string]string{"app": app, "token": tok})
}

func (s *Server) tokenRevoke(w http.ResponseWriter, r *http.Request) {
	app := strings.ToLower(strings.TrimSpace(r.PathValue("app")))
	if s.tokens.IsAdmin(app) {
		apiError(w, 403, "forbidden", "admin tokens are managed with the compass command, not over the API", 0)
		return
	}
	ok, err := s.tokens.Revoke(app)
	if err != nil || !ok {
		apiError(w, 404, "not_found", "no token for that app", 0)
		return
	}
	writeJSON(w, map[string]bool{"revoked": true})
}
