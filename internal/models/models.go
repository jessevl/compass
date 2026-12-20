// Package models lists every model file Compass runs, pinned by URL and SHA-256, and fetches them into the data
// directory on first start (or finds them in a read-only directory such as a mounted model collection).
package models

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"

	"compass/internal/speech"
)

// File is one pinned file.
type File struct {
	Name   string // name on disk
	URL    string
	SHA256 string
	Size   int64
}

// Model is a set of files that is ready together.
type Model struct {
	ID      string // capability key: text, vision, embed_text, embed_image, voice, voice_nl, faces
	Title   string // the model name apps see
	Licence string
	Files   []File
}

func hf(repo, rev, path string) string {
	return "https://huggingface.co/" + repo + "/resolve/" + rev + "/" + path
}

const (
	qwenRepo   = "unsloth/Qwen3.5-4B-GGUF"
	qwenRev    = "e87f176479d0855a907a41277aca2f8ee7a09523"
	e5Repo     = "TwinSunsLLC/multilingual-e5-small-gguf"
	e5Rev      = "b6cac9615d4ecce28d7f22539b7322d695fc2886"
	siglipRepo = "onnx-community/siglip2-base-patch16-224-ONNX"
	siglipRev  = "dedd1e35000301332db9d8d769b3c0f9d5af72ad"
	zooBase    = "https://github.com/opencv/opencv_zoo/raw/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"
)

// TextQuants are the chat model files Compass knows (COMPASS_TEXT_QUANT picks one).
var TextQuants = map[string]File{
	// IQ4_XS is the default: Q4_K weights are repacked into a second, anonymous copy on AVX2 CPUs (1.3 GB more
	// resident), and the two are equally fast on a CPU.
	"Q4_K_M": {"Qwen3.5-4B-Q4_K_M.gguf", hf(qwenRepo, qwenRev, "Qwen3.5-4B-Q4_K_M.gguf"), "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4", 2740937888},
	"IQ4_XS": {"Qwen3.5-4B-IQ4_XS.gguf", hf(qwenRepo, qwenRev, "Qwen3.5-4B-IQ4_XS.gguf"), "658a9e7e406deb06d0179755e3c14f6a82915a4be4962a2f92a64d948d2e572f", 2477053088},
}

// Manifest is the full list, smallest first so the light features are ready soonest.
func Manifest(quant string) []Model {
	text, ok := TextQuants[quant]
	if !ok {
		text = TextQuants["IQ4_XS"]
	}
	list := []Model{
		{ID: "faces", Title: "YuNet-2023mar+SFace-2021dec", Licence: "MIT (YuNet), Apache-2.0 (SFace)", Files: []File{
			{"face_detection_yunet_2023mar.onnx", zooBase + "face_detection_yunet/face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", 232589},
			{"face_recognition_sface_2021dec.onnx", zooBase + "face_recognition_sface/face_recognition_sface_2021dec.onnx", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79", 38696353},
		}},
		{ID: "embed_text", Title: "multilingual-e5-small", Licence: "MIT", Files: []File{
			{"multilingual-e5-small-q8_0.gguf", hf(e5Repo, e5Rev, "multilingual-e5-small-q8_0.gguf"), "e011debc1208e31bf7b6aebee2d9fc8bd2ca11694a77ed66ac9d0c9d0a877c93", 132439008},
		}},
		{ID: "embed_image", Title: "siglip2-base", Licence: "Apache-2.0", Files: []File{
			{"siglip2-base-patch16-224-vision.onnx", hf(siglipRepo, siglipRev, "onnx/vision_model.onnx"), "c0573e3f4140c3a7c4e9cc5912bd6b26a033b46a6a8e8af26cbea262b163bcad", 371807752},
			{"siglip2-base-patch16-224-text-fp16.onnx", hf(siglipRepo, siglipRev, "onnx/text_model_fp16.onnx"), "711da56ada0a4aa11c7dd3320df741081a3cae4f0ae1b5e5c6d5b294738d0eb0", 564862230},
			{"siglip2-tokenizer.json", hf(siglipRepo, siglipRev, "tokenizer.json"), "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322", 34363039},
		}},
		{ID: "text", Title: "Qwen3.5-4B", Licence: "Apache-2.0", Files: []File{text}},
		{ID: "vision", Title: "Qwen3.5-4B-mmproj", Licence: "Apache-2.0", Files: []File{
			{"Qwen3.5-4B-mmproj-F16.gguf", hf(qwenRepo, qwenRev, "mmproj-F16.gguf"), "cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864", 672423616},
		}},
	}
	// The voices go before the writing model, the largest by far.
	at := slices.IndexFunc(list, func(m Model) bool { return m.ID == "text" })
	return slices.Insert(list, at, voices()...)
}

func voices() []Model {
	var out []Model
	for _, l := range speech.Languages {
		m := Model{ID: l.ModelID, Title: speech.Title, Licence: "CC-BY-4.0"}
		for _, f := range l.Files() {
			m.Files = append(m.Files, File{f.Name, f.URL, f.SHA256, f.Size})
		}
		out = append(out, m)
	}
	return out
}

// Progress is one model still on its way.
type Progress struct {
	Name     string  `json:"name"`
	Model    string  `json:"model"`
	Stage    string  `json:"stage"` // download, verify, load
	Progress float64 `json:"progress"`
}

// Store finds and downloads files.
type Store struct {
	Dir      string   // writable: /data/models
	Extra    []string // read-only directories searched first, by file name
	Client   *http.Client
	Stall    time.Duration // a download that receives nothing for this long is dropped and tried again
	mu       sync.Mutex
	verified map[string]string // path -> "size:mtime" already checked
	progress map[string]*Progress
	track    map[string]*track // per model: where it is, for the metrics
}

// track is what the metrics show of one model on its way: the stage, bytes and speed, the last failure.
type track struct {
	stage    string
	total    int64
	bytes    int64
	at       time.Time
	speed    float64 // bytes per second, smoothed
	err      string
	errAt    time.Time
	attempts int
	ready    time.Time
}

// NewStore opens the model directory.
func NewStore(dir string, extra []string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	s := &Store{Dir: dir, Extra: extra, Client: downloadClient(), Stall: 2 * time.Minute, verified: map[string]string{}, progress: map[string]*Progress{}, track: map[string]*track{}}
	if b, err := os.ReadFile(filepath.Join(dir, "verified.json")); err == nil {
		_ = json.Unmarshal(b, &s.verified)
	}
	return s, nil
}

// downloadClient bounds each step of a request (connect, TLS, response headers) but not the whole body: a model file
// of gigabytes may take an hour on a slow line. A body that stops arriving is caught by Store.Stall.
func downloadClient() *http.Client {
	return &http.Client{Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           (&net.Dialer{Timeout: 30 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		TLSHandshakeTimeout:   30 * time.Second,
		ResponseHeaderTimeout: time.Minute,
		IdleConnTimeout:       90 * time.Second,
		ForceAttemptHTTP2:     true,
	}}
}

// SetStage records a model's stage for capabilities.loading; done removes it.
func (s *Store) SetStage(m Model, stage string, p float64, done bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	t := s.trackOf(m)
	now := time.Now()
	if done {
		delete(s.progress, m.ID)
		t.stage, t.ready, t.speed, t.err = "ready", now, 0, ""
		return
	}
	s.progress[m.ID] = &Progress{Name: m.ID, Model: m.Title, Stage: stage, Progress: p}
	bytes := int64(p * float64(t.total))
	if stage == t.stage && !t.at.IsZero() {
		if dt := now.Sub(t.at).Seconds(); dt > 0.05 && bytes >= t.bytes {
			inst := float64(bytes-t.bytes) / dt
			if t.speed == 0 {
				t.speed = inst
			} else {
				t.speed = 0.7*t.speed + 0.3*inst
			}
		}
	} else {
		t.speed = 0
	}
	t.stage, t.bytes, t.at = stage, bytes, now
}

// Failed records that a model could not be fetched; it is tried again later.
func (s *Store) Failed(m Model, err error) {
	s.SetStage(m, "download", 0, false)
	s.mu.Lock()
	defer s.mu.Unlock()
	t := s.trackOf(m)
	t.stage, t.err, t.errAt, t.speed = "failed", err.Error(), time.Now(), 0
	t.attempts++
}

// Waiting records the models that will be fetched, before the first starts.
func (s *Store) Waiting(ms []Model) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, m := range ms {
		if t := s.trackOf(m); t.stage == "" {
			t.stage = "waiting"
		}
	}
}

func (s *Store) trackOf(m Model) *track {
	t := s.track[m.ID]
	if t == nil {
		t = &track{}
		for _, f := range m.Files {
			t.total += f.Size
		}
		s.track[m.ID] = t
	}
	return t
}

// Transfer is a model's download or check in progress.
type Transfer struct {
	Stage string  `json:"stage"` // download or verify
	Bytes int64   `json:"bytes"`
	Total int64   `json:"total"`
	Speed float64 `json:"speed"`           // bytes per second, smoothed
	ETA   float64 `json:"eta_s,omitempty"` // seconds left at that speed
}

// Status is one model as the metrics show it.
type Status struct {
	ID    string `json:"id"`
	Title string `json:"title"`
	// State: waiting (not started), download, verify, load, ready, failed (tried again later), off (not used).
	State    string     `json:"state"`
	Size     int64      `json:"size"`     // the pinned files' size
	OnDisk   int64      `json:"on_disk"`  // what is on disk now (a partial download included)
	Location string     `json:"location"` // data (/data/models), shared (a read-only COMPASS_MODEL_DIRS folder) or "" (not there yet)
	Transfer *Transfer  `json:"transfer,omitempty"`
	Error    string     `json:"error,omitempty"`
	ErrorAt  *time.Time `json:"error_at,omitempty"`
	Attempts int        `json:"failed_attempts,omitempty"`
	ReadyAt  *time.Time `json:"ready_at,omitempty"`
}

// Status lists the models in ms with their state and where their files are. Models not in use are "off".
func (s *Store) Status(ms []Model, used func(Model) bool) []Status {
	out := make([]Status, 0, len(ms))
	for _, m := range ms {
		st := Status{ID: m.ID, Title: m.Title, State: "off"}
		for _, f := range m.Files {
			st.Size += f.Size
			n, loc := s.onDisk(f)
			st.OnDisk += n
			if loc != "" && (st.Location == "" || loc == "data") {
				st.Location = loc
			}
		}
		s.mu.Lock()
		if t := s.track[m.ID]; t != nil && used(m) {
			st.State = t.stage
			if t.stage == "download" || t.stage == "verify" {
				tr := &Transfer{Stage: t.stage, Bytes: t.bytes, Total: t.total, Speed: float64(int64(t.speed))}
				if t.speed > 0 {
					tr.ETA = math.Ceil(float64(t.total-t.bytes) / t.speed)
				}
				st.Transfer = tr
			}
			if t.err != "" {
				e := t.errAt
				st.Error, st.ErrorAt, st.Attempts = t.err, &e, t.attempts
			}
			if !t.ready.IsZero() {
				r := t.ready
				st.ReadyAt = &r
			}
		} else if used(m) {
			st.State = "waiting"
		}
		s.mu.Unlock()
		out = append(out, st)
	}
	return out
}

// onDisk is how much of a file is there (a partial download counts) and where: data or shared.
func (s *Store) onDisk(f File) (int64, string) {
	if st, err := os.Stat(filepath.Join(s.Dir, f.Name)); err == nil {
		return st.Size(), "data"
	}
	for _, d := range s.Extra {
		for _, p := range []string{filepath.Join(d, f.Name), filepath.Join(d, filepath.Base(f.URL))} {
			if st, err := os.Stat(p); err == nil && st.Size() == f.Size {
				return st.Size(), "shared"
			}
		}
	}
	if st, err := os.Stat(filepath.Join(s.Dir, f.Name+".part")); err == nil {
		return st.Size(), ""
	}
	return 0, ""
}

// Retired are files of models Compass no longer uses.
var Retired = []string{"kokoro-v1.0.onnx", "kokoro-voices-v1.0.bin"}

// RemoveRetired deletes the files of models that are no longer used from the writable folder.
func (s *Store) RemoveRetired() {
	for _, n := range Retired {
		for _, p := range []string{n, n + ".part"} {
			if err := os.Remove(filepath.Join(s.Dir, p)); err == nil {
				slog.Info("removed a model that is no longer used", "file", p)
			}
		}
	}
}

// Loading lists the models still on their way.
func (s *Store) Loading() []Progress {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := []Progress{}
	for _, id := range []string{"faces", "embed_text", "embed_image", "voice", "voice_nl", "text", "vision"} {
		if p, ok := s.progress[id]; ok {
			out = append(out, *p)
		}
	}
	return out
}

// Ensure makes every file of a model present and checked, and returns their paths by file name.
func (s *Store) Ensure(ctx context.Context, m Model) (map[string]string, error) {
	var total, done int64
	for _, f := range m.Files {
		total += f.Size
	}
	paths := map[string]string{}
	for _, f := range m.Files {
		p, err := s.ensureFile(ctx, m, f, func(n int64, stage string) {
			s.SetStage(m, stage, float64(done+n)/float64(max(total, 1)), false)
		})
		if err != nil {
			return nil, fmt.Errorf("%s: %w", f.Name, err)
		}
		done += f.Size
		paths[f.Name] = p
	}
	return paths, nil
}

func (s *Store) ensureFile(ctx context.Context, m Model, f File, report func(int64, string)) (string, error) {
	cands := []string{filepath.Join(s.Dir, f.Name)}
	for _, d := range s.Extra {
		cands = append(cands, filepath.Join(d, f.Name), filepath.Join(d, filepath.Base(f.URL)))
	}
	for _, p := range cands {
		st, err := os.Stat(p)
		if err != nil || st.Size() != f.Size {
			continue
		}
		stamp := fmt.Sprintf("%d:%d:%s", st.Size(), st.ModTime().Unix(), f.SHA256)
		s.mu.Lock()
		ok := s.verified[p] == stamp
		s.mu.Unlock()
		if ok {
			return p, nil
		}
		sum, err := hashFile(ctx, p, func(n int64) { report(n, "verify") })
		if err != nil {
			return "", err
		}
		if sum == f.SHA256 {
			s.markVerified(p, stamp)
			return p, nil
		}
		slog.Warn("model file has the wrong checksum", "file", p)
	}
	return s.download(ctx, f, report)
}

func (s *Store) markVerified(p, stamp string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.verified[p] = stamp
	b, _ := json.MarshalIndent(s.verified, "", " ")
	_ = os.WriteFile(filepath.Join(s.Dir, "verified.json"), b, 0o644)
}

func hashFile(ctx context.Context, p string, report func(int64)) (string, error) {
	fh, err := os.Open(p)
	if err != nil {
		return "", err
	}
	defer fh.Close()
	h := sha256.New()
	buf := make([]byte, 1<<20)
	var n int64
	for {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		k, err := fh.Read(buf)
		h.Write(buf[:k])
		n += int64(k)
		if n%(64<<20) < int64(k) {
			report(n)
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return "", err
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// download fetches a file (resuming a partial one), checks its digest and moves it into place.
func (s *Store) download(ctx context.Context, f File, report func(int64, string)) (string, error) {
	dst := filepath.Join(s.Dir, f.Name)
	part := dst + ".part"
	var lastErr error
	for attempt := 0; attempt < 5; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(time.Duration(attempt*attempt) * 5 * time.Second):
			}
		}
		lastErr = s.fetch(ctx, f, part, report)
		if lastErr == nil {
			break
		}
		slog.Warn("model download failed", "file", f.Name, "err", lastErr)
	}
	if lastErr != nil {
		return "", lastErr
	}
	sum, err := hashFile(ctx, part, func(n int64) { report(n, "verify") })
	if err != nil {
		return "", err
	}
	if sum != f.SHA256 {
		_ = os.Remove(part)
		return "", fmt.Errorf("checksum mismatch (got %s)", sum)
	}
	if err := os.Rename(part, dst); err != nil {
		return "", err
	}
	st, _ := os.Stat(dst)
	s.markVerified(dst, fmt.Sprintf("%d:%d:%s", st.Size(), st.ModTime().Unix(), f.SHA256))
	slog.Info("model downloaded", "file", f.Name, "bytes", f.Size)
	return dst, nil
}

func (s *Store) fetch(ctx context.Context, f File, part string, report func(int64, string)) error {
	fh, err := os.OpenFile(part, os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	defer fh.Close()
	have, _ := fh.Seek(0, io.SeekEnd)
	if have >= f.Size {
		return nil
	}
	// The request ends when nothing arrives for Stall (the timer is reset by every read below).
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	stall := s.Stall
	if stall <= 0 {
		stall = 2 * time.Minute
	}
	errStalled := fmt.Errorf("no data for %s", stall)
	timer := time.AfterFunc(stall, func() { cancel(errStalled) })
	defer timer.Stop()
	req, err := http.NewRequestWithContext(ctx, "GET", f.URL, nil)
	if err != nil {
		return err
	}
	if have > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
	}
	resp, err := s.Client.Do(req)
	if err != nil {
		if c := context.Cause(ctx); c != nil {
			return c
		}
		return err
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusPartialContent:
	case http.StatusOK:
		if have > 0 {
			if err := fh.Truncate(0); err != nil {
				return err
			}
			if _, err := fh.Seek(0, io.SeekStart); err != nil {
				return err
			}
			have = 0
		}
	default:
		return fmt.Errorf("GET %s: %s", f.URL, resp.Status)
	}
	buf := make([]byte, 1<<20)
	n := have
	last := time.Now()
	for {
		k, rerr := resp.Body.Read(buf)
		timer.Reset(stall)
		if k > 0 {
			if _, err := fh.Write(buf[:k]); err != nil {
				return err
			}
			n += int64(k)
			if time.Since(last) > 500*time.Millisecond {
				report(n, "download")
				last = time.Now()
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			if c := context.Cause(ctx); c != nil {
				return c
			}
			return rerr
		}
	}
	if n != f.Size {
		return errors.New("short download")
	}
	return nil
}
