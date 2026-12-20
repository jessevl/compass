package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"image"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"compass/internal/models"
	"compass/internal/tasks"
)

// fakeVoice stands in for both voice programs (fail decides, per /tts call, whether it fails) and puts a fake opusenc
// (cat) on PATH.
func fakeVoice(t *testing.T, s *Server, pcmBytes int, fail func(n int64) bool) {
	t.Helper()
	bin := t.TempDir()
	if err := os.WriteFile(filepath.Join(bin, "opusenc"), []byte("#!/bin/sh\nexec cat\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+":"+os.Getenv("PATH"))
	var calls atomic.Int64
	program := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			return
		}
		_, _ = io.Copy(io.Discard, r.Body)
		n := calls.Add(1)
		if fail != nil && fail(n) {
			http.Error(w, `{"error":"RuntimeError"}`, 500)
			return
		}
		_, _ = w.Write(append(wavHeader(24000), make([]byte, pcmBytes)...))
	}))
	t.Cleanup(program.Close)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	for _, v := range s.voices {
		v.url, v.proc.Health, v.proc.Path, v.proc.Args = program.URL, program.URL+"/health", "sleep", []string{"60"}
		v.proc.Open(ctx)
	}
}

// brokenWorker is an ONNX worker that runs and fails every call.
func brokenWorker(t *testing.T, s *Server) {
	t.Helper()
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { http.Error(w, "no", 500) }))
	t.Cleanup(worker.Close)
	s.worker.url = worker.URL
	s.workerChild.SetReady(true)
}

func wavHeader(rate uint32) []byte {
	b := append([]byte("RIFF\xff\xff\xff\xffWAVEfmt "), 16, 0, 0, 0, 1, 0, 1, 0)
	b = binary.LittleEndian.AppendUint32(b, rate)
	b = binary.LittleEndian.AppendUint32(b, rate*2)
	b = append(b, 2, 0, 16, 0)
	return append(b, "data\xff\xff\xff\xff"...)
}

func story(sentences int) string {
	var b strings.Builder
	for i := 0; i < sentences; i++ {
		fmt.Fprintf(&b, "This is the sentence number %d of a long story that we read aloud. ", i+1)
	}
	return b.String()
}

func waitGateFree(t *testing.T, s *Server) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for s.gate.Active() {
		if time.Now().After(deadline) {
			t.Fatal("the now gate is still held after the client went away")
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func audioFiles(t *testing.T, s *Server) []string {
	t.Helper()
	var out []string
	ents, _ := os.ReadDir(s.audio.Dir)
	for _, e := range ents {
		if ext := filepath.Ext(e.Name()); ext == ".ogg" || ext == ".mp3" || ext == ".tmp" {
			out = append(out, e.Name())
		}
	}
	return out
}

func speakReq(t *testing.T, url, token, text string) *http.Response {
	t.Helper()
	b, _ := json.Marshal(map[string]string{"text": text})
	req, _ := http.NewRequest("POST", url+"/v1/speak", bytes.NewReader(b))
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("X-Priority", "now")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// A client that goes away during streamed speech must not leave the handler blocked (and the now gate held).
func TestSpeakClientGoneReleasesGate(t *testing.T) {
	s, h, app, _ := testServer(t)
	fakeVoice(t, s, 16<<20, nil) // 16 MiB a sentence: far more than the pipes and sockets hold
	srv := httptest.NewServer(h)
	defer srv.Close()
	resp := speakReq(t, srv.URL, app, story(30))
	if resp.StatusCode != 200 {
		t.Fatalf("speak %d", resp.StatusCode)
	}
	if _, err := io.ReadFull(resp.Body, make([]byte, 1000)); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	srv.CloseClientConnections()
	waitGateFree(t, s)
	if f := audioFiles(t, s); len(f) != 0 {
		t.Fatalf("partial audio kept: %v", f)
	}
}

// Speech that fails after the audio has started must end as a broken response, not a clean but short one, and
// must not be cached.
func TestSpeakFailureMidStreamAborts(t *testing.T) {
	s, h, app, _ := testServer(t)
	fakeVoice(t, s, 4800, func(n int64) bool { return n == 3 })
	srv := httptest.NewServer(h)
	defer srv.Close()
	resp := speakReq(t, srv.URL, app, story(6))
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("speak %d", resp.StatusCode)
	}
	if _, err := io.ReadAll(resp.Body); err == nil {
		t.Fatal("a speech that failed half-way ended as a clean response")
	}
	waitGateFree(t, s)
	if f := audioFiles(t, s); len(f) != 0 {
		t.Fatalf("partial audio cached: %v", f)
	}
	// The same text again, with a worker that does not fail, is spoken in full and cached.
	fakeVoice(t, s, 4800, nil)
	resp2 := speakReq(t, srv.URL, app, story(6))
	defer resp2.Body.Close()
	b, err := io.ReadAll(resp2.Body)
	if err != nil || len(b) < 6*4800 {
		t.Fatalf("full speech: %d bytes, %v", len(b), err)
	}
	if f := audioFiles(t, s); len(f) != 1 {
		t.Fatalf("finished audio not cached: %v", f)
	}
}

// bigPNG is a valid PNG header claiming w x h pixels (no pixel data: only DecodeConfig can read it).
func bigPNG(w, h uint32) []byte {
	var buf bytes.Buffer
	_ = png.Encode(&buf, image.NewGray(image.Rect(0, 0, 1, 1)))
	b := buf.Bytes()
	// IHDR data starts at 16: width, height; its CRC covers "IHDR" and the 13 data bytes.
	binary.BigEndian.PutUint32(b[16:], w)
	binary.BigEndian.PutUint32(b[20:], h)
	binary.BigEndian.PutUint32(b[29:], crc32.ChecksumIEEE(b[12:29]))
	return b
}

func TestImagesTooLarge(t *testing.T) {
	big := bigPNG(5000, 5000)
	if _, err := decodeImage(big); !errors.Is(err, errImageTooLarge) {
		t.Fatalf("decodeImage: %v", err)
	}
	_, err := prepDocImage(big)
	var te *tasks.Error
	if !errors.As(err, &te) || te.Code != "too_large" {
		t.Fatalf("prepDocImage: %v", err)
	}
	var small bytes.Buffer
	_ = png.Encode(&small, image.NewGray(image.Rect(0, 0, 40, 30)))
	if img, err := decodeImage(small.Bytes()); err != nil || img.Bounds().Dx() != 40 {
		t.Fatalf("small image: %v", err)
	}
	s, h, app, _ := testServer(t)
	s.workerChild.SetReady(true)
	r := httptest.NewRequest("POST", "/v1/embed", bytes.NewReader(big))
	r.Header.Set("Authorization", "Bearer "+app)
	r.Header.Set("Content-Type", "image/png")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	if w.Code != 413 || errCode(w) != "too_large" {
		t.Fatalf("embed big image: %d %s", w.Code, w.Body)
	}
}

func TestBodyTooLarge(t *testing.T) {
	_, h, app, _ := testServer(t)
	huge := `{"text": "` + strings.Repeat("a", 9<<20) + `"}`
	for _, p := range []string{"/v1/embed", "/v1/speak", "/v1/text/summary"} {
		if w := do(h, "POST", p, app, huge); w.Code != 413 || errCode(w) != "too_large" {
			t.Fatalf("%s: %d %s", p, w.Code, w.Body)
		}
	}
}

// A model that fails after the input was checked is a 5xx, not the caller's 400.
func TestEmbedWorkerErrorIs5xx(t *testing.T) {
	s, h, app, _ := testServer(t)
	brokenWorker(t, s)
	if w := do(h, "POST", "/v1/embed", app, `{"space":"image","texts":["a dog"]}`); w.Code != 500 || errCode(w) != "model_error" {
		t.Fatalf("worker error: %d %s", w.Code, w.Body)
	}
	s.worker.url = "http://127.0.0.1:1" // nothing listens
	if w := do(h, "POST", "/v1/embed", app, `{"space":"image","texts":["a dog"]}`); w.Code != 503 || errCode(w) != "loading" {
		t.Fatalf("worker down: %d %s", w.Code, w.Body)
	}
}

func TestAdminTokensProtected(t *testing.T) {
	s, h, _, admin := testServer(t)
	if _, err := s.tokens.Add("ops", true); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"admin", "ADMIN", "ops", "Ops"} {
		if w := do(h, "POST", "/v1/tokens/"+name, admin, ""); w.Code != 403 {
			t.Fatalf("POST %s: %d %s", name, w.Code, w.Body)
		}
		if w := do(h, "DELETE", "/v1/tokens/"+name, admin, ""); w.Code != 403 {
			t.Fatalf("DELETE %s: %d", name, w.Code)
		}
	}
	if w := do(h, "GET", "/v1/tokens", admin, ""); w.Code != 200 {
		t.Fatalf("the admin token stopped working: %d", w.Code)
	}
	w := do(h, "POST", "/v1/tokens/Harbour", admin, "")
	var out struct{ App, Token string }
	_ = json.Unmarshal(w.Body.Bytes(), &out)
	if w.Code != 200 || out.App != "harbour" {
		t.Fatalf("add Harbour: %d %s", w.Code, w.Body)
	}
	if w := do(h, "POST", "/v1/tokens/bad%20name", admin, ""); w.Code != 400 {
		t.Fatalf("bad name: %d", w.Code)
	}
	if w := do(h, "DELETE", "/v1/tokens/HARBOUR", admin, ""); w.Code != 200 {
		t.Fatalf("revoke HARBOUR: %d", w.Code)
	}
}

// One model that cannot be fetched does not hold up the others, and is tried again.
func TestEnsureAllIndependent(t *testing.T) {
	list := []models.Model{{ID: "faces"}, {ID: "embed_text"}, {ID: "text"}}
	tries := map[string]int{}
	var order []string
	ensure := func(_ context.Context, m models.Model) (map[string]string, error) {
		tries[m.ID]++
		if m.ID == "faces" && tries[m.ID] < 3 {
			return nil, errors.New("offline")
		}
		return map[string]string{}, nil
	}
	ensureAll(context.Background(), list, ensure, func(models.Model, error) {},
		func(m models.Model, _ map[string]string) { order = append(order, m.ID) },
		func(int) time.Duration { return time.Millisecond })
	if strings.Join(order, ",") != "embed_text,text,faces" || tries["faces"] != 3 || tries["text"] != 1 {
		t.Fatalf("order %v tries %v", order, tries)
	}
}

func TestHealthReady(t *testing.T) {
	_, h, _, _ := testServer(t)
	w := do(h, "GET", "/v1/health", "", "")
	var hl struct {
		Status string
		Ready  *bool
	}
	_ = json.Unmarshal(w.Body.Bytes(), &hl)
	if hl.Status != "loading" || hl.Ready == nil || *hl.Ready {
		t.Fatalf("health while loading: %s", w.Body)
	}
}
