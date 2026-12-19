package models

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// A download whose body stops arriving is dropped after Store.Stall instead of hanging for ever.
func TestFetchStall(t *testing.T) {
	block := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "1000")
		_, _ = w.Write([]byte("partial"))
		w.(http.Flusher).Flush()
		select {
		case <-block:
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()
	defer close(block)
	dir := t.TempDir()
	s, err := NewStore(dir, nil)
	if err != nil {
		t.Fatal(err)
	}
	s.Stall = 200 * time.Millisecond
	start := time.Now()
	err = s.fetch(context.Background(), File{Name: "m", URL: srv.URL, Size: 1000}, filepath.Join(dir, "m.part"), func(int64, string) {})
	if err == nil || !strings.Contains(err.Error(), "no data") || time.Since(start) > 5*time.Second {
		t.Fatalf("stalled download: %v after %s", err, time.Since(start))
	}
}

// Status shows each model's way in: waiting, downloading with speed and time left, a failure, ready; and where its
// files are (data, a shared read-only folder, or a partial download).
func TestStatus(t *testing.T) {
	dir, shared := t.TempDir(), t.TempDir()
	s, err := NewStore(dir, []string{shared})
	if err != nil {
		t.Fatal(err)
	}
	a := Model{ID: "faces", Title: "A", Files: []File{{Name: "a.onnx", URL: "https://x/a.onnx", Size: 4}}}
	b := Model{ID: "text", Title: "B", Files: []File{{Name: "b.gguf", URL: "https://x/b.gguf", Size: 1000}}}
	c := Model{ID: "vision", Title: "C", Files: []File{{Name: "c.gguf", URL: "https://x/c.gguf", Size: 3}}}
	mustWrite := func(p, v string) {
		if err := os.WriteFile(p, []byte(v), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite(filepath.Join(shared, "a.onnx"), "abcd")
	mustWrite(filepath.Join(dir, "b.gguf.part"), "0123456789")
	all := []Model{a, b, c}
	used := func(m Model) bool { return m.ID != "vision" }
	s.Waiting([]Model{a, b})
	s.SetStage(b, "download", 0.1, false)
	time.Sleep(60 * time.Millisecond)
	s.SetStage(b, "download", 0.4, false)
	st := s.Status(all, used)
	if st[0].State != "waiting" || st[0].Location != "shared" || st[0].OnDisk != 4 || st[0].Size != 4 {
		t.Fatalf("shared %+v", st[0])
	}
	tr := st[1].Transfer
	if st[1].State != "download" || tr == nil || tr.Bytes != 400 || tr.Total != 1000 || tr.Speed <= 0 || tr.ETA <= 0 || st[1].OnDisk != 10 || st[1].Location != "" {
		t.Fatalf("downloading %+v %+v", st[1], tr)
	}
	if st[2].State != "off" {
		t.Fatalf("unused %+v", st[2])
	}
	s.Failed(b, errors.New("GET b.gguf: 503 Service Unavailable"))
	st = s.Status(all, used)
	if st[1].State != "failed" || st[1].Attempts != 1 || !strings.Contains(st[1].Error, "503") || st[1].ErrorAt == nil || st[1].Transfer != nil {
		t.Fatalf("failed %+v", st[1])
	}
	if l := s.Loading(); len(l) != 1 || l[0].Name != "text" {
		t.Fatalf("a failed model is still on its way: %+v", l)
	}
	mustWrite(filepath.Join(dir, "b.gguf"), strings.Repeat("x", 1000))
	s.SetStage(b, "", 0, true)
	st = s.Status(all, used)
	if st[1].State != "ready" || st[1].ReadyAt == nil || st[1].Error != "" || st[1].Location != "data" || st[1].OnDisk != 1000 {
		t.Fatalf("ready %+v", st[1])
	}
}
