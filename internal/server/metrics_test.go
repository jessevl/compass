package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"compass/internal/sysinfo"
)

// fakeChat answers chat completions as llama-server streams them: one line, then the usage.
func fakeChat(t *testing.T, s *Server) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		for _, part := range []string{"L: A newsletter ", "about the garden this week."} {
			b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]string{"content": part}}}})
			fmt.Fprintf(w, "data: %s\n\n", b)
		}
		fmt.Fprint(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":9}}\n\ndata: [DONE]\n\n")
	}))
	t.Cleanup(srv.Close)
	s.chat.URL = srv.URL
	s.chatChild.SetReady(true)
}

func fakeEmbed(t *testing.T, s *Server) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var in struct{ Input []string }
		_ = json.NewDecoder(r.Body).Decode(&in)
		var data []map[string]any
		for i := range in.Input {
			data = append(data, map[string]any{"index": i, "embedding": []float32{1, 0}})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
	}))
	t.Cleanup(srv.Close)
	s.embed.URL = srv.URL
	s.embedChild.SetReady(true)
}

func doPrio(h http.Handler, path, token, prio, body string) *httptest.ResponseRecorder {
	r := httptest.NewRequest("POST", path, strings.NewReader(body))
	r.Header.Set("Authorization", "Bearer "+token)
	r.Header.Set("Content-Type", "application/json")
	r.Header.Set("X-Priority", prio)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	return w
}

type metricsBody struct {
	Version    string
	Device     string
	CPUs       int
	BucketsMs  []float64 `json:"buckets_ms"`
	Components []struct {
		Name    string
		Running bool
		PID     int `json:"pid"`
		RSS     int64
		Weights int64
		Working int64
		VRAM    *int64
	}
	GPU struct {
		Present   bool
		Devices   []sysinfo.GPUDevice
		Processes []struct{ Component string }
		Error     string
	}
	Functions  map[string]view
	Apps       map[string]view
	Priorities map[string]view
	Queues     map[string]struct{ Slots, Busy, Now, Later int }
	Models     []struct {
		ID, State, Component, Location string
		Size                           int64
		OnDisk                         int64 `json:"on_disk"`
	}
	Disk    struct{ Size, Free, Tokens, Models int64 }
	Memory  map[string]any
	Windows map[string]struct{ Functions map[string]view }
}

type view struct {
	Requests, OK, Errors, Cancelled, Rejected, Cached, Items uint64
	TokensIn                                                 uint64  `json:"tokens_in"`
	TokensOut                                                uint64  `json:"tokens_out"`
	TokensPerS                                               float64 `json:"tokens_per_s"`
	Latency                                                  struct {
		Count   uint64
		P50     float64 `json:"p50_ms"`
		Buckets []uint64
	}
	FirstOutput struct{ Count uint64 } `json:"first_output"`
	Wait        struct{ Count uint64 } `json:"queue_wait"`
}

func readMetrics(t *testing.T, h http.Handler, admin, query string) metricsBody {
	t.Helper()
	w := do(h, "GET", "/v1/metrics"+query, admin, "")
	if w.Code != 200 {
		t.Fatalf("metrics %d %s", w.Code, w.Body)
	}
	var m metricsBody
	if err := json.Unmarshal(w.Body.Bytes(), &m); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestMetricsCountTheWork(t *testing.T) {
	s, h, app, admin := testServer(t)
	fakeChat(t, s)
	fakeEmbed(t, s)
	fakeVoice(t, s, 4800, nil)
	s.gpu = &sysinfo.GPUReader{Run: func(context.Context, string, ...string) ([]byte, error) { return nil, sysinfo.ErrNoGPU }}

	if w := do(h, "GET", "/v1/metrics", app, ""); w.Code != 401 {
		t.Fatalf("an app token read the metrics: %d", w.Code)
	}
	mail := `{"input":{"subject":"Garden news","from":"club","text":"All about the garden this week, the roses and the pond."}}`
	if w := doPrio(h, "/v1/text/mail_line", app, "later", mail); w.Code != 200 {
		t.Fatalf("text %d %s", w.Code, w.Body)
	}
	if w := doPrio(h, "/v1/text/mail_line", app, "later", mail); w.Code != 200 || !strings.Contains(w.Body.String(), `"cached":true`) {
		t.Fatalf("cached text %d %s", w.Code, w.Body)
	}
	stream := strings.Replace(mail, `{"input"`, `{"stream":true,"cache":false,"input"`, 1)
	if w := doPrio(h, "/v1/text/mail_line", admin, "now", stream); w.Code != 200 || !strings.Contains(w.Body.String(), "event: delta") {
		t.Fatalf("stream %d %s", w.Code, w.Body)
	}
	if w := doPrio(h, "/v1/text/nope", app, "later", mail); w.Code != 404 {
		t.Fatal("unknown task")
	}
	if w := doPrio(h, "/v1/embed", app, "later", `{"space":"text","texts":["a","b","c"]}`); w.Code != 200 {
		t.Fatalf("embed %d %s", w.Code, w.Body)
	}
	// The fake worker speaks only: picture search fails as a model error.
	if w := doPrio(h, "/v1/embed", app, "later", `{"space":"image","texts":["a dog"]}`); w.Code != 500 {
		t.Fatalf("image space %d %s", w.Code, w.Body)
	}
	if w := doPrio(h, "/v1/faces", app, "now", "x"); w.Code != 503 {
		t.Fatalf("faces while loading %d", w.Code)
	}
	if w := doPrio(h, "/v1/speak", app, "now", `{"text":"One sentence here. And a second one."}`); w.Code != 200 {
		t.Fatalf("speak %d %s", w.Code, w.Body)
	}
	if w := doPrio(h, "/v1/embed", app, "later", `{"space":"text"}`); w.Code != 400 {
		t.Fatalf("bad embed %d", w.Code)
	}

	m := readMetrics(t, h, admin, "?windows=1h,24h")
	if m.Version != "test" || m.CPUs < 1 || len(m.BucketsMs) != 15 {
		t.Fatalf("header %+v", m)
	}
	f := m.Functions["text/mail_line"]
	if f.Requests != 3 || f.OK != 3 || f.Cached != 1 || f.TokensIn != 240 || f.TokensOut != 18 || f.TokensPerS <= 0 ||
		f.FirstOutput.Count != 1 || f.Wait.Count != 2 || f.Latency.Count != 3 || len(f.Latency.Buckets) != 16 {
		t.Fatalf("text %+v", f)
	}
	if _, ok := m.Functions["text/nope"]; ok {
		t.Fatal("an unknown task was counted")
	}
	if e := m.Functions["embed/text"]; e.Requests != 2 || e.Items != 3 || e.OK != 1 || e.Errors != 1 {
		t.Fatalf("embed %+v", e)
	}
	if e := m.Functions["embed/image"]; e.Requests != 1 || e.Errors != 1 {
		t.Fatalf("image %+v (%v)", e, m.Functions)
	}
	if f := m.Functions["faces"]; f.Rejected != 1 {
		t.Fatalf("faces %+v", f)
	}
	if sp := m.Functions["speak"]; sp.OK != 1 || sp.Items != 2 || sp.FirstOutput.Count != 1 {
		t.Fatalf("speak %+v", sp)
	}
	if m.Apps["drift"].Requests != 7 || m.Apps["admin"].Requests != 1 || m.Priorities["now"].Requests != 3 || m.Priorities["later"].Requests != 5 {
		t.Fatalf("apps %+v priorities %+v", m.Apps, m.Priorities)
	}
	if m.Windows["24h"].Functions["text/mail_line"].Requests != 3 || m.Windows["1h"].Functions["speak"].Requests != 1 {
		t.Fatalf("windows %+v", m.Windows)
	}
	if len(m.Components) != 4 || m.Components[0].Name != "gateway" || !m.Components[0].Running || m.Components[0].RSS <= 0 || m.Components[1].Running {
		t.Fatalf("components %+v", m.Components)
	}
	if m.GPU.Present || m.GPU.Error != "" || m.Queues["chat"].Slots != 2 {
		t.Fatalf("gpu %+v queues %+v", m.GPU, m.Queues)
	}
	if len(m.Models) != 6 || m.Models[0].ID != "faces" || m.Models[0].State != "waiting" || m.Models[0].Component != "gateway" || m.Models[0].Size == 0 {
		t.Fatalf("models %+v", m.Models)
	}
	if m.Disk.Size <= 0 || m.Disk.Tokens <= 0 {
		t.Fatalf("disk %+v", m.Disk)
	}
	if w := do(h, "GET", "/v1/metrics?windows=2h", admin, ""); w.Code != 400 {
		t.Fatalf("bad window %d", w.Code)
	}

	// Usage: an app sees its own; another app's only with an admin token.
	var u struct {
		App     string
		Windows map[string]struct {
			Total     view
			Functions map[string]view
		}
	}
	w := do(h, "GET", "/v1/usage", app, "")
	if err := json.Unmarshal(w.Body.Bytes(), &u); err != nil || w.Code != 200 || u.App != "drift" || u.Windows["24h"].Total.Requests != 7 ||
		u.Windows["7d"].Functions["text/mail_line"].Requests != 2 {
		t.Fatalf("usage %d %s", w.Code, w.Body)
	}
	if w := do(h, "GET", "/v1/usage?app=admin", app, ""); w.Code != 403 {
		t.Fatalf("an app read another's usage: %d", w.Code)
	}
	if w := do(h, "GET", "/v1/usage?app=drift", admin, ""); w.Code != 200 || !strings.Contains(w.Body.String(), `"app":"drift"`) {
		t.Fatalf("admin usage %d %s", w.Code, w.Body)
	}
	if w := do(h, "GET", "/v1/usage", "", ""); w.Code != 401 {
		t.Fatal("usage without a token")
	}
}

func TestMetricsGPU(t *testing.T) {
	s, h, _, admin := testServer(t)
	s.gpu = &sysinfo.GPUReader{Run: func(_ context.Context, _ string, args ...string) ([]byte, error) {
		if strings.HasPrefix(args[0], "--query-gpu") {
			return []byte("0, GPU-1, NVIDIA RTX A2000 12GB, 550.54.14, 37, 12, 3120, 12282, 31.45, 70.00, 48, 1560, 6000, 2100, 30, P2\n"), nil
		}
		// Host PIDs, as a container sees them: matched by name.
		return []byte("91234, /app/llama-server, 2900, GPU-1\n91301, /app/llama-server, 300, GPU-1\n91400, /usr/bin/python3, 610, GPU-1\n"), nil
	}}
	m := readMetrics(t, h, admin, "")
	if !m.GPU.Present || len(m.GPU.Devices) != 1 || *m.GPU.Devices[0].Power != 31.45 || len(m.GPU.Processes) != 3 {
		t.Fatalf("gpu %+v", m.GPU)
	}
	vram := map[string]int64{}
	for _, c := range m.Components {
		if c.VRAM != nil {
			vram[c.Name] = *c.VRAM
		}
	}
	if vram["chat"] != 2900<<20 || vram["embed"] != 300<<20 || vram["worker"] != 610<<20 || len(vram) != 3 {
		t.Fatalf("vram per component %v", vram)
	}

	// nvidia-smi that fails says so; no card at all is simply absent.
	s.gpu = &sysinfo.GPUReader{Run: func(context.Context, string, ...string) ([]byte, error) { return nil, fmt.Errorf("exit status 9") }}
	if m := readMetrics(t, h, admin, ""); m.GPU.Present || !strings.Contains(m.GPU.Error, "exit status 9") {
		t.Fatalf("failing nvidia-smi %+v", m.GPU)
	}
}

func TestGPUProcsByPID(t *testing.T) {
	got := gpuProcs([]sysinfo.GPUProcess{{PID: 10, Name: "llama-server", VRAM: 1}, {PID: 11, Name: "llama-server", VRAM: 9}},
		map[int]string{10: "chat", 11: "embed"})
	if got[0].Component != "chat" || got[1].Component != "embed" {
		t.Fatalf("%+v", got)
	}
}
