package server

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	"compass/internal/child"
	"compass/internal/lang"
	"compass/internal/models"
	"compass/internal/queue"
	"compass/internal/stats"
	"compass/internal/sysinfo"
)

// Metrics (docs/api.md, "Metrics and usage"): GET /v1/metrics (admin) and GET /v1/usage (an app's own). Everything is
// read when asked: counters and histograms kept in memory (internal/stats), /proc and cgroup files, nvidia-smi at most
// every 5 s, folder sizes at most every 30 s. No input is ever kept.

const callKey ctxKey = 1

// callOf is the measured call of a request, nil when the request is not measured.
func callOf(ctx context.Context) *stats.Call {
	c, _ := ctx.Value(callKey).(*stats.Call)
	return c
}

func prioOf(r *http.Request) string {
	if isNow(r) {
		return "now"
	}
	return "later"
}

// measured counts a model request under the function fn names ("" leaves it uncounted: an unknown task).
func (s *Server) measured(fn func(*http.Request) string, h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		name := fn(r)
		if name == "" {
			h(w, r)
			return
		}
		call := s.stats.Begin(name, appOf(r.Context()), prioOf(r))
		sw, ok := w.(*logWriter)
		if !ok {
			sw = &logWriter{ResponseWriter: w}
		}
		defer func() {
			if p := recover(); p != nil {
				// A stream broken off on purpose (speech that failed after it started) or a crash: an error unless the
				// client had gone.
				if r.Context().Err() != nil {
					call.End(stats.Cancelled)
				} else {
					call.End(stats.Error)
				}
				panic(p)
			}
		}()
		h(sw, r.WithContext(context.WithValue(r.Context(), callKey, call)))
		switch {
		case r.Context().Err() != nil:
			call.End(stats.Cancelled)
		case sw.status == http.StatusServiceUnavailable:
			call.End(stats.Rejected)
		case sw.status == 0 || sw.status < 400:
			call.End(stats.OK)
		default:
			call.End(stats.Error)
		}
	}
}

func fixed(name string) func(*http.Request) string { return func(*http.Request) string { return name } }

// embedFn is text unless the body is an image; the handler names image space once it has read the body.
func embedFn(r *http.Request) string {
	if strings.HasPrefix(r.Header.Get("Content-Type"), "image/") {
		return "embed/image"
	}
	return "embed/text"
}

// component is one of Compass's processes and the models it holds.
type component struct {
	name, role string
	models     []string
	child      *child.Child // nil: the gateway itself
	voice      *voice       // set for a voice, which runs only while it is used
}

func (s *Server) components() []component {
	out := []component{
		{"gateway", "API, queues, cache and faces", []string{"faces"}, nil, nil},
		{"chat", "Text tasks and reading pictures (llama-server)", []string{"text", "vision"}, s.chatChild, nil},
		{"embed", "Text embeddings (llama-server)", []string{"embed_text"}, s.embedChild, nil},
		{"worker", "Picture search (ONNX worker)", []string{"embed_image"}, s.workerChild, nil},
	}
	for _, v := range s.voices {
		name, _ := lang.Name(v.lang.Code)
		out = append(out, component{v.lang.ModelID, name + " voice (Pocket TTS)", []string{v.lang.ModelID}, v.proc.Child, v})
	}
	return out
}

// ComponentView is one process in /v1/metrics.
type ComponentView struct {
	Name     string   `json:"name"`
	Role     string   `json:"role"`
	Models   []string `json:"models"`
	Running  bool     `json:"running"`
	Ready    bool     `json:"ready"`
	Asleep   bool     `json:"asleep,omitempty"` // it starts when it is needed
	UptimeS  int64    `json:"uptime_s"`
	Restarts int      `json:"restarts"`
	sysinfo.Proc
	// Weights is the memory its model files take (their size, as far as the process holds that much); Working is the
	// rest: the context and KV cache, compute buffers and the runtime.
	Weights int64  `json:"weights"`
	Working int64  `json:"working"`
	VRAM    *int64 `json:"vram"` // bytes on the card, when the driver names the process
}

type diskView struct {
	Path         string `json:"path"`
	Size         int64  `json:"size"`
	Free         int64  `json:"free"`
	Models       int64  `json:"models"`        // /data/models (partial downloads included)
	ModelsShared int64  `json:"models_shared"` // model files used from read-only COMPASS_MODEL_DIRS folders (not on this volume's count)
	Cache        int64  `json:"cache"`         // the result cache (cache.db)
	Audio        int64  `json:"audio"`         // the audio cache
	Usage        int64  `json:"usage"`         // usage.db
	Tokens       int64  `json:"tokens"`        // the token store (compass.db)
}

// diskCache keeps folder sizes for 30 s: the audio cache may hold thousands of files.
type diskCache struct {
	mu sync.Mutex
	at time.Time
	v  diskView
}

func dbSize(path string) int64 { return sysinfo.FileSize(path, path+"-wal", path+"-shm") }

func (s *Server) disk(ms []models.Status) diskView {
	s.diskInfo.mu.Lock()
	defer s.diskInfo.mu.Unlock()
	if time.Since(s.diskInfo.at) < 30*time.Second {
		return s.diskInfo.v
	}
	d := diskView{Path: s.cfg.Data}
	d.Size, d.Free, _ = sysinfo.Volume(s.cfg.Data)
	d.Models, _ = sysinfo.DirSize(filepath.Join(s.cfg.Data, "models"))
	for _, m := range ms {
		if m.Location == "shared" {
			d.ModelsShared += m.OnDisk
		}
	}
	d.Cache = dbSize(filepath.Join(s.cfg.Data, "cache", "cache.db"))
	d.Audio, _ = sysinfo.DirSize(filepath.Join(s.cfg.Data, "cache", "audio"))
	d.Usage = dbSize(filepath.Join(s.cfg.Data, "cache", "usage.db"))
	d.Tokens = dbSize(s.cfg.TokensDB())
	s.diskInfo.at, s.diskInfo.v = time.Now(), d
	return d
}

// modelList is the manifest this Compass runs, and whether each model is in use.
func (s *Server) modelList() ([]models.Model, func(models.Model) bool) {
	return models.Manifest(s.cfg.TextQuant), func(m models.Model) bool { return m.ID != "vision" || s.cfg.Vision }
}

type gpuView struct {
	Present   bool                `json:"present"`
	Devices   []sysinfo.GPUDevice `json:"devices"`
	Processes []gpuProc           `json:"processes"`
	Error     string              `json:"error,omitempty"`
}

type gpuProc struct {
	sysinfo.GPUProcess
	Component string `json:"component,omitempty"`
}

// gpuProcs names the component of each process on the card: by PID when the driver gives Compass's own PIDs, else
// by name (python is the worker; of two llama-servers the larger is the chat model), since a container usually sees
// the host's PIDs from nvidia-smi.
func gpuProcs(ps []sysinfo.GPUProcess, pids map[int]string) []gpuProc {
	out := make([]gpuProc, len(ps))
	byPID := false
	for i, p := range ps {
		out[i] = gpuProc{GPUProcess: p, Component: pids[p.PID]}
		byPID = byPID || out[i].Component != ""
	}
	if byPID {
		return out
	}
	var llamas []int
	for i, p := range out {
		base := filepath.Base(p.Name)
		switch {
		case strings.HasPrefix(base, "python"):
			out[i].Component = "worker"
		case strings.HasPrefix(base, "llama-server"):
			llamas = append(llamas, i)
		}
	}
	slices.SortFunc(llamas, func(a, b int) int { return int(out[b].VRAM - out[a].VRAM) })
	for k, i := range llamas {
		if k < 2 {
			out[i].Component = []string{"chat", "embed"}[k]
		}
	}
	return out
}

func (s *Server) gpuInfo(ctx context.Context, pids map[int]string) gpuView {
	g, err := s.gpu.Read(ctx)
	v := gpuView{Devices: []sysinfo.GPUDevice{}, Processes: []gpuProc{}}
	switch {
	case errors.Is(err, sysinfo.ErrNoGPU):
	case err != nil:
		v.Error = "nvidia-smi did not answer: " + err.Error()
	default:
		v.Present = len(g.Devices) > 0
		v.Devices = g.Devices
		v.Processes = gpuProcs(g.Processes, pids)
	}
	return v
}

// MetricsView is GET /v1/metrics.
type MetricsView struct {
	Version    string                 `json:"version"`
	Time       time.Time              `json:"time"`
	Started    time.Time              `json:"started"`
	UptimeS    int64                  `json:"uptime_s"`
	Device     string                 `json:"device"`
	DeviceNote string                 `json:"device_note,omitempty"`
	CPUs       int                    `json:"cpus"`
	Ready      bool                   `json:"ready"`
	Config     map[string]any         `json:"config"`
	Components []ComponentView        `json:"components"`
	Memory     map[string]any         `json:"memory"`
	GPU        gpuView                `json:"gpu"`
	BucketsMs  []float64              `json:"buckets_ms"`
	Functions  map[string]stats.View  `json:"functions"`
	Apps       map[string]stats.View  `json:"apps"`
	Priorities map[string]stats.View  `json:"priorities"`
	Queues     map[string]queue.Depth `json:"queues"`
	NowActive  bool                   `json:"now_active"`
	Models     []modelView            `json:"models"`
	Disk       diskView               `json:"disk"`
	Windows    map[string]windowView  `json:"windows,omitempty"`
}

type modelView struct {
	models.Status
	Component string `json:"component"`
	Memory    int64  `json:"memory"` // the weights held in memory while loaded, estimated (0 when not loaded)
}

type windowView struct {
	Functions map[string]stats.View `json:"functions"`
	Apps      map[string]stats.View `json:"apps"`
}

var windowSpans = map[string]time.Duration{"1h": time.Hour, "24h": 24 * time.Hour, "7d": 7 * 24 * time.Hour}

func (s *Server) metricsView(ctx context.Context, windows []string) MetricsView {
	now := time.Now()
	list, used := s.modelList()
	ms := s.models.Status(list, used)
	size := map[string]int64{}
	for _, m := range ms {
		size[m.ID] = m.Size
	}
	v := MetricsView{Version: s.Version, Time: now.UTC(), Started: s.stats.Started().UTC(), UptimeS: int64(now.Sub(s.stats.Started()).Seconds()),
		Device: s.cfg.Device, DeviceNote: s.deviceNote, CPUs: runtime.NumCPU(), Ready: !s.loadingStatus(), BucketsMs: stats.Bounds,
		Config: map[string]any{"slots": s.cfg.Slots, "context": s.cfg.Context, "threads": s.cfg.Threads, "embed_threads": s.cfg.EmbedThreads,
			"worker_threads": s.cfg.WorkerThreads, "voice_threads": s.cfg.VoiceThreads, "text_quant": s.cfg.TextQuant, "vision": s.cfg.Vision, "gpu_layers": s.cfg.GPULayers,
			"cache_mb": s.cfg.CacheMB, "audio_cache_mb": s.cfg.AudioCacheMB},
		NowActive: s.gate.Active(),
		Queues:    map[string]queue.Depth{"chat": s.chatQ.Depth(), "embed": s.embedQ.Depth(), "image": s.imageQ.Depth(), "voice": s.voiceQ.Depth()},
	}
	pids := map[int]string{}
	compOf := map[string]string{}
	var rss, weights, working int64
	for _, c := range s.components() {
		cv := ComponentView{Name: c.name, Role: c.role, Models: c.models}
		pid := os.Getpid()
		if c.child != nil {
			pid = c.child.PID()
			cv.Ready, cv.Restarts = c.child.Ready(), c.child.Restarts()
			if c.voice != nil {
				cv.Ready = c.voice.ready()
				cv.Asleep = cv.Ready && pid == 0
			}
			if t := c.child.Since(); !t.IsZero() {
				cv.UptimeS = int64(now.Sub(t).Seconds())
			}
		} else {
			cv.Ready, cv.UptimeS = true, v.UptimeS
		}
		for _, m := range c.models {
			compOf[m] = c.name
		}
		if pid > 0 {
			if p, err := sysinfo.ReadProc(s.procRoot, pid); err == nil {
				cv.Running, cv.Proc = true, p
				pids[pid] = c.name
				var msize int64
				for _, m := range c.models {
					if used(models.Model{ID: m}) {
						msize += size[m]
					}
				}
				cv.Weights = min(msize, p.RSS)
				if c.child == nil && s.faces.Load() == nil {
					cv.Weights = 0
				}
				cv.Working = p.RSS - cv.Weights
				rss, weights, working = rss+p.RSS, weights+cv.Weights, working+cv.Working
			}
		}
		v.Components = append(v.Components, cv)
	}
	v.GPU = s.gpuInfo(ctx, pids)
	for _, p := range v.GPU.Processes {
		for i := range v.Components {
			if v.Components[i].Name == p.Component {
				n := p.VRAM
				if v.Components[i].VRAM != nil {
					n += *v.Components[i].VRAM
				}
				v.Components[i].VRAM = &n
			}
		}
	}
	v.Memory = map[string]any{"rss": rss, "weights": weights, "working": working}
	if cg, ok := sysinfo.ReadCgroup(s.cgroupDir); ok {
		v.Memory["container"] = cg
	}
	// A component's weights are shared out between its ready models by size, so the models add up to the component.
	readySize := map[string]int64{}
	for _, m := range ms {
		if m.State == "ready" {
			readySize[compOf[m.ID]] += m.Size
		}
	}
	for _, m := range ms {
		mv := modelView{Status: m, Component: compOf[m.ID]}
		for _, c := range v.Components {
			if c.Name == mv.Component && c.Running && m.State == "ready" && readySize[c.Name] > 0 {
				mv.Memory = int64(float64(c.Weights) * float64(m.Size) / float64(readySize[c.Name]))
			}
		}
		v.Models = append(v.Models, mv)
	}
	v.Disk = s.disk(ms)
	t := s.stats.Totals()
	v.Functions, v.Apps, v.Priorities = stats.Views(t.Functions, true), stats.Views(t.Apps, true), stats.Views(t.Priorities, true)
	for fn, n := range t.InFlight {
		f := v.Functions[fn]
		f.InFlight = n
		v.Functions[fn] = f
	}
	for _, w := range windows {
		span, ok := windowSpans[w]
		if !ok {
			continue
		}
		if v.Windows == nil {
			v.Windows = map[string]windowView{}
		}
		fns, apps := s.stats.Window(now.Add(-span), "")
		v.Windows[w] = windowView{Functions: stats.Views(fns, false), Apps: stats.Views(apps, false)}
	}
	return v
}

func (s *Server) metricsHandler(w http.ResponseWriter, r *http.Request) {
	var windows []string
	if q := r.URL.Query().Get("windows"); q != "" {
		for _, x := range strings.Split(q, ",") {
			if _, ok := windowSpans[strings.TrimSpace(x)]; !ok {
				apiError(w, 400, "bad_input", "windows are 1h, 24h and 7d", 0)
				return
			}
			windows = append(windows, strings.TrimSpace(x))
		}
	}
	writeJSON(w, s.metricsView(r.Context(), windows))
}

// usageHandler is an app's own usage over the last 24 hours and 7 days. An admin token may name an app (?app=).
func (s *Server) usageHandler(w http.ResponseWriter, r *http.Request) {
	app := appOf(r.Context())
	if q := r.URL.Query().Get("app"); q != "" && q != app {
		_, isAdmin, _ := s.tokens.Check(bearer(r))
		if !isAdmin {
			apiError(w, 403, "forbidden", "an app token reads its own usage only", 0)
			return
		}
		app = strings.ToLower(strings.TrimSpace(q))
	}
	type win struct {
		Total     stats.View            `json:"total"`
		Functions map[string]stats.View `json:"functions"`
	}
	out := map[string]win{}
	for _, name := range []string{"24h", "7d"} {
		fns, _ := s.stats.Window(time.Now().Add(-windowSpans[name]), app)
		var total stats.Counts
		for _, c := range fns {
			total.Merge(c)
		}
		out[name] = win{Total: total.View(false), Functions: stats.Views(fns, false)}
	}
	writeJSON(w, map[string]any{"app": app, "windows": out})
}

func bearer(r *http.Request) string {
	tok, _ := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	return strings.TrimSpace(tok)
}

// flushStats saves the usage slots every minute and once more when ctx ends.
func (s *Server) flushStats(ctx context.Context) {
	t := time.NewTicker(time.Minute)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			_ = s.stats.Flush()
			return
		case <-t.C:
			if err := s.stats.Flush(); err != nil {
				slog.Warn("usage not saved", "err", err)
			}
		}
	}
}
