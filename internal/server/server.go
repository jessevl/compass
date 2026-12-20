// Package server is Compass's HTTP API (docs/api.md) and the start-up of its models.
package server

import (
	"context"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sync/atomic"
	"time"

	"compass/internal/audio"
	"compass/internal/child"
	"compass/internal/faces"
	"compass/internal/llm"
	"compass/internal/models"
	"compass/internal/queue"
	"compass/internal/speech"
	"compass/internal/stats"
	"compass/internal/store"
	"compass/internal/sysinfo"
	"compass/internal/tasks"
)

// Server holds everything a request may need.
type Server struct {
	Version string
	cfg     Config
	// deviceNote says why Compass is not on the card it was given; empty otherwise. Set once, before it serves.
	deviceNote string

	tokens *store.Tokens
	cache  *store.Cache
	audio  *audio.Cache
	models *models.Store
	titles map[string]string // capability id -> model title

	chat      *llm.Chat
	chatChild *child.Child
	chatQ     *queue.Queue
	vision    atomic.Bool

	embed      *llm.Embedder
	embedChild *child.Child
	embedQ     *queue.Queue

	worker      *workerClient
	workerChild *child.Child
	imageQ      *queue.Queue
	voices      []*voice // one per language
	voiceQ      *queue.Queue

	faces *atomic.Pointer[faces.Engine]
	gate  *queue.Gate // now calls stop background text work

	stats     *stats.Registry
	usage     *store.Usage
	gpu       *sysinfo.GPUReader
	procRoot  string // /proc
	cgroupDir string // /sys/fs/cgroup
	diskInfo  diskCache
}

// New opens the data directory.
func New(cfg Config, version string) (*Server, error) {
	tok, err := store.OpenTokens(cfg.TokensDB())
	if err != nil {
		return nil, fmt.Errorf("tokens: %w", err)
	}
	cache, err := store.OpenCache(filepath.Join(cfg.Data, "cache", "cache.db"), cfg.CacheMB<<20)
	if err != nil {
		return nil, fmt.Errorf("cache: %w", err)
	}
	ac, err := audio.NewCache(filepath.Join(cfg.Data, "cache", "audio"), cfg.AudioCacheMB<<20)
	if err != nil {
		return nil, err
	}
	ms, err := models.NewStore(filepath.Join(cfg.Data, "models"), cfg.ModelDirs)
	if err != nil {
		return nil, err
	}
	usage, err := store.OpenUsage(filepath.Join(cfg.Data, "cache", "usage.db"))
	if err != nil {
		return nil, fmt.Errorf("usage: %w", err)
	}
	s := &Server{
		Version: version, cfg: cfg, tokens: tok, cache: cache, audio: ac, models: ms, titles: map[string]string{},
		chat:   &llm.Chat{URL: fmt.Sprintf("http://127.0.0.1:%d", cfg.Ports[0]), Client: &http.Client{}},
		chatQ:  queue.New(cfg.Slots, 8, 512),
		embed:  &llm.Embedder{URL: fmt.Sprintf("http://127.0.0.1:%d", cfg.Ports[1]), Client: &http.Client{Timeout: 2 * time.Minute}},
		embedQ: queue.New(2, 16, 512),
		worker: &workerClient{url: fmt.Sprintf("http://127.0.0.1:%d", cfg.Ports[2]), client: &http.Client{Timeout: 5 * time.Minute}},
		imageQ: queue.New(2, 16, 512),
		voiceQ: queue.New(2, 8, 64),
		faces:  &atomic.Pointer[faces.Engine]{},
		gate:   queue.NewGate(),
		usage:  usage, stats: stats.New(nil, usage), gpu: &sysinfo.GPUReader{},
		procRoot: "/proc", cgroupDir: "/sys/fs/cgroup",
	}
	s.chatChild = &child.Child{Name: "chat", Path: cfg.LlamaServer, Health: s.chat.URL + "/health",
		Log: &child.PrefixWriter{Prefix: "[chat] ", W: os.Stderr}}
	s.embedChild = &child.Child{Name: "embed", Path: cfg.LlamaServer, Health: s.embed.URL + "/health",
		Log: &child.PrefixWriter{Prefix: "[embed] ", W: os.Stderr}}
	s.workerChild = &child.Child{Name: "worker", Path: cfg.Python, Health: s.worker.url + "/health",
		Log: &child.PrefixWriter{Prefix: "[worker] ", W: os.Stderr}}
	for i, l := range speech.Languages {
		s.voices = append(s.voices, newVoice(l, cfg.PocketTTS, cfg.VoicePort+i))
	}
	for _, m := range models.Manifest(cfg.TextQuant) {
		s.titles[m.ID] = m.Title
	}
	tasks.ImagePrep = prepDocImage
	return s, nil
}

// gpuNote is what an admin reads when the card cannot be used.
const gpuNote = "The graphics card does not start, so Compass runs on the processor. Check the NVIDIA driver on the server, then restart Compass."

// settleDevice checks that the card really works before anything is loaded on it. llama-server and onnxruntime fall
// back to the CPU with no more than a log line when CUDA does not start, so without this check Compass would call
// itself a GPU instance while everything runs slowly. list runs `llama-server --list-devices`.
func (s *Server) settleDevice(ctx context.Context, list func(context.Context) ([]byte, error)) {
	if s.cfg.Device != "cuda" {
		return
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	out, err := list(ctx)
	if err == nil && cudaDevice.Match(out) {
		return
	}
	slog.Error("the graphics card does not start; running on the CPU", "err", err)
	s.cfg.Device, s.deviceNote = "cpu", gpuNote
}

// cudaDevice matches a card in the list: "  CUDA0: NVIDIA RTX A2000 (6138 MiB, 6014 MiB free)".
var cudaDevice = regexp.MustCompile(`(?m)^\s*CUDA\d+:`)

// Device is what the models run on, known once Start has returned.
func (s *Server) Device() string { return s.cfg.Device }

func (s *Server) listDevices(ctx context.Context) ([]byte, error) {
	return exec.CommandContext(ctx, s.cfg.LlamaServer, "--list-devices").CombinedOutput()
}

// Start fetches the models, smallest first, and starts each part as soon as its files are there. A model that cannot
// be fetched does not hold up the others: it is tried again later with a growing pause.
func (s *Server) Start(ctx context.Context) {
	s.settleDevice(ctx, s.listDevices)
	if s.cfg.Device != "cuda" {
		// Hide a card that is there: even with no layers on it, llama-server reads prompts on a card it sees.
		for _, c := range []*child.Child{s.chatChild, s.embedChild, s.workerChild} {
			c.Env = append(c.Env, "CUDA_VISIBLE_DEVICES=")
		}
	}
	var list []models.Model
	for _, m := range models.Manifest(s.cfg.TextQuant) {
		if m.ID == "vision" && !s.cfg.Vision {
			continue
		}
		list = append(list, m)
	}
	paths := map[string]map[string]string{}
	started := map[string]bool{}
	s.models.Waiting(list)
	go s.flushStats(ctx)
	s.models.RemoveRetired()
	go ensureAll(ctx, list, s.models.Ensure, func(m models.Model, err error) {
		slog.Error("model not available; trying again later", "model", m.Title, "err", err)
		s.models.Failed(m, err)
	}, func(m models.Model, p map[string]string) {
		paths[m.ID] = p
		s.models.SetStage(m, "load", 0, false)
		s.startParts(ctx, paths, started)
	}, retryDelay)
}

// retryDelay is the pause before the n-th (1-based) new try of models that failed: 1, 2, 4 … up to 30 minutes.
func retryDelay(n int) time.Duration { return min(time.Minute<<min(n-1, 5), 30*time.Minute) }

// ensureAll fetches every model in order; those that fail are tried again after the others, after delay(round).
// It returns when all are there or ctx ends.
func ensureAll(ctx context.Context, list []models.Model, ensure func(context.Context, models.Model) (map[string]string, error),
	failed func(models.Model, error), done func(models.Model, map[string]string), delay func(int) time.Duration) {
	for round := 1; len(list) > 0; round++ {
		var again []models.Model
		for _, m := range list {
			p, err := ensure(ctx, m)
			if ctx.Err() != nil {
				return
			}
			if err != nil {
				failed(m, err)
				again = append(again, m)
				continue
			}
			done(m, p)
		}
		list = again
		if len(list) == 0 {
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(delay(round)):
		}
	}
}

// startParts starts every part whose model files are all there and that has not started yet: faces, the text
// embedder, the worker (SigLIP2), the voices and the chat server (the text model, with the vision projector when it is
// on).
func (s *Server) startParts(ctx context.Context, paths map[string]map[string]string, started map[string]bool) {
	has := func(ids ...string) bool {
		for _, id := range ids {
			if paths[id] == nil {
				return false
			}
		}
		return true
	}
	if has("faces") && !started["faces"] {
		started["faces"] = true
		m := models.Model{ID: "faces", Title: s.titles["faces"]}
		eng, err := faces.LoadEngine(filepath.Dir(paths["faces"]["face_detection_yunet_2023mar.onnx"]))
		if err != nil {
			slog.Error("face models do not load", "err", err)
		} else {
			s.faces.Store(eng)
			s.models.SetStage(m, "", 0, true)
		}
	}
	if has("embed_text") && !started["embed_text"] {
		started["embed_text"] = true
		s.embedChild.Args = s.llamaArgs(s.cfg.Ports[1], s.cfg.EmbedThreads,
			"-m", paths["embed_text"]["multilingual-e5-small-q8_0.gguf"], "--embedding", "--pooling", "mean",
			"-c", "2048", "-np", "4", "-b", "2048", "-ub", "512")
		go s.embedChild.Run(ctx)
		go s.whenReady(ctx, s.embedChild, models.Model{ID: "embed_text", Title: s.titles["embed_text"]})
	}
	if has("embed_image") && !started["worker"] {
		started["worker"] = true
		img := paths["embed_image"]
		s.workerChild.Args = []string{s.cfg.Worker, "--port", fmt.Sprint(s.cfg.Ports[2]),
			"--device", s.cfg.Device, "--threads", fmt.Sprint(s.cfg.WorkerThreads),
			"--siglip-vision", img["siglip2-base-patch16-224-vision.onnx"],
			"--siglip-text", img["siglip2-base-patch16-224-text-fp16.onnx"],
			"--siglip-tokenizer", img["siglip2-tokenizer.json"]}
		go s.workerChild.Run(ctx)
		go s.whenReady(ctx, s.workerChild, models.Model{ID: "embed_image", Title: s.titles["embed_image"]})
	}
	for _, v := range s.voices {
		if id := v.lang.ModelID; has(id) && !started[id] {
			started[id] = true
			if err := v.open(ctx, filepath.Join(s.cfg.Data, "cache", "voice"), paths[id], s.cfg.VoiceThreads); err != nil {
				slog.Error("the voice cannot be set up", "lang", v.lang.Code, "err", err)
				continue
			}
			s.models.SetStage(models.Model{ID: id, Title: speech.Title}, "", 0, true)
		}
	}
	need := []string{"text"}
	if s.cfg.Vision {
		need = append(need, "vision")
	}
	if has(need...) && !started["chat"] {
		started["chat"] = true
		s.startChat(ctx, paths, models.Model{ID: "text", Title: s.titles["text"]})
		if s.cfg.Vision {
			s.models.SetStage(models.Model{ID: "vision", Title: s.titles["vision"]}, "", 0, true)
		}
	}
}

func (s *Server) startChat(ctx context.Context, paths map[string]map[string]string, m models.Model) {
	var model string
	for _, p := range paths["text"] {
		model = p
	}
	// Batches of 256 tokens: llama-server notices a cancelled request between batches, so a now call waits at most
	// one batch (about 3 s on a desktop CPU) for a background prompt to stop.
	args := []string{"-m", model, "-c", fmt.Sprint(s.cfg.Context), "-np", fmt.Sprint(s.cfg.Slots), "--cache-ram", "0",
		"--no-webui", "--jinja", "-b", "256", "-ub", "256"}
	if s.cfg.Vision {
		for _, p := range paths["vision"] {
			args = append(args, "--mmproj", p, "--image-max-tokens", "1024")
		}
	}
	s.chatChild.Args = s.llamaArgs(s.cfg.Ports[0], s.cfg.Threads, args...)
	go s.chatChild.Run(ctx)
	go func() {
		s.whenReady(ctx, s.chatChild, m)
		s.vision.Store(s.cfg.Vision)
	}()
}

func (s *Server) llamaArgs(port, threads int, extra ...string) []string {
	// --poll 0: threads sleep instead of spinning while they wait. On a shared CPU, spinning threads collapse
	// generation when other work (speech, faces, other apps) takes cores: measured 0.26 tok/s with 6 spinning
	// threads against 3 busy cores, 2.3 with 6 sleeping threads, 5.4 with 4 sleeping threads.
	a := []string{"--host", "127.0.0.1", "--port", fmt.Sprint(port), "-t", fmt.Sprint(threads), "--poll", "0"}
	if s.cfg.Device == "cuda" {
		a = append(a, "-ngl", fmt.Sprint(s.cfg.GPULayers))
	} else {
		a = append(a, "-ngl", "0")
	}
	return append(a, extra...)
}

// whenReady clears the models' loading entries once the child answers.
func (s *Server) whenReady(ctx context.Context, c *child.Child, ms ...models.Model) {
	for ctx.Err() == nil && !c.Ready() {
		time.Sleep(500 * time.Millisecond)
	}
	for _, m := range ms {
		s.models.SetStage(m, "", 0, true)
	}
}

func ready(c *child.Child) bool { return c != nil && c.Ready() }
