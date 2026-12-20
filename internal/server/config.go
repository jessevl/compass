package server

import (
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

// Config is read from the environment (docs/running.md lists every setting).
type Config struct {
	Addr          string   // COMPASS_ADDR, default :8040
	Data          string   // COMPASS_DATA, default /data
	ModelDirs     []string // COMPASS_MODEL_DIRS: read-only directories searched for model files first (colon separated)
	Device        string   // COMPASS_DEVICE: cpu, cuda or auto (cuda when a GPU is visible)
	TextQuant     string   // COMPASS_TEXT_QUANT: IQ4_XS (default) or Q4_K_M
	Vision        bool     // COMPASS_VISION: load the vision projector (default on)
	Threads       int      // COMPASS_THREADS: chat model threads (default min(4, cores-2); see llamaArgs on contention)
	EmbedThreads  int      // COMPASS_EMBED_THREADS (default 2)
	WorkerThreads int      // COMPASS_WORKER_THREADS: ONNX threads for SigLIP2 (default 2)
	VoiceThreads  int      // COMPASS_VOICE_THREADS: threads of each voice process (default 2)
	Slots         int      // COMPASS_SLOTS: parallel chat slots (default 2; later work uses all but one)
	Context       int      // COMPASS_CONTEXT: chat context in tokens, shared by the slots (default 16384)
	GPULayers     int      // COMPASS_GPU_LAYERS (cuda only, default 99)
	LlamaServer   string   // COMPASS_LLAMA_SERVER
	Python        string   // COMPASS_PYTHON
	Worker        string   // COMPASS_WORKER: path of compass_worker.py
	PocketTTS     string   // COMPASS_POCKET_TTS: the voice program
	CacheMB       int64    // COMPASS_CACHE_MB: result cache cap (default 512)
	AudioCacheMB  int64    // COMPASS_AUDIO_CACHE_MB: audio cache cap (default 1024)
	Ports         [3]int   // internal ports: chat, embed, worker (8041..8043)
	VoicePort     int      // COMPASS_VOICE_PORT: the first voice process's port; each language takes the next (default 8044)
}

func env(k, def string) string {
	if v := strings.TrimSpace(os.Getenv(k)); v != "" {
		return v
	}
	return def
}

func envInt(k string, def int) int {
	if n, err := strconv.Atoi(env(k, "")); err == nil {
		return n
	}
	return def
}

// FromEnv reads the configuration.
func FromEnv() Config {
	c := Config{
		Addr:          env("COMPASS_ADDR", ":8040"),
		Data:          env("COMPASS_DATA", "/data"),
		Device:        env("COMPASS_DEVICE", "cpu"),
		TextQuant:     env("COMPASS_TEXT_QUANT", "IQ4_XS"),
		Vision:        env("COMPASS_VISION", "1") != "0",
		Threads:       envInt("COMPASS_THREADS", max(1, min(4, runtime.NumCPU()-2))),
		EmbedThreads:  envInt("COMPASS_EMBED_THREADS", 2),
		WorkerThreads: envInt("COMPASS_WORKER_THREADS", 2),
		VoiceThreads:  envInt("COMPASS_VOICE_THREADS", 2),
		Slots:         envInt("COMPASS_SLOTS", 2),
		Context:       envInt("COMPASS_CONTEXT", 16384),
		GPULayers:     envInt("COMPASS_GPU_LAYERS", 99),
		LlamaServer:   env("COMPASS_LLAMA_SERVER", "llama-server"),
		Python:        env("COMPASS_PYTHON", "python3"),
		Worker:        env("COMPASS_WORKER", "worker/compass_worker.py"),
		PocketTTS:     env("COMPASS_POCKET_TTS", "pocket-tts"),
		VoicePort:     envInt("COMPASS_VOICE_PORT", 8044),
		CacheMB:       int64(envInt("COMPASS_CACHE_MB", 512)),
		AudioCacheMB:  int64(envInt("COMPASS_AUDIO_CACHE_MB", 1024)),
		Ports:         [3]int{envInt("COMPASS_CHAT_PORT", 8041), envInt("COMPASS_EMBED_PORT", 8042), envInt("COMPASS_WORKER_PORT", 8043)},
	}
	for _, d := range strings.Split(env("COMPASS_MODEL_DIRS", ""), ":") {
		if d != "" {
			c.ModelDirs = append(c.ModelDirs, d)
		}
	}
	// auto (the cuda image's default): cuda when the NVIDIA devices are visible in the container, else cpu.
	if c.Device == "auto" {
		c.Device = "cpu"
		if _, err := os.Stat("/dev/nvidiactl"); err == nil {
			c.Device = "cuda"
		}
	}
	if c.Slots < 1 {
		c.Slots = 1
	}
	return c
}

// TokensDB is the token database path.
func (c Config) TokensDB() string { return filepath.Join(c.Data, "compass.db") }
