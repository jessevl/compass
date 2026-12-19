package sysinfo

import (
	"context"
	"encoding/csv"
	"errors"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// GPUDevice is one NVIDIA card as nvidia-smi reports it. Optional readings the card does not give are nil.
type GPUDevice struct {
	Index      int      `json:"index"`
	UUID       string   `json:"uuid"`
	Name       string   `json:"name"`
	Driver     string   `json:"driver"`
	Util       *float64 `json:"util"`        // percent of time a kernel ran
	MemUtil    *float64 `json:"mem_util"`    // percent of time memory was read or written
	VRAMUsed   *int64   `json:"vram_used"`   // bytes
	VRAMTotal  *int64   `json:"vram_total"`  // bytes
	Power      *float64 `json:"power"`       // watts
	PowerLimit *float64 `json:"power_limit"` // watts
	Temp       *float64 `json:"temp"`        // °C
	SMClock    *float64 `json:"sm_clock"`    // MHz
	MemClock   *float64 `json:"mem_clock"`   // MHz
	MaxSMClock *float64 `json:"max_sm_clock"`
	Fan        *float64 `json:"fan"` // percent; nil on cards without a fan reading
	PState     string   `json:"pstate"`
}

// GPUProcess is one process using a card, as the driver names it.
type GPUProcess struct {
	PID  int    `json:"pid"`
	Name string `json:"name"`
	VRAM int64  `json:"vram"`
	UUID string `json:"uuid"`
}

// GPU is what nvidia-smi said last.
type GPU struct {
	Devices   []GPUDevice  `json:"devices"`
	Processes []GPUProcess `json:"processes"`
}

// ErrNoGPU means nvidia-smi is not there (no card handed over, or the processor image).
var ErrNoGPU = errors.New("no nvidia-smi")

// Run runs a command and returns its standard output.
type Run func(ctx context.Context, name string, args ...string) ([]byte, error)

func runCmd(ctx context.Context, name string, args ...string) ([]byte, error) {
	if _, err := exec.LookPath(name); err != nil {
		return nil, ErrNoGPU
	}
	return exec.CommandContext(ctx, name, args...).Output()
}

const gpuFields = "index,uuid,name,driver_version,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.sm,clocks.mem,clocks.max.sm,fan.speed,pstate"

// GPUArgs are the two queries, pinned (tests check them).
var GPUArgs = [2][]string{
	{"--query-gpu=" + gpuFields, "--format=csv,noheader,nounits"},
	{"--query-compute-apps=pid,process_name,used_memory,gpu_uuid", "--format=csv,noheader,nounits"},
}

// GPUReader asks nvidia-smi at most once per MaxAge and keeps the answer.
type GPUReader struct {
	Run    Run // nil runs nvidia-smi from PATH
	MaxAge time.Duration

	mu   sync.Mutex
	at   time.Time
	last GPU
	err  error
}

// Read returns the cards and the processes on them; ErrNoGPU when there is no nvidia-smi.
func (g *GPUReader) Read(ctx context.Context) (GPU, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	age := g.MaxAge
	if age == 0 {
		age = 5 * time.Second
	}
	if !g.at.IsZero() && time.Since(g.at) < age {
		return g.last, g.err
	}
	run := g.Run
	if run == nil {
		run = runCmd
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	g.at = time.Now()
	out, err := run(ctx, "nvidia-smi", GPUArgs[0]...)
	if err != nil {
		g.last, g.err = GPU{}, err
		return g.last, g.err
	}
	gpu := GPU{Devices: ParseGPUs(out), Processes: []GPUProcess{}}
	if out, err := run(ctx, "nvidia-smi", GPUArgs[1]...); err == nil {
		gpu.Processes = ParseGPUProcesses(out)
	}
	g.last, g.err = gpu, nil
	return gpu, nil
}

func csvRows(b []byte) [][]string {
	r := csv.NewReader(strings.NewReader(string(b)))
	r.TrimLeadingSpace = true
	r.FieldsPerRecord = -1
	rows, _ := r.ReadAll()
	return rows
}

// num reads a reading; "[N/A]", "[Not Supported]" and the like are nil.
func num(s string) *float64 {
	v, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil {
		return nil
	}
	return &v
}

func mib(s string) *int64 {
	v := num(s)
	if v == nil {
		return nil
	}
	b := int64(*v * 1024 * 1024)
	return &b
}

// ParseGPUs reads `nvidia-smi --query-gpu=<gpuFields> --format=csv,noheader,nounits`.
func ParseGPUs(b []byte) []GPUDevice {
	out := []GPUDevice{}
	for _, f := range csvRows(b) {
		if len(f) < 16 {
			continue
		}
		idx, _ := strconv.Atoi(strings.TrimSpace(f[0]))
		out = append(out, GPUDevice{Index: idx, UUID: strings.TrimSpace(f[1]), Name: strings.TrimSpace(f[2]), Driver: strings.TrimSpace(f[3]),
			Util: num(f[4]), MemUtil: num(f[5]), VRAMUsed: mib(f[6]), VRAMTotal: mib(f[7]), Power: num(f[8]), PowerLimit: num(f[9]),
			Temp: num(f[10]), SMClock: num(f[11]), MemClock: num(f[12]), MaxSMClock: num(f[13]), Fan: num(f[14]), PState: strings.TrimSpace(f[15])})
	}
	return out
}

// ParseGPUProcesses reads `nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid ...`.
func ParseGPUProcesses(b []byte) []GPUProcess {
	out := []GPUProcess{}
	for _, f := range csvRows(b) {
		if len(f) < 4 {
			continue
		}
		pid, err := strconv.Atoi(strings.TrimSpace(f[0]))
		if err != nil {
			continue
		}
		p := GPUProcess{PID: pid, Name: strings.TrimSpace(f[1]), UUID: strings.TrimSpace(f[3])}
		if v := mib(f[2]); v != nil {
			p.VRAM = *v
		}
		out = append(out, p)
	}
	return out
}
