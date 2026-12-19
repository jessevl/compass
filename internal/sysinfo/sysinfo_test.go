package sysinfo

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

func write(t *testing.T, path, s string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestReadProc(t *testing.T) {
	root := t.TempDir()
	// A real llama-server line (pid 41), with a space in the name to check the parenthesis handling.
	write(t, filepath.Join(root, "41", "stat"), "41 (llama server) S 1 41 1 0 -1 4194560 812345 0 12 0 52345 1234 0 0 20 0 9 0 3456 5123456789 612345 18446744073709551615 1 1 0 0 0 0 0 4096 16903 0 0 0 17 3 0 0 0 0 0\n")
	write(t, filepath.Join(root, "41", "status"), "Name:\tllama-server\nVmRSS:\t 3145728 kB\nRssAnon:\t  716800 kB\nRssFile:\t 2428928 kB\nRssShmem:\t       0 kB\nVmSwap:\t       4 kB\nThreads:\t9\n")
	p, err := ReadProc(root, 41)
	if err != nil {
		t.Fatal(err)
	}
	if p.CPUSeconds != (52345+1234)/100.0 || p.Threads != 9 || p.RSS != 3145728*1024 || p.RSSAnon != 716800*1024 || p.RSSFile != 2428928*1024 || p.Swap != 4096 {
		t.Fatalf("%+v", p)
	}
	if _, err := ReadProc(root, 42); err == nil {
		t.Fatal("a missing process read")
	}
}

func TestReadCgroup(t *testing.T) {
	dir := t.TempDir()
	if _, ok := ReadCgroup(dir); ok {
		t.Fatal("no cgroup files, yet ok")
	}
	write(t, filepath.Join(dir, "memory.current"), "5368709120\n")
	write(t, filepath.Join(dir, "memory.max"), "max\n")
	write(t, filepath.Join(dir, "memory.stat"), "anon 1073741824\nfile 4294967296\nkernel 1000\n")
	c, ok := ReadCgroup(dir)
	if !ok || c.Memory != 5368709120 || c.Limit != 0 || c.Anon != 1073741824 || c.File != 4294967296 {
		t.Fatalf("%+v", c)
	}
}

func TestSizes(t *testing.T) {
	dir := t.TempDir()
	write(t, filepath.Join(dir, "a"), "12345")
	write(t, filepath.Join(dir, "sub", "b"), "123")
	if n, files := DirSize(dir); n != 8 || files != 2 {
		t.Fatalf("%d %d", n, files)
	}
	if n, _ := DirSize(filepath.Join(dir, "nope")); n != 0 {
		t.Fatal("missing folder has a size")
	}
	if FileSize(filepath.Join(dir, "a"), filepath.Join(dir, "nope")) != 5 {
		t.Fatal("file size")
	}
	if size, free, ok := Volume(dir); !ok || size <= 0 || free < 0 || free > size {
		t.Fatalf("volume %d %d %v", size, free, ok)
	}
}

// Real `nvidia-smi` output (driver 550, an RTX A2000 12GB under load), and a card without fan or power readings.
const smiGPUs = `0, GPU-5f3c2a6e-1b7d-4c1e-9a0f-2d8e3b4c5a6f, NVIDIA RTX A2000 12GB, 550.54.14, 37, 12, 3120, 12282, 31.45, 70.00, 48, 1560, 6000, 2100, 30, P2
1, GPU-00000000-0000-0000-0000-000000000001, NVIDIA T400, 550.54.14, 0, 0, 1, 2048, [N/A], [N/A], 35, 300, 405, 1425, [N/A], P8
`

const smiApps = `1234, /app/llama-server, 2900, GPU-5f3c2a6e-1b7d-4c1e-9a0f-2d8e3b4c5a6f
1301, /app/llama-server, 300, GPU-5f3c2a6e-1b7d-4c1e-9a0f-2d8e3b4c5a6f
1400, python3, 610, GPU-5f3c2a6e-1b7d-4c1e-9a0f-2d8e3b4c5a6f
`

func TestGPUReader(t *testing.T) {
	var calls [][]string
	g := &GPUReader{MaxAge: time.Hour, Run: func(_ context.Context, name string, args ...string) ([]byte, error) {
		calls = append(calls, append([]string{name}, args...))
		if args[0] == GPUArgs[0][0] {
			return []byte(smiGPUs), nil
		}
		return []byte(smiApps), nil
	}}
	gpu, err := g.Read(context.Background())
	if err != nil || len(gpu.Devices) != 2 || len(gpu.Processes) != 3 {
		t.Fatalf("%+v %v", gpu, err)
	}
	want := [][]string{
		{"nvidia-smi", "--query-gpu=index,uuid,name,driver_version,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.sm,clocks.mem,clocks.max.sm,fan.speed,pstate", "--format=csv,noheader,nounits"},
		{"nvidia-smi", "--query-compute-apps=pid,process_name,used_memory,gpu_uuid", "--format=csv,noheader,nounits"},
	}
	if len(calls) != 2 || !slices.Equal(calls[0], want[0]) || !slices.Equal(calls[1], want[1]) {
		t.Fatalf("argv %q", calls)
	}
	d := gpu.Devices[0]
	if d.Name != "NVIDIA RTX A2000 12GB" || *d.Util != 37 || *d.VRAMUsed != 3120<<20 || *d.VRAMTotal != 12282<<20 || *d.Power != 31.45 ||
		*d.PowerLimit != 70 || *d.Temp != 48 || *d.SMClock != 1560 || *d.MaxSMClock != 2100 || *d.Fan != 30 || d.PState != "P2" || d.Driver != "550.54.14" {
		t.Fatalf("%+v", d)
	}
	if d1 := gpu.Devices[1]; d1.Power != nil || d1.Fan != nil || d1.PowerLimit != nil || *d1.Temp != 35 {
		t.Fatalf("not supported readings: %+v", d1)
	}
	if p := gpu.Processes[2]; p.PID != 1400 || p.Name != "python3" || p.VRAM != 610<<20 {
		t.Fatalf("%+v", p)
	}
	// Kept for MaxAge: no new call.
	if _, err := g.Read(context.Background()); err != nil || len(calls) != 2 {
		t.Fatal("asked again within MaxAge")
	}
}

func TestNoGPU(t *testing.T) {
	g := &GPUReader{Run: func(context.Context, string, ...string) ([]byte, error) { return nil, ErrNoGPU }}
	if _, err := g.Read(context.Background()); !errors.Is(err, ErrNoGPU) {
		t.Fatal(err)
	}
	// On this box there is no nvidia-smi: the real runner says so rather than failing otherwise.
	if _, err := (&GPUReader{}).Read(context.Background()); err == nil {
		t.Skip("this machine has nvidia-smi")
	} else if !errors.Is(err, ErrNoGPU) {
		t.Fatalf("got %v", err)
	}
}
