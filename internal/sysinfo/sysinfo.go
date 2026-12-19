// Package sysinfo reads what Compass's processes use, without CGO: CPU time and memory of a process from /proc, the
// container's memory from cgroup v2, free space on a volume (statfs), the size of folders, and the NVIDIA card from
// `nvidia-smi --query-*` (present in the CUDA image when the NVIDIA container toolkit hands the card over).
package sysinfo

import (
	"bufio"
	"bytes"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// ClockTicks is USER_HZ, the unit of CPU times in /proc/<pid>/stat: 100 on every Linux architecture Compass ships for
// (reading it needs sysconf, i.e. CGO).
const ClockTicks = 100

// Proc is one process's use.
type Proc struct {
	PID        int     `json:"pid"`
	CPUSeconds float64 `json:"cpu_seconds"` // user + system since the process started
	Threads    int     `json:"threads"`
	RSS        int64   `json:"rss"`      // resident memory, bytes
	RSSAnon    int64   `json:"rss_anon"` // private memory: heaps, buffers, the KV cache
	RSSFile    int64   `json:"rss_file"` // file pages: memory-mapped model weights, libraries
	RSSShmem   int64   `json:"rss_shmem"`
	Swap       int64   `json:"swap"`
}

// ReadProc reads /proc/<pid>/stat and /proc/<pid>/status under root (normally /proc).
func ReadProc(root string, pid int) (Proc, error) {
	p := Proc{PID: pid}
	dir := filepath.Join(root, strconv.Itoa(pid))
	stat, err := os.ReadFile(filepath.Join(dir, "stat"))
	if err != nil {
		return p, err
	}
	// The command name (field 2) is in parentheses and may hold spaces: the fields after the last ')' are fixed.
	if i := bytes.LastIndexByte(stat, ')'); i >= 0 {
		f := strings.Fields(string(stat[i+1:]))
		// f[0] is field 3 (state); utime is field 14, stime 15, num_threads 20.
		if len(f) > 17 {
			ut, _ := strconv.ParseFloat(f[11], 64)
			st, _ := strconv.ParseFloat(f[12], 64)
			p.CPUSeconds = (ut + st) / ClockTicks
			p.Threads, _ = strconv.Atoi(f[17])
		}
	}
	status, err := os.ReadFile(filepath.Join(dir, "status"))
	if err != nil {
		return p, err
	}
	sc := bufio.NewScanner(bytes.NewReader(status))
	for sc.Scan() {
		k, v, ok := strings.Cut(sc.Text(), ":")
		if !ok {
			continue
		}
		var dst *int64
		switch k {
		case "VmRSS":
			dst = &p.RSS
		case "RssAnon":
			dst = &p.RSSAnon
		case "RssFile":
			dst = &p.RSSFile
		case "RssShmem":
			dst = &p.RSSShmem
		case "VmSwap":
			dst = &p.Swap
		default:
			continue
		}
		*dst = kb(v)
	}
	return p, nil
}

// kb reads "  1234 kB" as bytes.
func kb(v string) int64 {
	f := strings.Fields(v)
	if len(f) == 0 {
		return 0
	}
	n, _ := strconv.ParseInt(f[0], 10, 64)
	return n * 1024
}

// Cgroup is the container's memory as cgroup v2 counts it.
type Cgroup struct {
	Memory int64 `json:"memory"`          // memory.current: everything charged, page cache included
	Limit  int64 `json:"limit,omitempty"` // memory.max; 0 when unlimited
	Anon   int64 `json:"anon"`
	File   int64 `json:"file"` // page cache, the model files read included
}

// ReadCgroup reads the cgroup v2 files in dir (normally /sys/fs/cgroup inside a container); ok is false without them.
func ReadCgroup(dir string) (Cgroup, bool) {
	var c Cgroup
	cur, err := os.ReadFile(filepath.Join(dir, "memory.current"))
	if err != nil {
		return c, false
	}
	c.Memory, _ = strconv.ParseInt(strings.TrimSpace(string(cur)), 10, 64)
	if b, err := os.ReadFile(filepath.Join(dir, "memory.max")); err == nil {
		c.Limit, _ = strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64) // "max" reads as 0
	}
	if b, err := os.ReadFile(filepath.Join(dir, "memory.stat")); err == nil {
		sc := bufio.NewScanner(bytes.NewReader(b))
		for sc.Scan() {
			k, v, _ := strings.Cut(sc.Text(), " ")
			switch k {
			case "anon":
				c.Anon, _ = strconv.ParseInt(v, 10, 64)
			case "file":
				c.File, _ = strconv.ParseInt(v, 10, 64)
			}
		}
	}
	return c, true
}

// DirSize adds up the sizes of the regular files under dir (0 when it does not exist), and counts them.
func DirSize(dir string) (size int64, files int) {
	_ = filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err != nil || !d.Type().IsRegular() {
			return nil
		}
		if info, err := d.Info(); err == nil {
			size += info.Size()
			files++
		}
		return nil
	})
	return size, files
}

// FileSize is the size of the named files that exist, added up.
func FileSize(paths ...string) int64 {
	var n int64
	for _, p := range paths {
		if st, err := os.Stat(p); err == nil && st.Mode().IsRegular() {
			n += st.Size()
		}
	}
	return n
}
