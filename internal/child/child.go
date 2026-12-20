// Package child runs a helper process (llama-server, the ONNX worker, the voice), restarts it when it dies, and reports
// whether it answers its health URL. An OnDemand child runs only while somebody uses it.
package child

import (
	"context"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"sync/atomic"
	"time"
)

// Child is one supervised process.
type Child struct {
	Name   string
	Path   string
	Args   []string
	Env    []string
	Health string // URL that answers 200 when the process is ready
	Log    io.Writer

	ready   atomic.Bool
	pid     atomic.Int64
	starts  atomic.Int64
	started atomic.Int64 // unix nanoseconds of the current process's start
}

// PID is the running process's ID, 0 when none runs.
func (c *Child) PID() int { return int(c.pid.Load()) }

// Restarts is how many times the process was started again after the first start.
func (c *Child) Restarts() int { return int(max(c.starts.Load()-1, 0)) }

// Since is when the running process started (zero when none runs).
func (c *Child) Since() time.Time {
	if n := c.started.Load(); n != 0 && c.PID() != 0 {
		return time.Unix(0, n)
	}
	return time.Time{}
}

// Ready reports whether the process answered its health check last time.
func (c *Child) Ready() bool { return c.ready.Load() }

// SetReady sets the readiness by hand (tests, or a part run outside the supervisor).
func (c *Child) SetReady(ok bool) { c.ready.Store(ok) }

// Run starts the process and keeps it running until ctx ends.
func (c *Child) Run(ctx context.Context) {
	backoff := time.Second
	for ctx.Err() == nil {
		start := time.Now()
		err := c.once(ctx)
		c.ready.Store(false)
		if ctx.Err() != nil {
			return
		}
		slog.Warn("child exited", "name", c.Name, "err", err, "after", time.Since(start).Round(time.Second))
		if time.Since(start) > time.Minute {
			backoff = time.Second
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(backoff):
		}
		backoff = min(backoff*2, time.Minute)
	}
}

func (c *Child) once(ctx context.Context) error {
	cmd := exec.Command(c.Path, c.Args...)
	cmd.Env = append(os.Environ(), c.Env...)
	if c.Log != nil {
		cmd.Stdout, cmd.Stderr = c.Log, c.Log
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	slog.Info("child started", "name", c.Name, "pid", cmd.Process.Pid)
	c.pid.Store(int64(cmd.Process.Pid))
	c.starts.Add(1)
	c.started.Store(time.Now().UnixNano())
	defer c.pid.Store(0)
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()
	client := &http.Client{Timeout: 3 * time.Second}
	for {
		select {
		case err := <-done:
			return err
		case <-ctx.Done():
			_ = cmd.Process.Signal(os.Interrupt)
			select {
			case <-done:
			case <-time.After(10 * time.Second):
				_ = cmd.Process.Kill()
			}
			return ctx.Err()
		case <-tick.C:
			ok := false
			if r, err := client.Get(c.Health); err == nil {
				_, _ = io.Copy(io.Discard, r.Body)
				r.Body.Close()
				ok = r.StatusCode == 200
			}
			if ok != c.ready.Load() {
				slog.Info("child readiness", "name", c.Name, "ready", ok)
			}
			c.ready.Store(ok)
			if ok {
				tick.Reset(5 * time.Second)
			}
		}
	}
}

// PrefixWriter writes each line of a child's output to the process log with a prefix.
type PrefixWriter struct {
	Prefix string
	W      io.Writer
	Keep   func(line []byte) bool // nil keeps every line
	buf    []byte
}

func (p *PrefixWriter) Write(b []byte) (int, error) {
	p.buf = append(p.buf, b...)
	for {
		i := indexNL(p.buf)
		if i < 0 {
			break
		}
		p.write(p.buf[:i+1])
		p.buf = p.buf[i+1:]
	}
	if len(p.buf) > 8192 {
		p.write(append(p.buf, '\n'))
		p.buf = p.buf[:0]
	}
	return len(b), nil
}

func (p *PrefixWriter) write(line []byte) {
	if p.Keep == nil || p.Keep(line) {
		_, _ = p.W.Write(append([]byte(p.Prefix), line...))
	}
}

func indexNL(b []byte) int {
	for i, c := range b {
		if c == '\n' {
			return i
		}
	}
	return -1
}
