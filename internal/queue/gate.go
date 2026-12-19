package queue

import (
	"context"
	"sync"
)

// Gate gives people waiting the whole CPU: while any `now` call runs (text, speech, faces, embeddings), background
// text work waits, and background text work already running is told to stop and start again afterwards. On a CPU
// the alternative is a `now` answer sharing cores with a background one and arriving many times slower.
type Gate struct {
	mu      sync.Mutex
	active  int
	preempt chan struct{} // closed when a now call begins
	idle    chan struct{} // closed when the last now call ends
}

// NewGate makes an open gate.
func NewGate() *Gate {
	g := &Gate{preempt: make(chan struct{}), idle: make(chan struct{})}
	close(g.idle)
	return g
}

// Enter marks a now call as running; call the returned func when it ends.
func (g *Gate) Enter() func() {
	g.mu.Lock()
	g.active++
	if g.active == 1 {
		close(g.preempt)
		g.preempt = make(chan struct{})
		g.idle = make(chan struct{})
	}
	g.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			g.mu.Lock()
			g.active--
			if g.active == 0 {
				close(g.idle)
			}
			g.mu.Unlock()
		})
	}
}

// WaitIdle waits until no now call runs.
func (g *Gate) WaitIdle(ctx context.Context) error {
	for {
		g.mu.Lock()
		if g.active == 0 {
			g.mu.Unlock()
			return nil
		}
		idle := g.idle
		g.mu.Unlock()
		select {
		case <-idle:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// Preempted returns a channel that closes when the next now call begins.
func (g *Gate) Preempted() <-chan struct{} {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.preempt
}

// Active reports whether a now call runs.
func (g *Gate) Active() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.active > 0
}
