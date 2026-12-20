package child

import (
	"context"
	"errors"
	"sync"
	"time"
)

// ErrNotUp is a process that did not answer in time after it was started.
var ErrNotUp = errors.New("the process did not start")

// OnDemand runs a Child only while it is used: Use starts it, and it stops once nobody has used it for Idle. It suits a
// process that starts in under a second and holds memory worth giving back.
type OnDemand struct {
	*Child
	Idle time.Duration // how long it stays up after the last use
	Wait time.Duration // how long Use waits for it to answer

	mu    sync.Mutex
	ctx   context.Context
	users int
	stop  context.CancelFunc // nil while it does not run
	gone  chan struct{}      // closed when the last run has ended
	prev  chan struct{}      // closed when the run before it has ended
	timer *time.Timer
}

// Open allows the process to run until ctx ends.
func (o *OnDemand) Open(ctx context.Context) {
	o.mu.Lock()
	o.ctx = ctx
	o.mu.Unlock()
}

// Opened reports whether Use can start the process.
func (o *OnDemand) Opened() bool {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.ctx != nil && o.ctx.Err() == nil
}

// Use makes sure the process runs and answers, and keeps it running until release is called.
func (o *OnDemand) Use(ctx context.Context) (release func(), err error) {
	o.mu.Lock()
	if o.ctx == nil || o.ctx.Err() != nil {
		o.mu.Unlock()
		return nil, ErrNotUp
	}
	o.users++
	if o.timer != nil {
		o.timer.Stop()
	}
	if o.stop == nil {
		o.start()
	}
	prev := o.prev
	o.mu.Unlock()

	ctx, cancel := context.WithTimeout(ctx, o.Wait)
	defer cancel()
	if err := o.up(ctx, prev); err != nil {
		o.release()
		return nil, err
	}
	return sync.OnceFunc(o.release), nil
}

// start runs the process once the run before it has ended: both use the same port. o.mu is held.
func (o *OnDemand) start() {
	run, stop := context.WithCancel(o.ctx)
	prev, gone := o.gone, make(chan struct{})
	if prev == nil {
		prev = make(chan struct{})
		close(prev)
	}
	o.stop, o.prev, o.gone = stop, prev, gone
	go func() {
		defer close(gone)
		<-prev
		o.starts.Store(0) // a start after a rest is no restart
		o.Run(run)
	}()
}

func (o *OnDemand) up(ctx context.Context, prev <-chan struct{}) error {
	select {
	case <-prev: // until then Ready is about the run before
	case <-ctx.Done():
		return errors.Join(ErrNotUp, ctx.Err())
	}
	for !o.Ready() {
		select {
		case <-time.After(20 * time.Millisecond):
		case <-ctx.Done():
			return errors.Join(ErrNotUp, ctx.Err())
		}
	}
	return nil
}

func (o *OnDemand) release() {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.users--
	if o.users > 0 {
		return
	}
	if o.timer != nil {
		o.timer.Stop()
	}
	o.timer = time.AfterFunc(o.Idle, func() {
		o.mu.Lock()
		defer o.mu.Unlock()
		if o.users == 0 && o.stop != nil {
			o.stop()
			o.stop = nil
		}
	})
}
