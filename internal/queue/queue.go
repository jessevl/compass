// Package queue shares a model's slots between people waiting (now) and background work (later): now jumps the
// queue and one slot is always kept free for it. Within a priority the apps take turns: the next slot goes to the
// waiting app that was served longest ago (first come within one app), so one app's backlog (Lighthouse summarising
// a thousand stories) never keeps another app's work waiting behind all of it.
package queue

import (
	"context"
	"errors"
	"sync"
)

// ErrBusy means too many calls are already waiting.
var ErrBusy = errors.New("busy")

// Queue hands out slots.
type Queue struct {
	mu       sync.Mutex
	slots    int
	busy     int
	laterMax int // later work may hold at most this many slots (slots-1, at least 1 when there is one slot)
	now      []waiter
	later    []waiter
	maxWait  [2]int
	// served is when each app was last given a slot (a grant counter): the waiting app with the lowest goes next.
	served map[string]uint64
	grants uint64
}

// waiter is one call waiting for a slot, and the app (token) that made it.
type waiter struct {
	ch  chan struct{}
	app string
}

// New makes a queue of n slots; at most maxNow and maxLater calls wait before ErrBusy.
func New(n, maxNow, maxLater int) *Queue {
	lm := n - 1
	if lm < 1 {
		lm = 1
	}
	return &Queue{slots: n, laterMax: lm, maxWait: [2]int{maxNow, maxLater}, served: map[string]uint64{}}
}

// Acquire waits for a slot for app (the token's name; apps take turns within a priority). Call the returned release
// exactly once.
func (q *Queue) Acquire(ctx context.Context, now bool, app string) (func(), error) {
	q.mu.Lock()
	if q.canRun(now) && len(q.now) == 0 && (now || len(q.later) == 0) {
		q.grant(app)
		q.mu.Unlock()
		return q.release, nil
	}
	ch := make(chan struct{})
	if now {
		if len(q.now) >= q.maxWait[0] {
			q.mu.Unlock()
			return nil, ErrBusy
		}
		q.now = append(q.now, waiter{ch, app})
	} else {
		if len(q.later) >= q.maxWait[1] {
			q.mu.Unlock()
			return nil, ErrBusy
		}
		q.later = append(q.later, waiter{ch, app})
	}
	q.mu.Unlock()
	select {
	case <-ch:
		return q.release, nil
	case <-ctx.Done():
		q.mu.Lock()
		defer q.mu.Unlock()
		if q.remove(ch) {
			return nil, ctx.Err()
		}
		// Granted while we gave up: hand the slot on.
		q.busy--
		q.dispatch()
		return nil, ctx.Err()
	}
}

// canRun reports whether a call of this priority may take a slot now (later work leaves one for now).
func (q *Queue) canRun(now bool) bool {
	if now {
		return q.busy < q.slots
	}
	return q.busy < q.laterMax
}

func (q *Queue) release() {
	q.mu.Lock()
	q.busy--
	q.dispatch()
	q.mu.Unlock()
}

func (q *Queue) dispatch() {
	for len(q.now) > 0 && q.canRun(true) {
		q.now = q.wake(q.now)
	}
	for len(q.now) == 0 && len(q.later) > 0 && q.canRun(false) {
		q.later = q.wake(q.later)
	}
}

// grant counts a slot given to app.
func (q *Queue) grant(app string) {
	q.busy++
	q.grants++
	q.served[app] = q.grants
}

// wake gives a slot to the first waiter of the app served longest ago (an app never served counts as longest ago) and
// returns the list without it.
func (q *Queue) wake(l []waiter) []waiter {
	pick := 0
	for i, w := range l {
		if q.served[w.app] < q.served[l[pick].app] {
			pick = i
		}
	}
	w := l[pick]
	q.grant(w.app)
	close(w.ch)
	return append(l[:pick:pick], l[pick+1:]...)
}

func (q *Queue) remove(ch chan struct{}) bool {
	for _, l := range []*[]waiter{&q.now, &q.later} {
		for i, w := range *l {
			if w.ch == ch {
				*l = append((*l)[:i], (*l)[i+1:]...)
				return true
			}
		}
	}
	return false
}

// Depth is a queue's state at one moment: slots, how many are taken, and the calls waiting per priority and app.
type Depth struct {
	Slots int                       `json:"slots"`
	Busy  int                       `json:"busy"`
	Now   int                       `json:"now"`
	Later int                       `json:"later"`
	Apps  map[string]map[string]int `json:"apps"` // app -> {"now": n, "later": n}, waiting calls only
}

// Depth reads the queue now.
func (q *Queue) Depth() Depth {
	q.mu.Lock()
	defer q.mu.Unlock()
	d := Depth{Slots: q.slots, Busy: q.busy, Now: len(q.now), Later: len(q.later), Apps: map[string]map[string]int{}}
	for prio, l := range map[string][]waiter{"now": q.now, "later": q.later} {
		for _, w := range l {
			if d.Apps[w.app] == nil {
				d.Apps[w.app] = map[string]int{}
			}
			d.Apps[w.app][prio]++
		}
	}
	return d
}
