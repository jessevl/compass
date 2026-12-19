package queue

import (
	"context"
	"testing"
	"time"
)

func TestLaterLeavesASlotForNow(t *testing.T) {
	q := New(2, 4, 4)
	ctx := context.Background()
	r1, err := q.Acquire(ctx, false, "app")
	if err != nil {
		t.Fatal(err)
	}
	got := make(chan bool, 1)
	go func() {
		r, err := q.Acquire(ctx, false, "app")
		if err == nil {
			got <- true
			r()
		}
	}()
	select {
	case <-got:
		t.Fatal("a second later call took the slot kept for now")
	case <-time.After(50 * time.Millisecond):
	}
	rn, err := q.Acquire(ctx, true, "app")
	if err != nil {
		t.Fatal(err)
	}
	rn()
	r1()
	select {
	case <-got:
	case <-time.After(time.Second):
		t.Fatal("the waiting later call never ran")
	}
}

func TestNowJumpsTheQueue(t *testing.T) {
	q := New(1, 4, 4)
	ctx := context.Background()
	r, _ := q.Acquire(ctx, true, "app")
	order := make(chan string, 2)
	go func() { rr, _ := q.Acquire(ctx, false, "app"); order <- "later"; rr() }()
	time.Sleep(20 * time.Millisecond)
	go func() { rr, _ := q.Acquire(ctx, true, "app"); order <- "now"; time.Sleep(10 * time.Millisecond); rr() }()
	time.Sleep(20 * time.Millisecond)
	r()
	if first := <-order; first != "now" {
		t.Fatalf("first was %s", first)
	}
	<-order
}

func TestBusyAndCancel(t *testing.T) {
	q := New(1, 1, 1)
	r, _ := q.Acquire(context.Background(), true, "app")
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error)
	go func() { _, err := q.Acquire(ctx, true, "app"); done <- err }()
	time.Sleep(20 * time.Millisecond)
	if _, err := q.Acquire(context.Background(), true, "app"); err != ErrBusy {
		t.Fatalf("want busy, got %v", err)
	}
	cancel()
	if err := <-done; err == nil {
		t.Fatal("cancelled wait succeeded")
	}
	r()
	r2, err := q.Acquire(context.Background(), true, "app")
	if err != nil {
		t.Fatal(err)
	}
	r2()
}

func TestGate(t *testing.T) {
	g := NewGate()
	if err := g.WaitIdle(context.Background()); err != nil {
		t.Fatal(err)
	}
	pre := g.Preempted()
	leave := g.Enter()
	select {
	case <-pre:
	default:
		t.Fatal("a now call did not preempt")
	}
	done := make(chan struct{})
	go func() { _ = g.WaitIdle(context.Background()); close(done) }()
	select {
	case <-done:
		t.Fatal("background work went on while a now call ran")
	case <-time.After(30 * time.Millisecond):
	}
	leave()
	leave()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("background work never resumed")
	}
}

// One app's backlog does not keep another app waiting behind all of it: within a priority the apps take turns.
func TestAppsTakeTurns(t *testing.T) {
	q := New(2, 4, 16) // later may hold one slot
	ctx := context.Background()
	hold, err := q.Acquire(ctx, false, "lighthouse")
	if err != nil {
		t.Fatal(err)
	}
	order := make(chan string, 8)
	queued := 0
	for _, app := range []string{"lighthouse", "lighthouse", "lighthouse", "harbour", "harbour", "drift"} {
		go func() {
			r, err := q.Acquire(ctx, false, app)
			if err != nil {
				order <- "error"
				return
			}
			order <- app
			r()
		}()
		// Each call waits before the next one comes, so the arrival order is known.
		queued++
		for {
			if _, l := q.waiting(); l == queued {
				break
			}
			time.Sleep(time.Millisecond)
		}
	}
	hold()
	var got []string
	for range 6 {
		select {
		case a := <-order:
			got = append(got, a)
		case <-time.After(time.Second):
			t.Fatalf("stalled after %v", got)
		}
	}
	// Lighthouse was served last (it holds the slot), so Harbour and Drift go first, then the apps alternate.
	want := []string{"harbour", "drift", "lighthouse", "harbour", "lighthouse", "lighthouse"}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("order %v, want %v", got, want)
		}
	}
}

func TestDepth(t *testing.T) {
	q := New(1, 4, 4)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	r, _ := q.Acquire(ctx, true, "drift")
	go func() { _, _ = q.Acquire(ctx, false, "lighthouse") }()
	go func() { _, _ = q.Acquire(ctx, false, "lighthouse") }()
	go func() { _, _ = q.Acquire(ctx, true, "harbour") }()
	deadline := time.Now().Add(2 * time.Second)
	for {
		d := q.Depth()
		if d.Now == 1 && d.Later == 2 {
			if d.Slots != 1 || d.Busy != 1 || d.Apps["lighthouse"]["later"] != 2 || d.Apps["harbour"]["now"] != 1 || d.Apps["drift"] != nil {
				t.Fatalf("%+v", d)
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("never queued: %+v", d)
		}
		time.Sleep(5 * time.Millisecond)
	}
	cancel()
	r()
}

// waiting reports the number of waiting now and later calls.
func (q *Queue) waiting() (int, int) {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.now), len(q.later)
}
