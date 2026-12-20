package child

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"
)

func sleeper(t *testing.T, healthy bool) *OnDemand {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if !healthy {
			w.WriteHeader(503)
		}
	}))
	t.Cleanup(srv.Close)
	ctx, cancel := context.WithCancel(context.Background())
	o := &OnDemand{Child: &Child{Name: "t", Path: "sleep", Args: []string{"60"}, Health: srv.URL}, Idle: 150 * time.Millisecond, Wait: 3 * time.Second}
	if o.Opened() {
		t.Fatal("opened before Open")
	}
	if _, err := o.Use(ctx); !errors.Is(err, ErrNotUp) {
		t.Fatalf("used before Open: %v", err)
	}
	o.Open(ctx)
	t.Cleanup(func() {
		cancel()
		eventually(t, "the process is still there", func() bool { return o.PID() == 0 })
	})
	return o
}

func eventually(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for end := time.Now().Add(5 * time.Second); !ok(); time.Sleep(10 * time.Millisecond) {
		if time.Now().After(end) {
			t.Fatal(what)
		}
	}
}

// It runs while somebody uses it and for Idle after that, and starts again when it is used again.
func TestOnDemand(t *testing.T) {
	o := sleeper(t, true)
	if !o.Opened() || o.PID() != 0 {
		t.Fatal("it runs before anybody uses it")
	}
	a, err := o.Use(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	b, err := o.Use(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	first := o.PID()
	a()
	a() // releasing twice counts once
	time.Sleep(300 * time.Millisecond)
	if o.PID() != first || first == 0 {
		t.Fatal("it stopped while it was used")
	}
	b()
	eventually(t, "it never rests", func() bool { return o.PID() == 0 && !o.Ready() })
	c, err := o.Use(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer c()
	if o.PID() == 0 || o.PID() == first || o.Restarts() != 0 {
		t.Fatalf("second run: pid %d, %d restarts", o.PID(), o.Restarts())
	}
}

func TestOnDemandManyAtOnce(t *testing.T) {
	o := sleeper(t, true)
	o.Idle = time.Millisecond
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 5 {
				r, err := o.Use(context.Background())
				if err != nil {
					t.Error(err)
					return
				}
				if o.PID() == 0 {
					t.Error("used while it does not run")
				}
				r()
				time.Sleep(3 * time.Millisecond)
			}
		})
	}
	wg.Wait()
}

func TestOnDemandThatDoesNotStart(t *testing.T) {
	o := sleeper(t, false)
	o.Wait = 200 * time.Millisecond
	if _, err := o.Use(context.Background()); !errors.Is(err, ErrNotUp) {
		t.Fatalf("got %v", err)
	}
	eventually(t, "a process that does not answer stays", func() bool { return o.PID() == 0 })
}
