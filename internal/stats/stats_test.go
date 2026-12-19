package stats

import (
	"math"
	"sync"
	"testing"
	"time"
)

type clock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *clock) now() time.Time { c.mu.Lock(); defer c.mu.Unlock(); return c.t }
func (c *clock) add(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

func TestQuantile(t *testing.T) {
	var h Hist
	if h.Quantile(0.5) != 0 {
		t.Fatal("empty histogram has a median")
	}
	for range 100 {
		h.Add(30) // bucket (25, 50]
	}
	if q := h.Quantile(0.5); q <= 25 || q > 50 {
		t.Fatalf("p50 %v", q)
	}
	for range 100 {
		h.Add(4000) // bucket (2500, 5000]
	}
	if q := h.Quantile(0.95); q <= 2500 || q > 5000 {
		t.Fatalf("p95 %v", q)
	}
	h.Add(1e9)
	if q := h.Quantile(1); q != Bounds[len(Bounds)-1] {
		t.Fatalf("overflow reported as %v", q)
	}
	if h.Count() != 201 || math.Abs(h.Sum-(100*30+100*4000+1e9)) > 1e-6 {
		t.Fatalf("count %d sum %v", h.Count(), h.Sum)
	}
	if Quantile([]uint64{0, 0, 4}, 0.5) <= 10 {
		t.Fatal("quantile of raw buckets")
	}
}

type memSaver struct {
	saved  map[SlotKey]*Counts
	pruned int64
}

func (m *memSaver) SaveSlots(s map[SlotKey]*Counts) error {
	for k, v := range s {
		m.saved[k] = v
	}
	return nil
}
func (m *memSaver) LoadSlots(since int64) (map[SlotKey]*Counts, error) {
	out := map[SlotKey]*Counts{}
	for k, v := range m.saved {
		if k.Start >= since {
			c := *v
			out[k] = &c
		}
	}
	return out, nil
}
func (m *memSaver) PruneSlots(before int64) error { m.pruned = before; return nil }

func TestCallsAndViews(t *testing.T) {
	c := &clock{t: time.Unix(1_800_000_000, 0)}
	saver := &memSaver{saved: map[SlotKey]*Counts{}}
	r := New(c.now, saver)

	call := r.Begin("text/summary", "lighthouse", "later")
	if r.Totals().InFlight["text/summary"] != 1 {
		t.Fatal("in flight not counted")
	}
	c.add(200 * time.Millisecond)
	call.Waited(200 * time.Millisecond)
	release := call.Hold(func() {})
	c.add(3 * time.Second)
	call.Generated(500, 60, 3*time.Second)
	release()
	release() // a second release is harmless
	call.End(OK)
	call.End(Error) // only the first End counts

	s := r.Begin("text/summary", "drift", "now")
	c.add(100 * time.Millisecond)
	s.FirstOutput()
	c.add(time.Second)
	s.FirstOutput()
	s.Cached()
	s.Fail()
	s.End(OK)

	r.Begin("speak", "drift", "now").End(Cancelled)
	r.Begin("embed/text", "drift", "later").End(Rejected)

	tot := r.Totals()
	f := tot.Functions["text/summary"]
	if f.Requests != 2 || f.OK != 1 || f.Errors != 1 || f.Cached != 1 || f.TokensIn != 500 || f.TokensOut != 60 {
		t.Fatalf("summary counts %+v", f)
	}
	if f.ComputeMs != 3000 || f.Wait.Count() != 1 || f.FirstOut.Count() != 1 {
		t.Fatalf("summary times %+v", f)
	}
	if tot.Apps["drift"].Requests != 3 || tot.Priorities["now"].Requests != 2 || tot.Functions["speak"].Cancelled != 1 ||
		tot.Functions["embed/text"].Rejected != 1 || len(tot.InFlight) != 0 {
		t.Fatalf("totals %+v", tot)
	}
	v := f.View(true)
	if v.TokensPerS != 20 || v.ComputeS != 3 || len(v.Latency.Buckets) != len(Bounds)+1 || v.FirstOutput.P50 <= 50 || v.FirstOutput.P50 > 100 {
		t.Fatalf("view %+v", v)
	}
	if nb := f.View(false); nb.Latency.Buckets != nil {
		t.Fatal("buckets without asking")
	}

	fns, apps := r.Window(c.now().Add(-time.Hour), "drift")
	if fns["text/summary"].Requests != 1 || len(apps) != 1 || apps["drift"].Requests != 3 {
		t.Fatalf("window %+v %+v", fns, apps)
	}
	if err := r.Flush(); err != nil || len(saver.saved) != 4 {
		t.Fatalf("flush %v %d", err, len(saver.saved))
	}
	// A new process finds the slots again, and drops none younger than Keep.
	r2 := New(c.now, saver)
	fns, _ = r2.Window(c.now().Add(-24*time.Hour), "")
	if fns["text/summary"].Requests != 2 {
		t.Fatalf("reloaded %+v", fns)
	}
	if len(r2.Totals().Functions) != 0 {
		t.Fatal("totals are since start")
	}
	c.add(Keep + time.Hour)
	if err := r2.Flush(); err != nil {
		t.Fatal(err)
	}
	if fns, _ := r2.Window(time.Unix(0, 0), ""); len(fns) != 0 {
		t.Fatal("old slots kept")
	}
	if saver.pruned != c.now().Add(-Keep).Unix() {
		t.Fatal("not pruned")
	}
}

func TestNilCallIsHarmless(t *testing.T) {
	var c *Call
	c.Waited(time.Second)
	c.Computed(time.Second)
	c.Generated(1, 1, time.Second)
	c.FirstOutput()
	c.Items(1)
	c.Cached()
	c.Preempted()
	c.Fail()
	c.End(OK)
	called := false
	c.Hold(func() { called = true })()
	if !called {
		t.Fatal("release lost")
	}
}
