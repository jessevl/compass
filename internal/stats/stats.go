// Package stats counts what Compass does, cheaply and without keeping any input: per function (a text task, text or
// image embeddings, faces, speech), per app (token) and per priority, the requests and how they ended, the time they
// waited for a slot, held it and took in all, the first output of a stream, tokens in and out. Latencies go into
// fixed-bucket histograms, so percentiles cost a few counters and two histograms can be added or subtracted (a
// sampler such as Yard's takes the difference between two reads to get the percentiles of the interval).
//
// Two views are kept: totals since the process started, and ten-minute slots per app and function for the last eight
// days (the per-app usage and the 1 h, 24 h and 7 d windows), which a Saver may persist so they survive a restart.
package stats

import (
	"math"
	"sort"
	"sync"
	"time"
)

// Bounds are the histograms' upper bucket bounds in milliseconds; a last bucket holds everything slower.
var Bounds = []float64{10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 20000, 30000, 60000, 120000, 300000}

// nb is the number of buckets: one per bound and one above the last.
const nb = 16

// Hist is a fixed-bucket latency histogram in milliseconds.
type Hist struct {
	Counts [nb]uint64 `json:"counts"`
	Sum    float64    `json:"sum"`
}

// Add counts one observation.
func (h *Hist) Add(ms float64) {
	if ms < 0 || math.IsNaN(ms) {
		ms = 0
	}
	i := sort.SearchFloat64s(Bounds, ms)
	h.Counts[i]++
	h.Sum += ms
}

// Merge adds another histogram's counts.
func (h *Hist) Merge(o *Hist) {
	for i := range h.Counts {
		h.Counts[i] += o.Counts[i]
	}
	h.Sum += o.Sum
}

// Count is the number of observations.
func (h *Hist) Count() uint64 {
	var n uint64
	for _, c := range h.Counts {
		n += c
	}
	return n
}

// Quantile estimates the q-quantile (0..1) by linear interpolation inside its bucket; 0 when empty. Observations
// above the last bound are reported as the last bound.
func (h *Hist) Quantile(q float64) float64 {
	return Quantile(h.Counts[:], q)
}

// Quantile estimates the q-quantile of bucket counts laid out as Bounds (len(Bounds)+1 buckets).
func Quantile(counts []uint64, q float64) float64 {
	var n uint64
	for _, c := range counts {
		n += c
	}
	if n == 0 {
		return 0
	}
	rank := q * float64(n)
	var seen float64
	for i, c := range counts {
		if c == 0 {
			continue
		}
		if seen+float64(c) >= rank {
			if i >= len(Bounds) {
				return Bounds[len(Bounds)-1]
			}
			lo := 0.0
			if i > 0 {
				lo = Bounds[i-1]
			}
			frac := (rank - seen) / float64(c)
			return lo + (Bounds[i]-lo)*min(max(frac, 0), 1)
		}
		seen += float64(c)
	}
	return Bounds[len(Bounds)-1]
}

// Counts are one function's (or app's, or priority's) counters.
type Counts struct {
	Requests  uint64  `json:"requests"`
	OK        uint64  `json:"ok"`
	Errors    uint64  `json:"errors"`
	Cancelled uint64  `json:"cancelled"`
	Rejected  uint64  `json:"rejected"` // 503 busy or loading
	Cached    uint64  `json:"cached"`
	Preempted uint64  `json:"preempted"` // background runs stopped for a now call and started again
	Items     uint64  `json:"items"`     // texts or images embedded, sentences spoken, faces found
	TokensIn  uint64  `json:"tokens_in"`
	TokensOut uint64  `json:"tokens_out"`
	ComputeMs float64 `json:"compute_ms"` // time holding a model slot (faces: the analysis)
	GenMs     float64 `json:"gen_ms"`     // time the text model spent answering (tokens per second)
	Latency   Hist    `json:"latency"`
	Wait      Hist    `json:"wait"`
	FirstOut  Hist    `json:"first_out"`
}

// Merge adds o.
func (c *Counts) Merge(o *Counts) {
	c.Requests += o.Requests
	c.OK += o.OK
	c.Errors += o.Errors
	c.Cancelled += o.Cancelled
	c.Rejected += o.Rejected
	c.Cached += o.Cached
	c.Preempted += o.Preempted
	c.Items += o.Items
	c.TokensIn += o.TokensIn
	c.TokensOut += o.TokensOut
	c.ComputeMs += o.ComputeMs
	c.GenMs += o.GenMs
	c.Latency.Merge(&o.Latency)
	c.Wait.Merge(&o.Wait)
	c.FirstOut.Merge(&o.FirstOut)
}

// Outcome is how a request ended.
type Outcome int

// Outcomes.
const (
	OK Outcome = iota
	Error
	Cancelled
	Rejected
)

// Key names one series of counters.
type Key struct{ Fn, App, Prio string }

// Slot is the length of a usage slot.
const Slot = 10 * time.Minute

// Keep is how long usage slots are kept.
const Keep = 8 * 24 * time.Hour

// SlotKey names one usage slot: its start (unix seconds, a multiple of Slot), the app and the function.
type SlotKey struct {
	Start int64
	App   string
	Fn    string
}

// Saver persists usage slots; Load returns those that start at or after since.
type Saver interface {
	SaveSlots(map[SlotKey]*Counts) error
	LoadSlots(since int64) (map[SlotKey]*Counts, error)
	PruneSlots(before int64) error
}

// Registry holds every counter.
type Registry struct {
	mu       sync.Mutex
	now      func() time.Time
	started  time.Time
	total    map[Key]*Counts
	inflight map[string]int
	slots    map[SlotKey]*Counts
	dirty    map[SlotKey]bool
	saver    Saver
}

// New makes a registry; saver (may be nil) keeps the usage slots across restarts.
func New(now func() time.Time, saver Saver) *Registry {
	if now == nil {
		now = time.Now
	}
	r := &Registry{now: now, started: now(), total: map[Key]*Counts{}, inflight: map[string]int{},
		slots: map[SlotKey]*Counts{}, dirty: map[SlotKey]bool{}, saver: saver}
	if saver != nil {
		if m, err := saver.LoadSlots(r.started.Add(-Keep).Unix()); err == nil {
			r.slots = m
		}
	}
	return r
}

// Started is when the registry began counting.
func (r *Registry) Started() time.Time { return r.started }

// Begin starts a call of fn by app at priority prio ("now" or "later").
func (r *Registry) Begin(fn, app, prio string) *Call {
	r.mu.Lock()
	r.inflight[fn]++
	r.mu.Unlock()
	return &Call{reg: r, key: Key{fn, app, prio}, start: r.now()}
}

// Flush saves the slots changed since the last flush and drops those older than Keep.
func (r *Registry) Flush() error {
	if r.saver == nil {
		return nil
	}
	r.mu.Lock()
	cut := r.now().Add(-Keep).Unix()
	out := map[SlotKey]*Counts{}
	for k := range r.dirty {
		c := *r.slots[k]
		out[k] = &c
	}
	r.dirty = map[SlotKey]bool{}
	for k := range r.slots {
		if k.Start < cut {
			delete(r.slots, k)
		}
	}
	r.mu.Unlock()
	if err := r.saver.SaveSlots(out); err != nil {
		return err
	}
	return r.saver.PruneSlots(cut)
}

// Totals are the counters since start, by function, app and priority, and the calls in flight per function.
type Totals struct {
	Functions  map[string]*Counts
	Apps       map[string]*Counts
	Priorities map[string]*Counts
	InFlight   map[string]int
}

// Totals reads the counters since start.
func (r *Registry) Totals() Totals {
	r.mu.Lock()
	defer r.mu.Unlock()
	t := Totals{Functions: map[string]*Counts{}, Apps: map[string]*Counts{}, Priorities: map[string]*Counts{}, InFlight: map[string]int{}}
	for k, c := range r.total {
		add(t.Functions, k.Fn, c)
		add(t.Apps, k.App, c)
		add(t.Priorities, k.Prio, c)
	}
	for fn, n := range r.inflight {
		if n > 0 {
			t.InFlight[fn] = n
		}
	}
	return t
}

// Window is the usage since a time, by function and by app; with app set, only that app's.
func (r *Registry) Window(since time.Time, app string) (fns, apps map[string]*Counts) {
	r.mu.Lock()
	defer r.mu.Unlock()
	from := since.Unix() / int64(Slot.Seconds()) * int64(Slot.Seconds())
	fns, apps = map[string]*Counts{}, map[string]*Counts{}
	for k, c := range r.slots {
		if k.Start < from || (app != "" && k.App != app) {
			continue
		}
		add(fns, k.Fn, c)
		add(apps, k.App, c)
	}
	return fns, apps
}

func add(m map[string]*Counts, k string, c *Counts) {
	x := m[k]
	if x == nil {
		x = &Counts{}
		m[k] = x
	}
	x.Merge(c)
}

func (r *Registry) end(c *Call, o Outcome) {
	d := r.now().Sub(c.start)
	var x Counts
	x.Requests = 1
	switch o {
	case OK:
		x.OK = 1
	case Error:
		x.Errors = 1
	case Cancelled:
		x.Cancelled = 1
	case Rejected:
		x.Rejected = 1
	}
	c.mu.Lock()
	if c.cached {
		x.Cached = 1
	}
	x.Preempted, x.Items, x.TokensIn, x.TokensOut = c.preempted, c.items, c.tokensIn, c.tokensOut
	x.ComputeMs, x.GenMs = ms(c.compute), ms(c.gen)
	x.Latency.Add(ms(d))
	if c.waited {
		x.Wait.Add(ms(c.wait))
	}
	if c.firstOut > 0 {
		x.FirstOut.Add(ms(c.firstOut))
	}
	key := c.key
	c.mu.Unlock()
	sk := SlotKey{c.start.Unix() / int64(Slot.Seconds()) * int64(Slot.Seconds()), key.App, key.Fn}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.inflight[key.Fn]--
	t := r.total[key]
	if t == nil {
		t = &Counts{}
		r.total[key] = t
	}
	t.Merge(&x)
	s := r.slots[sk]
	if s == nil {
		s = &Counts{}
		r.slots[sk] = s
	}
	s.Merge(&x)
	r.dirty[sk] = true
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

// Call is one request being measured. Its methods may be called from any goroutine; End exactly once.
type Call struct {
	reg   *Registry
	key   Key
	start time.Time

	mu        sync.Mutex
	done      bool
	waited    bool
	wait      time.Duration
	compute   time.Duration
	gen       time.Duration
	firstOut  time.Duration
	tokensIn  uint64
	tokensOut uint64
	items     uint64
	preempted uint64
	cached    bool
	failed    bool
}

// Fn is the call's function.
func (c *Call) Fn() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.key.Fn
}

// SetFn names the function once the request has been read (embeddings: text or image space).
func (c *Call) SetFn(fn string) {
	if c == nil {
		return
	}
	c.mu.Lock()
	old := c.key.Fn
	c.key.Fn = fn
	done := c.done
	c.mu.Unlock()
	if old == fn || done {
		return
	}
	c.reg.mu.Lock()
	c.reg.inflight[old]--
	c.reg.inflight[fn]++
	c.reg.mu.Unlock()
}

// Waited adds time spent waiting for a slot (or for people's work to finish).
func (c *Call) Waited(d time.Duration) {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.waited, c.wait = true, c.wait+d
	c.mu.Unlock()
}

// Hold wraps a slot's release so the time it was held counts as compute.
func (c *Call) Hold(release func()) func() {
	if c == nil {
		return release
	}
	at := c.reg.now()
	var once sync.Once
	return func() {
		once.Do(func() {
			c.Computed(c.reg.now().Sub(at))
			release()
		})
	}
}

// Computed adds compute time spent without a slot (faces).
func (c *Call) Computed(d time.Duration) {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.compute += d
	c.mu.Unlock()
}

// Generated counts one model answer: its tokens and the time it took.
func (c *Call) Generated(in, out int, d time.Duration) {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.tokensIn += uint64(max(in, 0))
	c.tokensOut += uint64(max(out, 0))
	c.gen += d
	c.mu.Unlock()
}

// FirstOutput marks the first output sent (a stream's first text, speech's first sentence); later marks are ignored.
func (c *Call) FirstOutput() {
	if c == nil {
		return
	}
	d := c.reg.now().Sub(c.start)
	c.mu.Lock()
	if c.firstOut == 0 {
		c.firstOut = max(d, time.Nanosecond)
	}
	c.mu.Unlock()
}

// Items counts things processed (texts, images, sentences).
func (c *Call) Items(n int) {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.items += uint64(max(n, 0))
	c.mu.Unlock()
}

// Cached marks an answer from the cache.
func (c *Call) Cached() {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.cached = true
	c.mu.Unlock()
}

// Preempted counts a background run stopped for a now call.
func (c *Call) Preempted() {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.preempted++
	c.mu.Unlock()
}

// Fail marks the call failed even though its status said otherwise (an error event in a stream that had started).
func (c *Call) Fail() {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.failed = true
	c.mu.Unlock()
}

// End records the call; o is overridden to Error when Fail was called. Only the first End counts.
func (c *Call) End(o Outcome) {
	if c == nil {
		return
	}
	c.mu.Lock()
	if c.done {
		c.mu.Unlock()
		return
	}
	c.done = true
	if c.failed && o == OK {
		o = Error
	}
	c.mu.Unlock()
	c.reg.end(c, o)
}
