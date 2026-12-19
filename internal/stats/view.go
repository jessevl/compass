package stats

// HistView is a histogram as the API shows it: count, mean and percentiles in milliseconds, and (in the admin
// metrics) the raw bucket counts, laid out as Bounds plus one bucket above, so a reader can subtract two reads.
type HistView struct {
	Count   uint64   `json:"count"`
	SumMs   float64  `json:"sum_ms"`
	MeanMs  float64  `json:"mean_ms"`
	P50     float64  `json:"p50_ms"`
	P95     float64  `json:"p95_ms"`
	P99     float64  `json:"p99_ms"`
	Buckets []uint64 `json:"buckets,omitempty"`
}

// View is Counts as the API shows them.
type View struct {
	Requests    uint64   `json:"requests"`
	OK          uint64   `json:"ok"`
	Errors      uint64   `json:"errors"`
	Cancelled   uint64   `json:"cancelled"`
	Rejected    uint64   `json:"rejected"`
	Cached      uint64   `json:"cached"`
	Preempted   uint64   `json:"preempted"`
	Items       uint64   `json:"items"`
	TokensIn    uint64   `json:"tokens_in"`
	TokensOut   uint64   `json:"tokens_out"`
	ComputeS    float64  `json:"compute_s"`
	GenS        float64  `json:"gen_s"`
	TokensPerS  float64  `json:"tokens_per_s"`
	InFlight    int      `json:"in_flight,omitempty"`
	Latency     HistView `json:"latency"`
	Wait        HistView `json:"queue_wait"`
	FirstOutput HistView `json:"first_output"`
}

func round(v float64, places int) float64 {
	p := 1.0
	for range places {
		p *= 10
	}
	if v >= 0 {
		return float64(int64(v*p+0.5)) / p
	}
	return -float64(int64(-v*p+0.5)) / p
}

func (h *Hist) view(buckets bool) HistView {
	n := h.Count()
	v := HistView{Count: n, SumMs: round(h.Sum, 1)}
	if n > 0 {
		v.MeanMs = round(h.Sum/float64(n), 1)
		v.P50, v.P95, v.P99 = round(h.Quantile(0.5), 1), round(h.Quantile(0.95), 1), round(h.Quantile(0.99), 1)
	}
	if buckets {
		v.Buckets = append([]uint64(nil), h.Counts[:]...)
	}
	return v
}

// View turns counters into the API's shape; buckets adds the raw histogram counts.
func (c *Counts) View(buckets bool) View {
	v := View{Requests: c.Requests, OK: c.OK, Errors: c.Errors, Cancelled: c.Cancelled, Rejected: c.Rejected,
		Cached: c.Cached, Preempted: c.Preempted, Items: c.Items, TokensIn: c.TokensIn, TokensOut: c.TokensOut,
		ComputeS: round(c.ComputeMs/1000, 3), GenS: round(c.GenMs/1000, 3),
		Latency: c.Latency.view(buckets), Wait: c.Wait.view(buckets), FirstOutput: c.FirstOut.view(buckets)}
	if c.GenMs > 0 {
		v.TokensPerS = round(float64(c.TokensOut)/(c.GenMs/1000), 2)
	}
	return v
}

// Views turns a map of counters into views.
func Views(m map[string]*Counts, buckets bool) map[string]View {
	out := make(map[string]View, len(m))
	for k, c := range m {
		out[k] = c.View(buckets)
	}
	return out
}
