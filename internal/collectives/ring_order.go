package collectives

import (
	"fmt"
	"math"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// RingOrder is a Hamiltonian cycle over participating ranks mapped onto
// physical devices. Hops/Latencies are indexed by ring position and describe
// the edge from position i to position (i+1) mod P.
type RingOrder struct {
	Ranks          []int     `json:"ranks"`
	Devices        []string  `json:"devices"`
	Hops           []int     `json:"hops,omitempty"`
	LatenciesNs    []float64 `json:"latencies_ns,omitempty"`
	TotalHops      int       `json:"total_hops"`
	TotalLatencyNs float64   `json:"total_latency_ns"`
	MaxHops        int       `json:"max_hops"`
	Source         string    `json:"source,omitempty"`
}

// NumRanks returns the cycle length.
func (r *RingOrder) NumRanks() int {
	if r == nil {
		return 0
	}
	return len(r.Ranks)
}

// RingOrderOptions tunes the ring orderer.
type RingOrderOptions struct {
	Metric          topology.RoutingMetric `json:"metric,omitempty"`
	MaxTwoOptPasses int                    `json:"max_two_opt_passes,omitempty"`
	KeepGiven       bool                   `json:"keep_given,omitempty"`
}

// DefaultRingOrderOptions returns deterministic defaults.
func DefaultRingOrderOptions() RingOrderOptions {
	return RingOrderOptions{Metric: topology.MetricLatency, MaxTwoOptPasses: 8}
}

// RingOrderer builds topology-aware Hamiltonian ring orders.
type RingOrderer struct {
	Topo    *topology.TopologyGraph
	Ranks   []int
	Devices []string
	opts    RingOrderOptions
	router  *DeviceRouter
	P       int
}

// NewRingOrderer validates inputs and creates an orderer.
func NewRingOrderer(topo *topology.TopologyGraph, ranks []int, devices []string, opts RingOrderOptions) (*RingOrderer, error) {
	if len(ranks) == 0 {
		return nil, fmt.Errorf("ring order requires at least one rank")
	}
	seen := map[int]bool{}
	for _, r := range ranks {
		if r < 0 {
			return nil, fmt.Errorf("negative rank %d", r)
		}
		if seen[r] {
			return nil, fmt.Errorf("duplicate rank %d", r)
		}
		seen[r] = true
	}
	devs := append([]string(nil), devices...)
	if len(devs) == 0 {
		if topo == nil || len(topo.Devices) < len(ranks) {
			return nil, fmt.Errorf("ring order has no devices and topology cannot supply %d", len(ranks))
		}
		devs = make([]string, len(ranks))
		for i := range devs {
			devs[i] = topo.Devices[i].ID
		}
	}
	if len(devs) != len(ranks) {
		return nil, fmt.Errorf("ring order got %d devices for %d ranks", len(devs), len(ranks))
	}
	for i, d := range devs {
		if d == "" {
			return nil, fmt.Errorf("empty device for rank %d", ranks[i])
		}
		if topo != nil && topo.Device(d) == nil {
			return nil, fmt.Errorf("device %q not found in topology %q", d, topo.Name)
		}
	}
	if opts.Metric == "" {
		opts.Metric = topology.MetricLatency
	}
	if opts.MaxTwoOptPasses <= 0 {
		opts.MaxTwoOptPasses = 8
	}
	return &RingOrderer{
		Topo:    topo,
		Ranks:   append([]int(nil), ranks...),
		Devices: devs,
		opts:    opts,
		router:  NewDeviceRouter(topo, opts.Metric),
		P:       len(ranks),
	}, nil
}

func (o *RingOrderer) edgeCost(a, b int) float64 {
	if a == b || o.Topo == nil {
		return 0
	}
	info := o.router.Route(o.Devices[a], o.Devices[b])
	if !info.Reachable {
		return math.Inf(1)
	}
	if o.opts.Metric == topology.MetricHops {
		return float64(info.Hops)
	}
	if info.LatencyNs > 0 {
		return info.LatencyNs
	}
	return float64(info.Hops)
}

func (o *RingOrderer) cycleCost(order []int) float64 {
	sum := 0.0
	for i := 0; i < len(order); i++ {
		sum += o.edgeCost(order[i], order[(i+1)%len(order)])
	}
	return sum
}

// Order computes the ring order deterministically.
func (o *RingOrderer) Order() *RingOrder {
	P := o.P
	order := make([]int, 0, P)
	if o.opts.KeepGiven || o.Topo == nil || P <= 1 {
		for i := 0; i < P; i++ {
			order = append(order, i)
		}
	} else {
		order = append(order, 0)
	}
	if P > 1 && !o.opts.KeepGiven && o.Topo != nil {
		visited := make([]bool, P)
		visited[0] = true
		cur := 0
		for len(order) < P {
			best := -1
			bestCost := math.Inf(1)
			for j := 0; j < P; j++ {
				if visited[j] {
					continue
				}
				c := o.edgeCost(cur, j)
				if c < bestCost {
					bestCost = c
					best = j
				}
			}
			if best < 0 {
				for j := 0; j < P; j++ {
					if !visited[j] {
						best = j
						break
					}
				}
			}
			visited[best] = true
			order = append(order, best)
			cur = best
		}
		// 2-opt refinement on the closed cycle.
		for pass := 0; pass < o.opts.MaxTwoOptPasses; pass++ {
			improved := false
			// Rotate candidate start implicitly by allowing any segment reversal
			// that does not break the current start position ordering.
			for i := 1; i < P-1 && !improved; i++ {
				for j := i + 1; j < P; j++ {
					a, b := order[i-1], order[i]
					c, d := order[j], order[(j+1)%P]
					oldCost := o.edgeCost(a, b) + o.edgeCost(c, d)
					newCost := o.edgeCost(a, c) + o.edgeCost(b, d)
					if newCost+1e-12 < oldCost {
						for l, r := i, j; l < r; l, r = l+1, r-1 {
							order[l], order[r] = order[r], order[l]
						}
						improved = true
						break
					}
				}
			}
			if !improved {
				break
			}
		}
	}
	out := &RingOrder{
		Ranks:   make([]int, P),
		Devices: make([]string, P),
		Source:  "given",
	}
	if P > 1 && !o.opts.KeepGiven && o.Topo != nil {
		out.Source = "nearest-neighbor+2opt"
	}
	for i, pos := range order {
		out.Ranks[i] = o.Ranks[pos]
		out.Devices[i] = o.Devices[pos]
	}
	if P > 1 {
		out.Hops = make([]int, P)
		out.LatenciesNs = make([]float64, P)
		reachable := true
		for i := 0; i < P; i++ {
			info := o.router.Route(out.Devices[i], out.Devices[(i+1)%P])
			if o.Topo != nil && !info.Reachable {
				reachable = false
			}
			out.Hops[i] = info.Hops
			out.LatenciesNs[i] = info.LatencyNs
			out.TotalHops += info.Hops
			out.TotalLatencyNs += info.LatencyNs
			if info.Hops > out.MaxHops {
				out.MaxHops = info.Hops
			}
		}
		if o.Topo != nil && !reachable {
			out.Source = "disconnected"
		}
	}
	return out
}

// OrderRing is a convenience wrapper returning the ring order for ranks and
// devices on topo (devices may be nil to use the topology declaration order).
func OrderRing(topo *topology.TopologyGraph, ranks []int, devices []string, opts ...RingOrderOptions) (*RingOrder, error) {
	o := DefaultRingOrderOptions()
	if len(opts) > 0 {
		o = opts[0]
	}
	orderer, err := NewRingOrderer(topo, ranks, devices, o)
	if err != nil {
		return nil, err
	}
	return orderer.Order(), nil
}
