package sim

import (
	"fmt"
	"math"
	"slices"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// FlowRequest describes one routed transfer to be scheduled on physical links.
type FlowRequest struct {
	ID        string
	Path      []string
	Bytes     float64
	StartNs   float64
	SrcRank   int
	DstRank   int
	SrcDevice string
	DstDevice string
	Round     int
	Channel   int
}

// HopTiming records the serialization and propagation of one link hop.
type HopTiming struct {
	LinkID        string  `json:"link_id"`
	StartNs       float64 `json:"start_ns"`
	EndNs         float64 `json:"end_ns"`
	ShareGBs      float64 `json:"share_gbs"`
	WaitNs        float64 `json:"wait_ns"`
	PropagationNs float64 `json:"propagation_ns"`
}

// FlowTiming is the end-to-end schedule of a single flow.
type FlowTiming struct {
	FlowID             string      `json:"flow_id"`
	StartNs            float64     `json:"start_ns"`
	EndNs              float64     `json:"end_ns"`
	TotalWaitNs        float64     `json:"total_wait_ns"`
	TotalPropagationNs float64     `json:"total_propagation_ns"`
	Round              int         `json:"round,omitempty"`
	SrcRank            int         `json:"src_rank"`
	DstRank            int         `json:"dst_rank"`
	Hops               []HopTiming `json:"hops,omitempty"`
}

// LinkStat is a read-only summary of one simulated physical link.
type LinkStat struct {
	ID           string  `json:"id"`
	BandwidthGBs float64 `json:"bandwidth_gbs"`
	LatencyNs    float64 `json:"latency_ns"`
	Throttle     float64 `json:"throttle"`
	Down         bool    `json:"down"`
	TotalBytes   float64 `json:"total_bytes"`
	Flows        int     `json:"flows"`
	PeakActive   int     `json:"peak_active"`
}

type loadSegment struct {
	start  float64
	end    float64
	active int
}

type linkState struct {
	id           string
	bandwidthGBs float64
	latencyNs    float64
	throttle     float64
	down         bool
	totalBytes   float64
	flows        int
	peakActive   int
	segments     []loadSegment
}

func (l *linkState) effectiveBW() float64 {
	return l.bandwidthGBs * l.throttle
}

func activeAt(segs []loadSegment, t float64) int {
	n := 0
	for _, s := range segs {
		if t >= s.start-1e-9 && t < s.end-1e-9 {
			n += s.active
		}
	}
	return n
}

// addLoad increments active flow count by k on [start,end], splitting and
// coalescing the piecewise-constant active-count timeline.
func addLoad(segs []loadSegment, start, end float64, k int) []loadSegment {
	if end <= start+1e-12 || k <= 0 {
		return segs
	}
	if len(segs) == 0 && end-start > 1e-9 {
		return []loadSegment{{start: start, end: end, active: k}}
	}
	bounds := make([]float64, 0, 2+2*len(segs))
	bounds = append(bounds, start, end)
	for _, s := range segs {
		if s.start > start+1e-9 && s.start < end-1e-9 {
			bounds = append(bounds, s.start)
		}
		if s.end > start+1e-9 && s.end < end-1e-9 {
			bounds = append(bounds, s.end)
		}
	}
	sort.Float64s(bounds)
	uniq := bounds[:0]
	for _, b := range bounds {
		if len(uniq) == 0 || b > uniq[len(uniq)-1]+1e-9 {
			uniq = append(uniq, b)
		}
	}
	out := make([]loadSegment, 0, len(segs)+len(uniq))
	for i := 0; i+1 < len(uniq); i++ {
		a, b := uniq[i], uniq[i+1]
		active := 0
		for _, s := range segs {
			if a >= s.start-1e-9 && b <= s.end+1e-9 {
				active += s.active
				break
			}
		}
		if a >= start-1e-9 && b <= end+1e-9 {
			active += k
		}
		if active > 0 {
			if len(out) > 0 && out[len(out)-1].active == active && math.Abs(out[len(out)-1].end-a) <= 1e-9 {
				out[len(out)-1].end = b
			} else {
				out = append(out, loadSegment{start: a, end: b, active: active})
			}
		}
	}
	return out
}

// LinkEngine manages finite-bandwidth links with fair-share serialization.
type LinkEngine struct {
	links map[string]*linkState
}

// NewLinkEngine registers every active link of topo (topo may be nil).
func NewLinkEngine(topo *topology.TopologyGraph) *LinkEngine {
	e := &LinkEngine{links: map[string]*linkState{}}
	if topo == nil {
		return e
	}
	for _, l := range topo.Links {
		if l == nil {
			continue
		}
		e.RegisterLink(l.ID, l.BandwidthGBs, l.LatencyNs)
		if l.Down || topo.NodeDown(l.Src) || topo.NodeDown(l.Dst) {
			e.SetLinkDown(l.ID, true)
		}
	}
	return e
}

// RegisterLink adds or replaces a link's capacity and propagation latency.
func (e *LinkEngine) RegisterLink(id string, bandwidthGBs, latencyNs float64) {
	if bandwidthGBs <= 0 {
		bandwidthGBs = 100
	}
	if latencyNs < 0 {
		latencyNs = 0
	}
	e.links[id] = &linkState{id: id, bandwidthGBs: bandwidthGBs, latencyNs: latencyNs, throttle: 1}
}

// SetThrottle scales a link's usable bandwidth (0.5 = half capacity).
func (e *LinkEngine) SetThrottle(id string, factor float64) {
	if l := e.links[id]; l != nil && factor > 0 && !math.IsNaN(factor) && !math.IsInf(factor, 0) {
		l.throttle = factor
	}
}

// SetLinkDown marks a link unavailable.
func (e *LinkEngine) SetLinkDown(id string, down bool) {
	if l := e.links[id]; l != nil {
		l.down = down
	}
}

// IsLinkDown reports whether id is down.
func (e *LinkEngine) IsLinkDown(id string) bool {
	if l := e.links[id]; l != nil {
		return l.down
	}
	return false
}

// ActiveFlows returns the number of flows transmitting on id at t.
func (e *LinkEngine) ActiveFlows(id string, t float64) int {
	if l := e.links[id]; l != nil {
		return activeAt(l.segments, t)
	}
	return 0
}

// LinkStats returns deterministic link summaries sorted by ID.
func (e *LinkEngine) LinkStats() []LinkStat {
	ids := make([]string, 0, len(e.links))
	for id := range e.links {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	out := make([]LinkStat, 0, len(ids))
	for _, id := range ids {
		l := e.links[id]
		out = append(out, LinkStat{
			ID: l.id, BandwidthGBs: l.bandwidthGBs, LatencyNs: l.latencyNs,
			Throttle: l.throttle, Down: l.down, TotalBytes: l.totalBytes,
			Flows: l.flows, PeakActive: l.peakActive,
		})
	}
	return out
}

type flowProgress struct {
	req     FlowRequest
	hopIdx  int
	arrival float64
	timing  FlowTiming
}

// Reserve schedules a single flow path.
func (e *LinkEngine) Reserve(req FlowRequest) (FlowTiming, error) {
	out, err := e.ReserveRound([]FlowRequest{req})
	if err != nil || len(out) == 0 {
		return FlowTiming{}, err
	}
	return out[0], nil
}

// ReserveRound schedules a batch of flows with fair-share bandwidth on every
// link. Flows arriving concurrently on the same link split its capacity
// equally; overlapping later flows reduce each other's instantaneous share.
func (e *LinkEngine) ReserveRound(reqs []FlowRequest) ([]FlowTiming, error) {
	n := len(reqs)
	if n == 0 {
		return []FlowTiming{}, nil
	}
	// Sort request indices instead of copying FlowRequest values, then reuse
	// this backing array as the active-flow index set.
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int {
		ra, rb := reqs[a], reqs[b]
		if ra.StartNs != rb.StartNs {
			if ra.StartNs < rb.StartNs {
				return -1
			}
			return 1
		}
		if ra.ID != rb.ID {
			if ra.ID < rb.ID {
				return -1
			}
			return 1
		}
		if ra.DstDevice < rb.DstDevice {
			return -1
		}
		if ra.DstDevice > rb.DstDevice {
			return 1
		}
		return 0
	})
	progress := make([]flowProgress, n)
	active := order
	for sortedIdx, origIdx := range order {
		req := reqs[origIdx]
		if req.Bytes < 0 || math.IsNaN(req.Bytes) || math.IsInf(req.Bytes, 0) {
			return nil, fmt.Errorf("flow %s has invalid bytes %v", req.ID, req.Bytes)
		}
		if req.StartNs < 0 || math.IsNaN(req.StartNs) || math.IsInf(req.StartNs, 0) {
			return nil, fmt.Errorf("flow %s has invalid start %v", req.ID, req.StartNs)
		}
		progress[sortedIdx] = flowProgress{
			req:     req,
			arrival: req.StartNs,
			timing: FlowTiming{
				FlowID: req.ID, StartNs: req.StartNs, EndNs: req.StartNs,
				Round: req.Round, SrcRank: req.SrcRank, DstRank: req.DstRank,
				Hops: make([]HopTiming, 0, len(req.Path)),
			},
		}
		active[sortedIdx] = sortedIdx
	}
	frontier := make([]int, 0, n)
	next := make([]int, 0, n)
	for len(active) > 0 {
		minArrival := progress[active[0]].arrival
		for _, idx := range active[1:] {
			if a := progress[idx].arrival; a < minArrival {
				minArrival = a
			}
		}
		// Gather all flows arriving at the current frontier.
		frontier = frontier[:0]
		next = next[:0]
		for _, idx := range active {
			if math.Abs(progress[idx].arrival-minArrival) <= 1e-6 {
				frontier = append(frontier, idx)
			} else {
				next = append(next, idx)
			}
		}
		slices.SortStableFunc(frontier, func(a, b int) int {
			pa, pb := &progress[a], &progress[b]
			li, lj := "", ""
			if pa.hopIdx < len(pa.req.Path) {
				li = pa.req.Path[pa.hopIdx]
			}
			if pb.hopIdx < len(pb.req.Path) {
				lj = pb.req.Path[pb.hopIdx]
			}
			if li != lj {
				if li < lj {
					return -1
				}
				return 1
			}
			if pa.req.ID < pb.req.ID {
				return -1
			}
			if pa.req.ID > pb.req.ID {
				return 1
			}
			return 0
		})
		// Group by link ID for fair-share allocation.
		for i := 0; i < len(frontier); {
			j := i + 1
			lid := progress[frontier[i]].req.Path[progress[frontier[i]].hopIdx]
			for j < len(frontier) {
				pj := &progress[frontier[j]]
				if pj.req.Path[pj.hopIdx] != lid {
					break
				}
				j++
			}
			l := e.links[lid]
			if l == nil {
				return nil, fmt.Errorf("unknown link %q", lid)
			}
			if l.down {
				return nil, fmt.Errorf("link %q is down", lid)
			}
			bw := l.effectiveBW()
			if bw <= 0 {
				return nil, fmt.Errorf("link %q has non-positive effective bandwidth", lid)
			}
			existing := activeAt(l.segments, minArrival)
			k := j - i
			share := bw / float64(existing+k)
			bytes := 0.0
			for g := i; g < j; g++ {
				bytes += progress[frontier[g]].req.Bytes
			}
			duration := 0.0
			if bytes > 0 {
				duration = (bytes / float64(k)) / share
			}
			start := minArrival
			end := start + duration
			wait := 0.0
			if bytes > 0 {
				wait = duration - (bytes/float64(k))/bw
				if wait < 0 {
					wait = 0
				}
			}
			l.segments = addLoad(l.segments, start, end, k)
			l.totalBytes += bytes
			l.flows += k
			if existing+k > l.peakActive {
				l.peakActive = existing + k
			}
			for g := i; g < j; g++ {
				idx := frontier[g]
				p := &progress[idx]
				p.timing.Hops = append(p.timing.Hops, HopTiming{
					LinkID: lid, StartNs: start, EndNs: end,
					ShareGBs: share, WaitNs: wait, PropagationNs: l.latencyNs,
				})
				p.timing.TotalWaitNs += wait
				p.timing.TotalPropagationNs += l.latencyNs
				p.hopIdx++
				p.arrival = end + l.latencyNs
				if p.hopIdx >= len(p.req.Path) {
					p.timing.EndNs = end
				} else {
					next = append(next, idx)
				}
			}
			i = j
		}
		active, next = next, active[:0]
	}
	out := make([]FlowTiming, n)
	for i := range progress {
		out[i] = progress[i].timing
	}
	return out, nil
}
