package topology

import (
	"fmt"
	"math"
	"sort"
	"strconv"
)

// Link degradation bookkeeping uses a label on the link so the original
// operating bandwidth can be restored without extra graph fields.
const origBandwidthLabel = "original_bandwidth_gbs"

// SetLinkDown marks a link up or down. Down links are ignored by PathFinder and
// routing engines.
func SetLinkDown(g *TopologyGraph, linkID string, down bool) error {
	if g == nil {
		return fmt.Errorf("nil topology graph")
	}
	l := g.Link(linkID)
	if l == nil {
		return fmt.Errorf("unknown link %q", linkID)
	}
	l.Down = down
	return nil
}

// FailLink takes a link offline.
func FailLink(g *TopologyGraph, linkID string) error { return SetLinkDown(g, linkID, true) }

// RestoreLink brings a failed link back online.
func RestoreLink(g *TopologyGraph, linkID string) error { return SetLinkDown(g, linkID, false) }

// DegradeLink reduces a live link's bandwidth (e.g., lane degradation or
// thermal throttling) while remembering its original capacity for restoration.
// The new bandwidth must be positive and no greater than the original capacity.
func DegradeLink(g *TopologyGraph, linkID string, bandwidthGBs float64) error {
	if g == nil {
		return fmt.Errorf("nil topology graph")
	}
	l := g.Link(linkID)
	if l == nil {
		return fmt.Errorf("unknown link %q", linkID)
	}
	if math.IsNaN(bandwidthGBs) || math.IsInf(bandwidthGBs, 0) || bandwidthGBs <= 0 {
		return fmt.Errorf("degraded bandwidth must be finite and positive, got %v", bandwidthGBs)
	}
	orig := l.BandwidthGBs
	if raw, ok := l.Labels[origBandwidthLabel]; ok {
		if parsed, err := strconv.ParseFloat(raw, 64); err == nil {
			orig = parsed
		}
	}
	if bandwidthGBs > orig+1e-9 {
		return fmt.Errorf("cannot degrade link %q above original bandwidth %.3f GB/s", linkID, orig)
	}
	if l.Labels == nil {
		l.Labels = map[string]string{}
	}
	if _, ok := l.Labels[origBandwidthLabel]; !ok {
		l.Labels[origBandwidthLabel] = strconv.FormatFloat(l.BandwidthGBs, 'g', -1, 64)
	}
	l.BandwidthGBs = bandwidthGBs
	return nil
}

// RestoreLinkBandwidth restores a degraded link's original capacity.
func RestoreLinkBandwidth(g *TopologyGraph, linkID string) error {
	if g == nil {
		return fmt.Errorf("nil topology graph")
	}
	l := g.Link(linkID)
	if l == nil {
		return fmt.Errorf("unknown link %q", linkID)
	}
	raw, ok := l.Labels[origBandwidthLabel]
	if !ok {
		return nil
	}
	orig, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return fmt.Errorf("link %q has invalid %s label %q", linkID, origBandwidthLabel, raw)
	}
	l.BandwidthGBs = orig
	delete(l.Labels, origBandwidthLabel)
	return nil
}

// RestoreAllFailures brings every failed switch and link back online and
// restores all degraded link bandwidths.
func RestoreAllFailures(g *TopologyGraph) {
	if g == nil {
		return
	}
	for _, sw := range g.Switches {
		if sw != nil {
			sw.Down = false
		}
	}
	for _, l := range g.Links {
		if l == nil {
			continue
		}
		l.Down = false
		if raw, ok := l.Labels[origBandwidthLabel]; ok {
			if orig, err := strconv.ParseFloat(raw, 64); err == nil {
				l.BandwidthGBs = orig
			}
			delete(l.Labels, origBandwidthLabel)
		}
	}
}

// SetSwitchDown marks a switch up or down. A down switch removes all paths
// transiting it; attached devices become unreachable unless another path
// exists.
func SetSwitchDown(g *TopologyGraph, switchID string, down bool) error {
	if g == nil {
		return fmt.Errorf("nil topology graph")
	}
	sw := g.Switch(switchID)
	if sw == nil {
		return fmt.Errorf("unknown switch %q", switchID)
	}
	sw.Down = down
	return nil
}

// FailSwitch takes a switch offline.
func FailSwitch(g *TopologyGraph, switchID string) error { return SetSwitchDown(g, switchID, true) }

// RestoreSwitch brings a failed switch back online.
func RestoreSwitch(g *TopologyGraph, switchID string) error { return SetSwitchDown(g, switchID, false) }

// ReroutePath computes a fresh shortest path between src and dst on the
// current (possibly degraded) graph.
func ReroutePath(g *TopologyGraph, src, dst string, metric RoutingMetric) (Path, error) {
	if metric == "" {
		metric = MetricLatency
	}
	return NewPathFinder(g, metric).ShortestPathMetric(src, dst, metric)
}

// FlowSpec defines a named flow tracked by a FailureEngine.
type FlowSpec struct {
	ID       string `json:"id"`
	Src      string `json:"src"`
	Dst      string `json:"dst"`
	FlowKey  string `json:"flow_key,omitempty"`
	MaxPaths int    `json:"max_paths,omitempty"`
}

// FlowState is the live routing state of one tracked flow.
type FlowState struct {
	FlowSpec
	Path         Path `json:"path"`
	Baseline     Path `json:"baseline"`
	Routed       bool `json:"routed"`
	Rerouted     bool `json:"rerouted"`
	Unreachable  bool `json:"unreachable"`
	RerouteCount int  `json:"reroute_count"`
}

// RouteReport summarizes a full flow-table recomputation.
type RouteReport struct {
	TotalFlows  int      `json:"total_flows"`
	Routed      int      `json:"routed"`
	Rerouted    int      `json:"rerouted"`
	Unreachable int      `json:"unreachable"`
	Changed     []string `json:"changed"`
}

// FailureEngine maintains a set of flows over a topology and recomputes their
// routes after live link degradation, link failures, or switch failures.
type FailureEngine struct {
	Graph  *TopologyGraph
	Metric RoutingMetric
	order  []string
	specs  map[string]FlowSpec
	states map[string]*FlowState
}

// NewFailureEngine creates a flow routing engine for g. Metric defaults to
// MetricLatency.
func NewFailureEngine(g *TopologyGraph, metric RoutingMetric) *FailureEngine {
	if metric == "" {
		metric = MetricLatency
	}
	return &FailureEngine{
		Graph:  g,
		Metric: metric,
		specs:  map[string]FlowSpec{},
		states: map[string]*FlowState{},
	}
}

// AddFlow registers a flow. IDs must be unique and endpoints must be devices
// in the graph.
func (e *FailureEngine) AddFlow(spec FlowSpec) error {
	if e == nil || e.Graph == nil {
		return fmt.Errorf("nil failure engine or graph")
	}
	if spec.ID == "" {
		return fmt.Errorf("flow must have an ID")
	}
	if _, dup := e.specs[spec.ID]; dup {
		return fmt.Errorf("duplicate flow ID %q", spec.ID)
	}
	if e.Graph.Device(spec.Src) == nil || e.Graph.Device(spec.Dst) == nil {
		return fmt.Errorf("flow %q references unknown device (src=%q dst=%q)", spec.ID, spec.Src, spec.Dst)
	}
	if spec.MaxPaths <= 0 && spec.FlowKey != "" {
		spec.MaxPaths = 8
	}
	e.specs[spec.ID] = spec
	e.order = append(e.order, spec.ID)
	return nil
}

func (e *FailureEngine) computePath(spec FlowSpec) (Path, error) {
	pf := NewPathFinder(e.Graph, e.Metric)
	if spec.FlowKey == "" || spec.MaxPaths <= 1 {
		return pf.ShortestPathMetric(spec.Src, spec.Dst, e.Metric)
	}
	paths, err := pf.ECMPPathsMetric(spec.Src, spec.Dst, spec.MaxPaths, e.Metric)
	if err != nil {
		return Path{}, err
	}
	return SelectECMPPath(paths, spec.FlowKey), nil
}

// ComputeAll recomputes every flow route against the current graph state.
// The first successful computation records the flow's baseline route.
func (e *FailureEngine) ComputeAll() RouteReport {
	rep := RouteReport{TotalFlows: len(e.order)}
	if e == nil || e.Graph == nil {
		return rep
	}
	for _, id := range e.order {
		spec := e.specs[id]
		st, existed := e.states[id]
		if !existed {
			st = &FlowState{FlowSpec: spec}
			e.states[id] = st
		}
		st.FlowSpec = spec
		prevPath := st.Path
		prevRouted := st.Routed
		prevUnreachable := st.Unreachable
		path, err := e.computePath(spec)
		changed := false
		if err != nil {
			if existed && prevRouted {
				changed = true
			}
			st.Routed = false
			st.Unreachable = true
			st.Path = Path{}
			st.Rerouted = false
		} else {
			st.Routed = true
			st.Unreachable = false
			st.Path = path
			if len(st.Baseline.Nodes) == 0 {
				st.Baseline = path.Clone()
			}
			if existed && (prevUnreachable || (prevRouted && prevPath.Fingerprint() != path.Fingerprint())) {
				changed = true
				st.RerouteCount++
			}
			st.Rerouted = len(st.Baseline.Nodes) > 0 && st.Baseline.Fingerprint() != path.Fingerprint()
		}
		if st.Routed {
			rep.Routed++
		} else {
			rep.Unreachable++
		}
		if st.Rerouted {
			rep.Rerouted++
		}
		if changed {
			rep.Changed = append(rep.Changed, id)
		}
	}
	sort.Strings(rep.Changed)
	return rep
}

// FailLink takes linkID down and recomputes every flow.
func (e *FailureEngine) FailLink(linkID string) (RouteReport, error) {
	if err := FailLink(e.Graph, linkID); err != nil {
		return RouteReport{}, err
	}
	return e.ComputeAll(), nil
}

// DegradeLink reduces linkID's bandwidth and recomputes every flow.
func (e *FailureEngine) DegradeLink(linkID string, bandwidthGBs float64) (RouteReport, error) {
	if err := DegradeLink(e.Graph, linkID, bandwidthGBs); err != nil {
		return RouteReport{}, err
	}
	return e.ComputeAll(), nil
}

// FailSwitch takes switchID down and recomputes every flow.
func (e *FailureEngine) FailSwitch(switchID string) (RouteReport, error) {
	if err := FailSwitch(e.Graph, switchID); err != nil {
		return RouteReport{}, err
	}
	return e.ComputeAll(), nil
}

// Restore clears all failures and degradations and recomputes every flow.
func (e *FailureEngine) Restore() (RouteReport, error) {
	if e == nil || e.Graph == nil {
		return RouteReport{}, fmt.Errorf("nil failure engine or graph")
	}
	RestoreAllFailures(e.Graph)
	return e.ComputeAll(), nil
}

// State returns a copy of a flow's current state.
func (e *FailureEngine) State(id string) (FlowState, bool) {
	if e == nil {
		return FlowState{}, false
	}
	st, ok := e.states[id]
	if !ok {
		return FlowState{}, false
	}
	return *st, true
}

// States returns all flow states in registration order.
func (e *FailureEngine) States() []FlowState {
	if e == nil {
		return nil
	}
	out := make([]FlowState, 0, len(e.order))
	for _, id := range e.order {
		if st, ok := e.states[id]; ok {
			out = append(out, *st)
		}
	}
	return out
}
