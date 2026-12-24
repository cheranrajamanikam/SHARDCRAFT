package topology

import (
	"fmt"
	"sort"
	"strconv"
)

// OversubscriptionReport summarizes Fat-Tree oversubscription from active
// link capacities grouped by the tier labels emitted by BuildFatTree.
type OversubscriptionReport struct {
	Topology           string             `json:"topology"`
	Rails              int                `json:"rails"`
	HostBandwidthGBs   float64            `json:"host_bandwidth_gbs"`
	FabricBandwidthGBs float64            `json:"fabric_bandwidth_gbs"`
	SpineBandwidthGBs  float64            `json:"spine_bandwidth_gbs"`
	Ratio              float64            `json:"ratio"`
	SpineRatio         float64            `json:"spine_ratio"`
	MinRatio           float64            `json:"min_ratio"`
	MaxRatio           float64            `json:"max_ratio"`
	NonBlocking        bool               `json:"non_blocking"`
	PerToRRatio        map[string]float64 `json:"per_tor_ratio"`
	PerRailRatio       map[int]float64    `json:"per_rail_ratio"`
}

// FatTreeOversubscriptionReport computes the host-downlink to ToR-uplink
// oversubscription ratio per ToR, across the whole fabric, and per rail plane.
// The aggregate Ratio is total active host-link bandwidth divided by total
// active ToR-to-aggregation bandwidth; SpineRatio is ToR-to-aggregation
// bandwidth divided by aggregation-to-spine bandwidth.
func FatTreeOversubscriptionReport(g *TopologyGraph) (OversubscriptionReport, error) {
	rep := OversubscriptionReport{
		PerToRRatio:  map[string]float64{},
		PerRailRatio: map[int]float64{},
		MinRatio:     0,
		MaxRatio:     0,
	}
	if g == nil {
		return rep, fmt.Errorf("nil topology graph")
	}
	if g.Kind != TopologyKindFatTree {
		return rep, fmt.Errorf("topology %q is not a fat-tree (kind=%q)", g.Name, g.Kind)
	}
	rep.Topology = g.Name
	rep.Rails = g.MetadataInt("rails")
	if rep.Rails <= 0 {
		rep.Rails = 1
	}
	hostLinks := map[string]float64{}
	torUplinks := map[string]float64{}
	railHost := map[int]float64{}
	railFabric := map[int]float64{}
	railSpine := map[int]float64{}
	parseRail := func(l *PhysicalLink) int {
		raw, ok := l.Labels["rail"]
		if !ok {
			return 0
		}
		n, err := strconv.Atoi(raw)
		if err != nil {
			return 0
		}
		return n
	}
	for _, l := range g.Links {
		if l == nil || l.Down || g.NodeDown(l.Src) || g.NodeDown(l.Dst) {
			continue
		}
		rail := parseRail(l)
		switch l.Labels["tier"] {
		case "host":
			rep.HostBandwidthGBs += l.BandwidthGBs
			railHost[rail] += l.BandwidthGBs
			tor := l.Dst
			if g.Device(l.Dst) != nil {
				tor = l.Src
			}
			hostLinks[tor] += l.BandwidthGBs
		case "tor-agg":
			rep.FabricBandwidthGBs += l.BandwidthGBs
			railFabric[rail] += l.BandwidthGBs
			tor := l.Src
			if g.Switch(l.Src) != nil && g.Switch(l.Src).Kind != FatTreeToRKind {
				tor = l.Dst
			}
			torUplinks[tor] += l.BandwidthGBs
		case "agg-spine":
			rep.SpineBandwidthGBs += l.BandwidthGBs
			railSpine[rail] += l.BandwidthGBs
		}
	}
	if rep.FabricBandwidthGBs > 0 {
		rep.Ratio = rep.HostBandwidthGBs / rep.FabricBandwidthGBs
	}
	if rep.SpineBandwidthGBs > 0 {
		rep.SpineRatio = rep.FabricBandwidthGBs / rep.SpineBandwidthGBs
	}
	tors := make([]string, 0, len(torUplinks))
	for id := range torUplinks {
		tors = append(tors, id)
	}
	sort.Strings(tors)
	first := true
	for _, id := range tors {
		if hostLinks[id] <= 0 || torUplinks[id] <= 0 {
			continue
		}
		r := hostLinks[id] / torUplinks[id]
		rep.PerToRRatio[id] = r
		if first || r < rep.MinRatio {
			rep.MinRatio = r
		}
		if first || r > rep.MaxRatio {
			rep.MaxRatio = r
		}
		first = false
	}
	for rail := 0; rail < rep.Rails; rail++ {
		if railFabric[rail] > 0 {
			rep.PerRailRatio[rail] = railHost[rail] / railFabric[rail]
		}
	}
	if rep.Rails <= 0 {
		rep.Rails = 1
	}
	rep.NonBlocking = rep.FabricBandwidthGBs > 0 && rep.SpineBandwidthGBs > 0 &&
		rep.Ratio <= 1.0+1e-9 && rep.SpineRatio <= 1.0+1e-9
	return rep, nil
}

// FatTreeOversubscription returns the aggregate host/fabric oversubscription
// ratio, or 0 when the topology is not a valid fat-tree.
func FatTreeOversubscription(g *TopologyGraph) float64 {
	rep, err := FatTreeOversubscriptionReport(g)
	if err != nil {
		return 0
	}
	return rep.Ratio
}

// FatTreeRailSubgraph returns a cloned topology restricted to one rail plane:
// every host, the spine/aggregation/ToR switches tagged with that rail, and
// all links tagged with that rail.
func FatTreeRailSubgraph(g *TopologyGraph, rail int) (*TopologyGraph, error) {
	if g == nil {
		return nil, fmt.Errorf("nil topology graph")
	}
	if g.Kind != TopologyKindFatTree {
		return nil, fmt.Errorf("topology %q is not a fat-tree (kind=%q)", g.Name, g.Kind)
	}
	rails := g.MetadataInt("rails")
	if rails <= 0 {
		rails = 1
	}
	if rail < 0 || rail >= rails {
		return nil, fmt.Errorf("rail %d out of range [0,%d)", rail, rails)
	}
	want := strconv.Itoa(rail)
	sub := &TopologyGraph{
		Name:     fmt.Sprintf("%s-rail%d", g.Name, rail),
		Kind:     g.Kind,
		Metadata: map[string]any{},
	}
	for k, v := range g.Metadata {
		sub.Metadata[k] = v
	}
	sub.Metadata["rails"] = 1
	sub.Metadata["rail"] = rail
	for _, d := range g.Devices {
		if d == nil {
			continue
		}
		cp := *d
		cp.Spec.Notes = append([]string(nil), d.Spec.Notes...)
		cp.Labels = cloneStringMap(d.Labels)
		sub.Devices = append(sub.Devices, &cp)
	}
	for _, sw := range g.Switches {
		if sw == nil || sw.Labels["rail"] != want {
			continue
		}
		cp := *sw
		cp.Labels = cloneStringMap(sw.Labels)
		sub.Switches = append(sub.Switches, &cp)
	}
	for _, l := range g.Links {
		if l == nil || l.Labels["rail"] != want {
			continue
		}
		cp := *l
		cp.Labels = cloneStringMap(l.Labels)
		sub.Links = append(sub.Links, &cp)
	}
	return sub, nil
}

// FatTreeRailForFlow deterministically selects a rail plane for a flow key
// using the same FNV-1a hashing used for ECMP path selection.
func FatTreeRailForFlow(flowKey string, rails int) int {
	if rails <= 0 {
		return 0
	}
	return int(HashFlowKey(flowKey) % uint64(rails))
}

// FatTreeFlowRoute describes a rail-aligned ECMP route for a flow.
type FatTreeFlowRoute struct {
	FlowKey        string `json:"flow_key"`
	Rail           int    `json:"rail"`
	Path           Path   `json:"path"`
	CandidatePaths int    `json:"candidate_paths"`
}

// RouteFatTreeFlow routes a flow between two hosts inside the rail plane
// selected by hashing flowKey, then selects one of the equal-cost shortest
// paths inside that plane by hashing the flow key again. This keeps all traffic
// for a flow on one rail and spreads flows across spines/aggregation switches.
func RouteFatTreeFlow(g *TopologyGraph, srcHost, dstHost, flowKey string) (FatTreeFlowRoute, error) {
	if g == nil {
		return FatTreeFlowRoute{}, fmt.Errorf("nil topology graph")
	}
	if g.Kind != TopologyKindFatTree {
		return FatTreeFlowRoute{}, fmt.Errorf("topology %q is not a fat-tree", g.Name)
	}
	rails := g.MetadataInt("rails")
	if rails <= 0 {
		rails = 1
	}
	if g.Device(srcHost) == nil || g.Device(dstHost) == nil {
		return FatTreeFlowRoute{}, fmt.Errorf("unknown fat-tree host (src=%q dst=%q)", srcHost, dstHost)
	}
	if flowKey == "" {
		flowKey = srcHost + "->" + dstHost
	}
	rail := FatTreeRailForFlow(flowKey, rails)
	sub, err := FatTreeRailSubgraph(g, rail)
	if err != nil {
		return FatTreeFlowRoute{}, err
	}
	pf := NewPathFinder(sub, MetricLatency)
	if srcHost == dstHost {
		p, err := pf.ShortestPath(srcHost, dstHost)
		if err != nil {
			return FatTreeFlowRoute{}, err
		}
		return FatTreeFlowRoute{FlowKey: flowKey, Rail: rail, Path: p, CandidatePaths: 1}, nil
	}
	const maxCandidates = 64
	paths, err := pf.ECMPPaths(srcHost, dstHost, maxCandidates)
	if err != nil {
		return FatTreeFlowRoute{}, err
	}
	chosen := SelectECMPPath(paths, flowKey+"|rail="+strconv.Itoa(rail))
	return FatTreeFlowRoute{FlowKey: flowKey, Rail: rail, Path: chosen, CandidatePaths: len(paths)}, nil
}

// FatTreeECMPRoute returns only the rail-aligned ECMP path for a flow.
func FatTreeECMPRoute(g *TopologyGraph, srcHost, dstHost, flowKey string) (Path, error) {
	r, err := RouteFatTreeFlow(g, srcHost, dstHost, flowKey)
	if err != nil {
		return Path{}, err
	}
	return r.Path, nil
}

// FatTreePathRail validates that every fabric/host link on a path belongs to
// the same rail plane and returns that rail index.
func FatTreePathRail(g *TopologyGraph, p Path) (int, error) {
	if g == nil {
		return -1, fmt.Errorf("nil topology graph")
	}
	if len(p.Links) == 0 {
		return -1, fmt.Errorf("path has no links")
	}
	rail := -1
	for _, lid := range p.Links {
		l := g.Link(lid)
		if l == nil {
			return -1, fmt.Errorf("path references unknown link %q", lid)
		}
		raw, ok := l.Labels["rail"]
		if !ok {
			return -1, fmt.Errorf("link %q has no rail label", lid)
		}
		n, err := strconv.Atoi(raw)
		if err != nil {
			return -1, fmt.Errorf("link %q has invalid rail label %q", lid, raw)
		}
		if rail == -1 {
			rail = n
		} else if rail != n {
			return -1, fmt.Errorf("path mixes rail planes %d and %d", rail, n)
		}
	}
	return rail, nil
}

// FatTreeLinkUtilization returns per-tier active link counts keyed by the link
// tier label ("host", "tor-agg", "agg-spine").
func FatTreeLinkUtilization(g *TopologyGraph) map[string]int {
	out := map[string]int{}
	if g == nil {
		return out
	}
	for _, l := range g.Links {
		if l == nil || l.Down {
			continue
		}
		out[l.Labels["tier"]]++
	}
	return out
}
