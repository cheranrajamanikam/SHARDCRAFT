package topology

import (
	"math"
	"sort"
)

// BisectionCut identifies the best physical bisection found and its capacity.
type BisectionCut struct {
	Method              string   `json:"method"`
	BandwidthGBs        float64  `json:"bandwidth_gbs"`
	CutLinkBandwidthGBs float64  `json:"cut_link_bandwidth_gbs"`
	SideCapacityGBs     float64  `json:"side_capacity_gbs"`
	CutLinks            int      `json:"cut_links"`
	Side0               []string `json:"side0,omitempty"`
	Side1               []string `json:"side1,omitempty"`
}

// TopologyMetrics summarizes diameter, bisection bandwidth, connectivity, and
// link capacity for a topology graph.
type TopologyMetrics struct {
	Name                  string       `json:"name"`
	Kind                  string       `json:"kind"`
	TotalDevices          int          `json:"total_devices"`
	TotalSwitches         int          `json:"total_switches"`
	TotalLinks            int          `json:"total_links"`
	ActiveLinks           int          `json:"active_links"`
	Connected             bool         `json:"connected"`
	ComponentCount        int          `json:"component_count"`
	DiameterHops          int          `json:"diameter_hops"`
	DiameterNs            float64      `json:"diameter_ns"`
	AverageHops           float64      `json:"average_hops"`
	AverageLatencyNs      float64      `json:"average_latency_ns"`
	FarthestPair          [2]string    `json:"farthest_pair"`
	AggregateBandwidthGBs float64      `json:"aggregate_bandwidth_gbs"`
	DeviceBandwidthGBs    float64      `json:"device_bandwidth_gbs"`
	AverageLinkBandwidth  float64      `json:"average_link_bandwidth_gbs"`
	BisectionBandwidthGBs float64      `json:"bisection_bandwidth_gbs"`
	Bisection             BisectionCut `json:"bisection"`
	LinksPerDevice        float64      `json:"links_per_device"`
	MinLinksPerDevice     int          `json:"min_links_per_device"`
	MaxLinksPerDevice     int          `json:"max_links_per_device"`
	DiameterLatencyPath   Path         `json:"diameter_latency_path,omitempty"`
}

// AnalyzeTopology computes deterministic physical metrics for g. Empty or
// disconnected graphs report Connected=false; diameter/Average values are
// computed over reachable device pairs.
func AnalyzeTopology(g *TopologyGraph) TopologyMetrics {
	m := TopologyMetrics{}
	if g == nil {
		return m
	}
	m.Name = g.Name
	m.Kind = g.Kind
	m.TotalDevices = len(g.Devices)
	m.TotalSwitches = len(g.Switches)
	m.TotalLinks = len(g.Links)
	var agg float64
	var deviceBW float64
	deviceInc := map[string]bool{}
	for _, l := range g.Links {
		if l == nil || l.Down {
			continue
		}
		m.ActiveLinks++
		agg += l.BandwidthGBs
		if g.Device(l.Src) != nil || g.Device(l.Dst) != nil {
			deviceBW += l.BandwidthGBs
		}
		if g.Device(l.Src) != nil {
			deviceInc[l.Src] = true
		}
		if g.Device(l.Dst) != nil {
			deviceInc[l.Dst] = true
		}
	}
	m.AggregateBandwidthGBs = agg
	m.DeviceBandwidthGBs = deviceBW
	if m.ActiveLinks > 0 {
		m.AverageLinkBandwidth = agg / float64(m.ActiveLinks)
	}
	comps := ConnectedComponents(g)
	m.ComponentCount = len(comps)
	m.Connected = len(comps) == 1
	for _, d := range g.Devices {
		if d == nil {
			continue
		}
		deg := g.Degree(d.ID)
		if m.MinLinksPerDevice == 0 || deg < m.MinLinksPerDevice {
			m.MinLinksPerDevice = deg
		}
		if deg > m.MaxLinksPerDevice {
			m.MaxLinksPerDevice = deg
		}
	}
	if len(g.Devices) > 0 {
		m.LinksPerDevice = float64(m.ActiveLinks) * 2.0 / float64(len(g.Devices))
	}

	// Diameter and pairwise averages across active devices (using reachable
	// pairs only in disconnected graphs).
	pfLat := NewPathFinder(g, MetricLatency)
	pfHops := NewPathFinder(g, MetricHops)
	var deviceIDs []string
	for _, d := range g.Devices {
		if d != nil && pfLat.HasNode(d.ID) {
			deviceIDs = append(deviceIDs, d.ID)
		}
	}
	sort.Strings(deviceIDs)
	var sumLat, sumHops float64
	var pairs int
	for _, src := range deviceIDs {
		dLat := pfLat.DistanceMap(src, MetricLatency)
		dHop := pfHops.DistanceMap(src, MetricHops)
		for _, dst := range deviceIDs {
			if src >= dst {
				continue
			}
			l, ok := dLat[dst]
			if !ok {
				continue
			}
			h := dHop[dst]
			sumLat += l
			sumHops += float64(h)
			pairs++
			better := false
			if int(math.Round(h)) > m.DiameterHops {
				better = true
			} else if int(math.Round(h)) == m.DiameterHops && l > m.DiameterNs {
				better = true
			}
			if better {
				m.DiameterHops = int(math.Round(h))
				m.DiameterNs = l
				m.FarthestPair = [2]string{src, dst}
				if p, err := pfLat.ShortestPath(src, dst); err == nil {
					m.DiameterLatencyPath = p
				}
			}
		}
	}
	if pairs > 0 {
		m.AverageLatencyNs = sumLat / float64(pairs)
		m.AverageHops = sumHops / float64(pairs)
	}

	// Bisection over compute devices.
	m.Bisection = findBisection(g)
	m.BisectionBandwidthGBs = m.Bisection.BandwidthGBs
	return m
}

// BisectionBandwidth returns the analyzed physical bisection bandwidth in GB/s.
func BisectionBandwidth(g *TopologyGraph) float64 {
	return AnalyzeTopology(g).BisectionBandwidthGBs
}

// Diameter returns the hop diameter over active devices and the max shortest
// latency.
func Diameter(g *TopologyGraph) (int, float64) {
	m := AnalyzeTopology(g)
	return m.DiameterHops, m.DiameterNs
}

// findBisection evaluates deterministic candidate partitions of devices and
// assigns switches to the side holding the majority of their neighbors. The
// reported bisection bandwidth is min(crossing link capacity, injection
// capacity of one side), matching the physical property that a cut cannot move
// more bytes per second than the endpoints attached to one side can inject.
func findBisection(g *TopologyGraph) BisectionCut {
	var devices []*ChipNode
	for _, d := range g.Devices {
		if d != nil && !nodeSwitchDown(g, d.ID) {
			devices = append(devices, d)
		}
	}
	if len(devices) < 2 {
		return BisectionCut{Method: "none"}
	}
	sort.SliceStable(devices, func(i, j int) bool { return devices[i].ID < devices[j].ID })
	half := len(devices) / 2

	type candidate struct {
		method string
		// side1 map: device ID -> bool (true means side B)
		side map[string]bool
	}
	var cands []candidate
	mk := func(method string, order []*ChipNode) {
		side := map[string]bool{}
		for i := half; i < len(order); i++ {
			side[order[i].ID] = true
		}
		cands = append(cands, candidate{method: method, side: side})
	}
	// Index-based split (topology declaration order).
	mk("device-index", devices)

	// Coordinate splits along each axis; ties broken by ID.
	for ai, axisName := range []string{"x", "y", "z"} {
		order := append([]*ChipNode(nil), devices...)
		sort.SliceStable(order, func(i, j int) bool {
			ci, cj := coordComponent(order[i].Coord, ai), coordComponent(order[j].Coord, ai)
			if ci != cj {
				return ci < cj
			}
			return order[i].ID < order[j].ID
		})
		mk("coord-"+axisName, order)
	}

	// Domain/pod/rack rail-aware split.
	order := append([]*ChipNode(nil), devices...)
	sort.SliceStable(order, func(i, j int) bool {
		if order[i].Domain != order[j].Domain {
			return order[i].Domain < order[j].Domain
		}
		if order[i].Rack != order[j].Rack {
			return order[i].Rack < order[j].Rack
		}
		return order[i].ID < order[j].ID
	})
	mk("domain-order", order)

	// Graph BFS half split from the smallest active device ID.
	pf := NewPathFinder(g, MetricHops)
	start := devices[0].ID
	visited := map[string]bool{start: true}
	devSeen := map[string]bool{}
	var bfsOrder []string
	if g.Device(start) != nil {
		devSeen[start] = true
	}
	queue := []string{start}
	for len(queue) > 0 && len(devSeen) < len(devices) {
		cur := queue[0]
		queue = queue[1:]
		for _, e := range pf.adj[cur] {
			if visited[e.To] {
				continue
			}
			visited[e.To] = true
			queue = append(queue, e.To)
			if g.Device(e.To) != nil && !devSeen[e.To] {
				devSeen[e.To] = true
				bfsOrder = append(bfsOrder, e.To)
			}
		}
	}
	if len(bfsOrder) > 0 {
		devMap := map[string]*ChipNode{}
		for _, d := range g.Devices {
			if d != nil {
				devMap[d.ID] = d
			}
		}
		var ordered []*ChipNode
		ordered = append(ordered, devMap[start])
		for _, id := range bfsOrder {
			if id != start && devMap[id] != nil {
				ordered = append(ordered, devMap[id])
			}
		}
		// Append any disconnected devices sorted by ID.
		if len(ordered) < len(devices) {
			in := map[string]bool{}
			for _, d := range ordered {
				in[d.ID] = true
			}
			var rest []*ChipNode
			for _, d := range devices {
				if !in[d.ID] {
					rest = append(rest, d)
				}
			}
			ordered = append(ordered, rest...)
		}
		mk("graph-bfs", ordered)
	}

	best := BisectionCut{Method: "none"}
	bestScore := -1.0
	bestTie := ""
	for _, c := range cands {
		cut := scoreBisection(g, c.side, c.method)
		if cut.BandwidthGBs > bestScore+1e-9 || (math.Abs(cut.BandwidthGBs-bestScore) <= 1e-9 && (bestTie == "" || cut.Method < bestTie)) {
			best = cut
			bestScore = cut.BandwidthGBs
			bestTie = cut.Method
		}
	}
	return best
}

func coordComponent(v Vec3, axis int) float64 {
	switch axis {
	case 0:
		return v.X
	case 1:
		return v.Y
	default:
		return v.Z
	}
}

func nodeSwitchDown(g *TopologyGraph, id string) bool {
	if s := g.Switch(id); s != nil {
		return s.Down
	}
	return false
}

// scoreBisection assigns switches to the majority side of their active device
// neighbors, then sums crossing link capacities and each side's incident link
// capacity (counting links incident to devices once per side).
func scoreBisection(g *TopologyGraph, deviceSide map[string]bool, method string) BisectionCut {
	side := map[string]bool{}
	for id, s := range deviceSide {
		side[id] = s
	}
	// Initialize switches by majority of directly attached devices.
	switches := make([]*SwitchNode, 0, len(g.Switches))
	for _, sw := range g.Switches {
		if sw == nil || sw.Down {
			continue
		}
		switches = append(switches, sw)
	}
	sort.SliceStable(switches, func(i, j int) bool { return switches[i].ID < switches[j].ID })
	// Build active neighbor list for switches.
	neighbors := map[string][]string{}
	for _, l := range g.Links {
		if l == nil || l.Down {
			continue
		}
		if g.NodeDown(l.Src) || g.NodeDown(l.Dst) {
			continue
		}
		neighbors[l.Src] = append(neighbors[l.Src], l.Dst)
		if !l.Directed {
			neighbors[l.Dst] = append(neighbors[l.Dst], l.Src)
		}
	}
	for _, sw := range switches {
		var a, b int
		for _, nb := range neighbors[sw.ID] {
			if g.Device(nb) == nil {
				continue
			}
			if side[nb] {
				b++
			} else {
				a++
			}
		}
		side[sw.ID] = b > a
	}
	// Iterative majority label propagation for switch layers.
	for iter := 0; iter < 4; iter++ {
		changed := false
		for _, sw := range switches {
			var a, b int
			for _, nb := range neighbors[sw.ID] {
				if side[nb] {
					b++
				} else {
					a++
				}
			}
			if a == b {
				continue
			}
			ns := b > a
			if ns != side[sw.ID] {
				side[sw.ID] = ns
				changed = true
			}
		}
		if !changed {
			break
		}
	}
	cut := BisectionCut{Method: method}
	// Cross links.
	for _, l := range g.Links {
		if l == nil || l.Down || g.NodeDown(l.Src) || g.NodeDown(l.Dst) {
			continue
		}
		srcSW, dstSW := g.Switch(l.Src) != nil, g.Switch(l.Dst) != nil
		if g.Device(l.Src) == nil && !srcSW {
			continue
		}
		if g.Device(l.Dst) == nil && !dstSW {
			continue
		}
		if side[l.Src] != side[l.Dst] {
			cut.CutLinks++
			cut.CutLinkBandwidthGBs += l.BandwidthGBs
		}
	}
	// Injection capacity for each side: sum of active links incident to
	// devices on that side, each link counted once.
	side0Links := map[string]float64{}
	side1Links := map[string]float64{}
	for _, l := range g.Links {
		if l == nil || l.Down || g.NodeDown(l.Src) || g.NodeDown(l.Dst) {
			continue
		}
		srcDev, dstDev := g.Device(l.Src) != nil, g.Device(l.Dst) != nil
		if !srcDev && !dstDev {
			continue
		}
		if srcDev {
			if side[l.Src] {
				side1Links[l.ID] = l.BandwidthGBs
			} else {
				side0Links[l.ID] = l.BandwidthGBs
			}
		}
		if dstDev {
			if side[l.Dst] {
				side1Links[l.ID] = l.BandwidthGBs
			} else {
				side0Links[l.ID] = l.BandwidthGBs
			}
		}
	}
	var cap0, cap1 float64
	for _, bw := range side0Links {
		cap0 += bw
	}
	for _, bw := range side1Links {
		cap1 += bw
	}
	cut.SideCapacityGBs = math.Min(cap0, cap1)
	// Cross switch-fabric traffic must traverse at least one access link on
	// each side, so cap by the smaller side's injection capacity.
	if cap0 < cut.CutLinkBandwidthGBs || cap1 < cut.CutLinkBandwidthGBs {
		cut.BandwidthGBs = math.Min(cut.CutLinkBandwidthGBs, cut.SideCapacityGBs)
	} else {
		cut.BandwidthGBs = cut.CutLinkBandwidthGBs
	}
	// Record side membership sorted.
	var s0, s1 []string
	for _, d := range g.Devices {
		if d == nil {
			continue
		}
		if side[d.ID] {
			s1 = append(s1, d.ID)
		} else {
			s0 = append(s0, d.ID)
		}
	}
	sort.Strings(s0)
	sort.Strings(s1)
	cut.Side0 = s0
	cut.Side1 = s1
	return cut
}
