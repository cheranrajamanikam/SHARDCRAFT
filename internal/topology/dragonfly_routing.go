package topology

import (
	"fmt"
	"math"
	"sort"
	"strconv"
)

// DragonflyPolicy selects the Dragonfly routing algorithm.
type DragonflyPolicy string

const (
	DragonflyPolicyMinimal DragonflyPolicy = "minimal"
	DragonflyPolicyValiant DragonflyPolicy = "valiant"
)

// DragonflyRouteEngine routes host-to-host traffic over a Dragonfly topology
// using minimal or Valiant adaptive routing. It is immutable after
// construction and safe for concurrent reads.
type DragonflyRouteEngine struct {
	Graph           *TopologyGraph
	Groups          int
	RoutersPerGroup int
	HostsPerRouter  int
	routerIDs       map[[2]int]string
	hosts           map[string][3]int
	hostToRouter    map[string]string
}

// NewDragonflyRouteEngine builds a routing engine for a Dragonfly topology
// graph (including graphs produced by BuildDragonfly).
func NewDragonflyRouteEngine(g *TopologyGraph) (*DragonflyRouteEngine, error) {
	if g == nil {
		return nil, fmt.Errorf("nil topology graph")
	}
	e := &DragonflyRouteEngine{
		Graph:        g,
		routerIDs:    map[[2]int]string{},
		hosts:        map[string][3]int{},
		hostToRouter: map[string]string{},
	}
	maxGroup, maxRouter := -1, -1
	for _, sw := range g.Switches {
		if sw == nil {
			continue
		}
		if sw.Kind != DragonflyRouterKind && sw.Labels["tier"] != "router" && sw.Kind != "router" {
			continue
		}
		grp, okG := atoiLabel(sw.Labels, "group")
		if !okG {
			grp = sw.Domain
		}
		rtr, okR := atoiLabel(sw.Labels, "router")
		if !okR {
			rtr = sw.Rack
		}
		if grp < 0 || rtr < 0 {
			return nil, fmt.Errorf("dragonfly router %q has invalid group/router", sw.ID)
		}
		if _, dup := e.routerIDs[[2]int{grp, rtr}]; dup {
			return nil, fmt.Errorf("duplicate dragonfly router at group %d router %d", grp, rtr)
		}
		e.routerIDs[[2]int{grp, rtr}] = sw.ID
		if grp > maxGroup {
			maxGroup = grp
		}
		if rtr > maxRouter {
			maxRouter = rtr
		}
	}
	if len(e.routerIDs) == 0 {
		return nil, fmt.Errorf("topology %q has no dragonfly routers", g.Name)
	}
	e.Groups = maxGroup + 1
	e.RoutersPerGroup = maxRouter + 1
	if metaG := g.MetadataInt("groups"); metaG > e.Groups {
		e.Groups = metaG
	}
	if metaR := g.MetadataInt("routers_per_group"); metaR > e.RoutersPerGroup {
		e.RoutersPerGroup = metaR
	}
	for grp := 0; grp < e.Groups; grp++ {
		for rtr := 0; rtr < e.RoutersPerGroup; rtr++ {
			if _, ok := e.routerIDs[[2]int{grp, rtr}]; !ok {
				return nil, fmt.Errorf("dragonfly topology is missing router (group=%d, router=%d)", grp, rtr)
			}
		}
	}
	// Resolve each host's group/router/host index from its attached router.
	for _, d := range g.Devices {
		if d == nil {
			continue
		}
		routerID := ""
		for _, l := range g.Links {
			if l == nil || l.Down {
				continue
			}
			var other string
			if l.Src == d.ID {
				other = l.Dst
			} else if !l.Directed && l.Dst == d.ID {
				other = l.Src
			} else {
				continue
			}
			if g.Switch(other) != nil {
				if routerID == "" || other < routerID {
					routerID = other
				}
			}
		}
		if routerID == "" {
			return nil, fmt.Errorf("host device %q is not attached to a dragonfly router", d.ID)
		}
		sw := g.Switch(routerID)
		grp, okG := atoiLabel(sw.Labels, "group")
		if !okG {
			grp = sw.Domain
		}
		rtr, okR := atoiLabel(sw.Labels, "router")
		if !okR {
			rtr = sw.Rack
		}
		hostIdx, okH := atoiLabel(d.Labels, "host")
		if !okH {
			hostIdx = d.Tray
		}
		e.hosts[d.ID] = [3]int{grp, rtr, hostIdx}
		e.hostToRouter[d.ID] = routerID
		if hostIdx+1 > e.HostsPerRouter {
			e.HostsPerRouter = hostIdx + 1
		}
	}
	if metaH := g.MetadataInt("hosts_per_router"); metaH > e.HostsPerRouter {
		e.HostsPerRouter = metaH
	}
	if len(e.hosts) == 0 {
		return nil, fmt.Errorf("topology %q has no dragonfly hosts", g.Name)
	}
	return e, nil
}

func atoiLabel(labels map[string]string, key string) (int, bool) {
	if labels == nil {
		return 0, false
	}
	raw, ok := labels[key]
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(raw)
	if err != nil {
		return 0, false
	}
	return n, true
}

// RouterID returns the switch ID for a group/router coordinate.
func (e *DragonflyRouteEngine) RouterID(group, router int) (string, error) {
	id, ok := e.routerIDs[[2]int{group, router}]
	if !ok {
		return "", fmt.Errorf("unknown dragonfly router (group=%d, router=%d)", group, router)
	}
	return id, nil
}

// HostLocation returns the (group, router, host) location of a host device.
func (e *DragonflyRouteEngine) HostLocation(hostID string) ([3]int, error) {
	loc, ok := e.hosts[hostID]
	if !ok {
		return [3]int{}, fmt.Errorf("unknown dragonfly host %q", hostID)
	}
	return loc, nil
}

// IntermediateGroup deterministically selects an intermediate group for
// Valiant routing that differs from both srcGroup and dstGroup.
func (e *DragonflyRouteEngine) IntermediateGroup(srcGroup, dstGroup int, flowKey string) (int, error) {
	if srcGroup < 0 || srcGroup >= e.Groups || dstGroup < 0 || dstGroup >= e.Groups {
		return -1, fmt.Errorf("group out of range (src=%d dst=%d groups=%d)", srcGroup, dstGroup, e.Groups)
	}
	cands := make([]int, 0, e.Groups)
	for grp := 0; grp < e.Groups; grp++ {
		if grp != srcGroup && grp != dstGroup {
			cands = append(cands, grp)
		}
	}
	if len(cands) == 0 {
		return -1, fmt.Errorf("no intermediate group available between groups %d and %d", srcGroup, dstGroup)
	}
	if flowKey == "" {
		flowKey = fmt.Sprintf("%d-%d", srcGroup, dstGroup)
	}
	return cands[HashFlowKey(flowKey)%uint64(len(cands))], nil
}

// buildPath resolves the sequence of active links between consecutive nodes.
func (e *DragonflyRouteEngine) buildNodeSequencePath(src, dst string, seq []string) (Path, error) {
	if src == dst {
		return Path{Src: src, Dst: dst, Nodes: []string{src}}, nil
	}
	// Collapse consecutive duplicate router IDs (for R=1 cases).
	nodes := make([]string, 0, len(seq))
	for _, id := range seq {
		if id == "" {
			continue
		}
		if len(nodes) > 0 && nodes[len(nodes)-1] == id {
			continue
		}
		nodes = append(nodes, id)
	}
	if len(nodes) < 2 {
		return Path{}, fmt.Errorf("degenerate dragonfly route %q -> %q", src, dst)
	}
	links := make([]string, 0, len(nodes)-1)
	bw := math.Inf(1)
	var latency float64
	for i := 0; i+1 < len(nodes); i++ {
		a, b := nodes[i], nodes[i+1]
		link := findActiveLinkBetween(e.Graph, a, b)
		if link == nil {
			return Path{}, fmt.Errorf("no active dragonfly link between %q and %q", a, b)
		}
		// Avoid immediate link reuse when a loopless alternative sequence
		// exists; callers construct loopless sequences.
		links = append(links, link.ID)
		latency += link.LatencyNs
		if link.BandwidthGBs < bw {
			bw = link.BandwidthGBs
		}
	}
	if math.IsInf(bw, 1) {
		bw = 0
	}
	return Path{Src: src, Dst: dst, Nodes: nodes, Links: links, LatencyNs: latency, BandwidthGBs: bw, Hops: len(links)}, nil
}

// MinimalRoute computes the minimal-hop Dragonfly path between two hosts:
// local-only within a group, one global link across groups, with at most one
// local hop before the global hop and one local hop after it.
func (e *DragonflyRouteEngine) MinimalRoute(srcHost, dstHost string) (Path, error) {
	sl, ok := e.hosts[srcHost]
	if !ok {
		return Path{}, fmt.Errorf("unknown dragonfly host %q", srcHost)
	}
	dl, ok := e.hosts[dstHost]
	if !ok {
		return Path{}, fmt.Errorf("unknown dragonfly host %q", dstHost)
	}
	gS, rS := sl[0], sl[1]
	gD, rD := dl[0], dl[1]
	srcRouter, _ := e.RouterID(gS, rS)
	dstRouter, _ := e.RouterID(gD, rD)
	seq := []string{srcHost, srcRouter}
	if gS == gD {
		if rS != rD {
			seq = append(seq, dstRouter)
		}
		seq = append(seq, dstHost)
	} else {
		lateralSrc, _ := e.RouterID(gS, rD)
		seq = append(seq, lateralSrc)
		seq = append(seq, dstRouter)
		seq = append(seq, dstHost)
	}
	return e.buildNodeSequencePath(srcHost, dstHost, seq)
}

// ValiantRoute computes a Valiant adaptive route: inter-group traffic transits
// an intermediate group chosen deterministically by hashing flowKey, using two
// distinct global optical links to spread load across the global fabric. For
// intra-group traffic, or when fewer than three groups exist, Valiant routing
// falls back to the minimal route (local traffic never leaves its group).
func (e *DragonflyRouteEngine) ValiantRoute(srcHost, dstHost, flowKey string) (Path, error) {
	sl, ok := e.hosts[srcHost]
	if !ok {
		return Path{}, fmt.Errorf("unknown dragonfly host %q", srcHost)
	}
	dl, ok := e.hosts[dstHost]
	if !ok {
		return Path{}, fmt.Errorf("unknown dragonfly host %q", dstHost)
	}
	gS, rS := sl[0], sl[1]
	gD, rD := dl[0], dl[1]
	if e.Groups < 3 || gS == gD {
		return e.MinimalRoute(srcHost, dstHost)
	}
	mid, err := e.IntermediateGroup(gS, gD, flowKey)
	if err != nil {
		return e.MinimalRoute(srcHost, dstHost)
	}
	srcRouter, _ := e.RouterID(gS, rS)
	dstRouter, _ := e.RouterID(gD, rD)
	midIn, _ := e.RouterID(mid, rS)
	midOut, _ := e.RouterID(mid, rD)
	seq := []string{srcHost, srcRouter, midIn}
	if rS != rD {
		seq = append(seq, midOut)
	}
	seq = append(seq, dstRouter, dstHost)
	return e.buildNodeSequencePath(srcHost, dstHost, seq)
}

// Route dispatches to the selected Dragonfly routing policy.
func (e *DragonflyRouteEngine) Route(srcHost, dstHost string, policy DragonflyPolicy, flowKey string) (Path, error) {
	switch policy {
	case "", DragonflyPolicyMinimal:
		return e.MinimalRoute(srcHost, dstHost)
	case DragonflyPolicyValiant:
		return e.ValiantRoute(srcHost, dstHost, flowKey)
	default:
		return Path{}, fmt.Errorf("unknown dragonfly routing policy %q", policy)
	}
}

// DragonflyPathGlobalHops counts optical inter-group links used by a path.
func DragonflyPathGlobalHops(g *TopologyGraph, p Path) int {
	if g == nil {
		return 0
	}
	n := 0
	for _, lid := range p.Links {
		if l := g.Link(lid); l != nil && l.Kind == LinkKindOptical {
			n++
		}
	}
	return n
}

// DragonflyPathLocalHops counts intra-group (non-optical) fabric links used by
// a path, excluding host attachment links.
func DragonflyPathLocalHops(g *TopologyGraph, p Path) int {
	if g == nil {
		return 0
	}
	n := 0
	for _, lid := range p.Links {
		l := g.Link(lid)
		if l != nil && l.Kind == LinkKindDragonflyMesh && l.Labels["role"] == "local" {
			n++
		}
	}
	return n
}

// SortedGroups returns all group indices.
func (e *DragonflyRouteEngine) SortedGroups() []int {
	out := make([]int, e.Groups)
	for i := range out {
		out[i] = i
	}
	sort.Ints(out)
	return out
}
