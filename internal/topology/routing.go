package topology

import (
	"container/heap"
	"fmt"
	"hash/fnv"
	"math"
	"sort"
	"strings"
)

// RoutingMetric selects the additive edge weight minimized by routing.
type RoutingMetric string

const (
	MetricLatency   RoutingMetric = "latency"
	MetricHops      RoutingMetric = "hops"
	MetricBandwidth RoutingMetric = "bandwidth"
)

// Path is one route through the topology. Links[i] connects Nodes[i] and
// Nodes[i+1]. BandwidthGBs is the bottleneck link capacity; LatencyNs is the
// sum of link latencies. BandwidthGGs is zero for a zero-hop path.
type Path struct {
	Src          string   `json:"src"`
	Dst          string   `json:"dst"`
	Nodes        []string `json:"nodes"`
	Links        []string `json:"links"`
	LatencyNs    float64  `json:"latency_ns"`
	BandwidthGBs float64  `json:"bandwidth_gbs"`
	Hops         int      `json:"hops"`
}

// Clone returns a deep copy of the path.
func (p Path) Clone() Path {
	out := p
	out.Nodes = append([]string(nil), p.Nodes...)
	out.Links = append([]string(nil), p.Links...)
	return out
}

// Key returns a deterministic canonical identifier of the path's node
// sequence.
func (p Path) Key() string { return strings.Join(p.Nodes, ">") }

// Fingerprint returns a deterministic canonical identifier including links,
// distinguishing parallel-link variants.
func (p Path) Fingerprint() string {
	return strings.Join(p.Nodes, ">") + "|" + strings.Join(p.Links, ">")
}

// adjEdge is one traversable directed arc derived from an active link.
type adjEdge struct {
	To           string
	LinkID       string
	Link         *PhysicalLink
	Cost         float64
	Latency      float64
	BandwidthGBs float64
}

// PathFinder holds a deterministic adjacency index over the active links of a
// topology graph. It is immutable after construction and safe for concurrent
// reads.
type PathFinder struct {
	Graph  *TopologyGraph
	Metric RoutingMetric
	adj    map[string][]adjEdge
	links  map[string]*PhysicalLink
}

// NewPathFinder builds an adjacency index using only active links and active
// switch nodes. Order of edges is deterministic (peer ID, link ID, cost).
func NewPathFinder(g *TopologyGraph, metric RoutingMetric) *PathFinder {
	if metric == "" {
		metric = MetricLatency
	}
	pf := &PathFinder{
		Graph:  g,
		Metric: metric,
		adj:    map[string][]adjEdge{},
		links:  map[string]*PhysicalLink{},
	}
	if g == nil {
		return pf
	}
	for _, d := range g.Devices {
		if d != nil {
			pf.adj[d.ID] = nil
		}
	}
	for _, s := range g.Switches {
		if s != nil {
			pf.adj[s.ID] = nil
		}
	}
	addArc := func(l *PhysicalLink, from, to string) {
		pf.adj[from] = append(pf.adj[from], adjEdge{
			To: to, LinkID: l.ID, Link: l,
			Cost:         edgeWeight(l, metric),
			Latency:      l.LatencyNs,
			BandwidthGBs: l.BandwidthGBs,
		})
		pf.links[l.ID] = l
	}
	for _, l := range g.Links {
		if l == nil || l.Down {
			continue
		}
		if g.NodeDown(l.Src) || g.NodeDown(l.Dst) {
			continue
		}
		// Endpoints must both exist and be active nodes.
		if _, ok := pf.adj[l.Src]; !ok {
			continue
		}
		if _, ok := pf.adj[l.Dst]; !ok {
			continue
		}
		addArc(l, l.Src, l.Dst)
		if !l.Directed {
			addArc(l, l.Dst, l.Src)
		}
	}
	for id := range pf.adj {
		edges := pf.adj[id]
		sort.SliceStable(edges, func(i, j int) bool {
			if edges[i].To != edges[j].To {
				return edges[i].To < edges[j].To
			}
			if edges[i].LinkID != edges[j].LinkID {
				return edges[i].LinkID < edges[j].LinkID
			}
			return edges[i].Cost < edges[j].Cost
		})
	}
	return pf
}

// edgeWeight maps a link to a non-negative additive routing cost. For
// MetricBandwidth the cost prefers higher-bandwidth links (1/TB/s scaled).
func edgeWeight(l *PhysicalLink, metric RoutingMetric) float64 {
	switch metric {
	case MetricHops:
		return 1
	case MetricBandwidth:
		if l.BandwidthGBs <= 0 {
			return math.Inf(1)
		}
		return 1e6 / l.BandwidthGBs
	default:
		return l.LatencyNs
	}
}

// ActiveNodes returns sorted IDs of nodes reachable in the active index.
func (pf *PathFinder) ActiveNodes() []string {
	if pf == nil {
		return nil
	}
	out := make([]string, 0, len(pf.adj))
	for id := range pf.adj {
		out = append(out, id)
	}
	sort.Strings(out)
	return out
}

// HasNode reports whether id is an active node in the index.
func (pf *PathFinder) HasNode(id string) bool {
	if pf == nil {
		return false
	}
	_, ok := pf.adj[id]
	return ok
}

type pqItem struct {
	node    string
	dist    float64
	hops    int
	pathKey string
	prev    string
	linkID  string
}

type pqHeap []pqItem

func (h pqHeap) Len() int { return len(h) }
func (h pqHeap) Less(i, j int) bool {
	di, dj := h[i].dist, h[j].dist
	if di != dj {
		if math.Abs(di-dj) > 1e-9*math.Max(1, math.Max(math.Abs(di), math.Abs(dj))) {
			return di < dj
		}
	}
	if h[i].hops != h[j].hops {
		return h[i].hops < h[j].hops
	}
	if h[i].node != h[j].node {
		return h[i].node < h[j].node
	}
	return h[i].pathKey < h[j].pathKey
}
func (h pqHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *pqHeap) Push(x any)   { *h = append(*h, x.(pqItem)) }
func (h *pqHeap) Pop() any {
	old := *h
	n := len(old)
	it := old[n-1]
	*h = old[:n-1]
	return it
}

type arcKey struct {
	from, to, linkID string
}

// dijkstra computes canonical shortest paths from src overriding the metric and
// optional restrictions. bestPath stores the canonical node sequence, used for
// deterministic lexicographic tie-breaking.
type dijkstraResult struct {
	dist    map[string]float64
	hops    map[string]int
	prev    map[string]string
	prevLnk map[string]string
	key     map[string]string
	reached map[string]bool
}

func (pf *PathFinder) dijkstra(src, dst string, metric RoutingMetric, bannedNodes map[string]bool, bannedArcs map[arcKey]bool) dijkstraResult {
	res := dijkstraResult{
		dist:    map[string]float64{},
		hops:    map[string]int{},
		prev:    map[string]string{},
		prevLnk: map[string]string{},
		key:     map[string]string{},
		reached: map[string]bool{},
	}
	if pf == nil || !pf.HasNode(src) || bannedNodes[src] {
		return res
	}
	if dst != "" && (bannedNodes[dst] || !pf.HasNode(dst)) {
		return res
	}
	const eps = 1e-9
	res.dist[src] = 0
	res.hops[src] = 0
	res.key[src] = src
	h := &pqHeap{{node: src, dist: 0, hops: 0, pathKey: src}}
	heap.Init(h)
	for h.Len() > 0 {
		it := heap.Pop(h).(pqItem)
		if it.node != src {
			if d, ok := res.dist[it.node]; !ok || math.Abs(d-it.dist) > eps || res.hops[it.node] != it.hops || res.key[it.node] != it.pathKey {
				continue
			}
		}
		res.reached[it.node] = true
		if dst != "" && it.node == dst {
			continue
		}
		for _, e := range pf.adj[it.node] {
			if e.To == it.node || bannedNodes[e.To] {
				continue
			}
			if bannedArcs != nil && bannedArcs[arcKey{it.node, e.To, e.LinkID}] {
				continue
			}
			cost := e.Cost
			if metric != "" {
				cost = edgeWeight(e.Link, metric)
			}
			if math.IsInf(cost, 1) || math.IsNaN(cost) {
				continue
			}
			nd := it.dist + cost
			nh := it.hops + 1
			nk := it.pathKey + "\x00" + e.To
			oldD, seen := res.dist[e.To]
			better := !seen
			if seen {
				if nd < oldD-eps*math.Max(1, math.Max(math.Abs(nd), math.Abs(oldD))) {
					better = true
				} else if math.Abs(nd-oldD) <= eps*math.Max(1, math.Max(math.Abs(nd), math.Abs(oldD))) {
					if nh < res.hops[e.To] {
						better = true
					} else if nh == res.hops[e.To] && nk < res.key[e.To] {
						better = true
					}
				}
			}
			if !better {
				continue
			}
			res.dist[e.To] = nd
			res.hops[e.To] = nh
			res.prev[e.To] = it.node
			res.prevLnk[e.To] = e.LinkID
			res.key[e.To] = nk
			heap.Push(h, pqItem{node: e.To, dist: nd, hops: nh, pathKey: nk, prev: it.node, linkID: e.LinkID})
		}
	}
	return res
}

func (pf *PathFinder) buildPath(src, dst string, res dijkstraResult) (Path, bool) {
	if _, ok := res.dist[dst]; !ok {
		return Path{}, false
	}
	nodesRev := []string{dst}
	linksRev := []string{}
	cur := dst
	for cur != src {
		p, ok := res.prev[cur]
		if !ok {
			return Path{}, false
		}
		lid, ok := res.prevLnk[cur]
		if !ok {
			return Path{}, false
		}
		nodesRev = append(nodesRev, p)
		linksRev = append(linksRev, lid)
		cur = p
	}
	nodes := make([]string, len(nodesRev))
	for i := range nodesRev {
		nodes[i] = nodesRev[len(nodesRev)-1-i]
	}
	links := make([]string, len(linksRev))
	for i := range linksRev {
		links[i] = linksRev[len(linksRev)-1-i]
	}
	return pf.makePath(src, dst, nodes, links), true
}

func (pf *PathFinder) makePath(src, dst string, nodes, links []string) Path {
	p := Path{Src: src, Dst: dst, Nodes: nodes, Links: links, Hops: len(links)}
	if len(links) == 0 {
		return p
	}
	bw := math.Inf(1)
	var lat float64
	for _, lid := range links {
		if l := pf.links[lid]; l != nil {
			lat += l.LatencyNs
			if l.BandwidthGBs < bw {
				bw = l.BandwidthGBs
			}
		}
	}
	p.LatencyNs = lat
	if math.IsInf(bw, 1) {
		bw = 0
	}
	p.BandwidthGBs = bw
	return p
}

func (pf *PathFinder) pathCost(p Path, metric RoutingMetric) float64 {
	if metric == MetricHops {
		return float64(p.Hops)
	}
	var total float64
	for _, lid := range p.Links {
		if l := pf.links[lid]; l != nil {
			total += edgeWeight(l, metric)
		}
	}
	return total
}

// ShortestPath returns the canonical minimum-cost path from src to dst.
func (pf *PathFinder) ShortestPath(src, dst string) (Path, error) {
	return pf.ShortestPathMetric(src, dst, pf.Metric)
}

// ShortestPathMetric returns the shortest path under an explicit metric.
func (pf *PathFinder) ShortestPathMetric(src, dst string, metric RoutingMetric) (Path, error) {
	if pf == nil || pf.Graph == nil {
		return Path{}, fmt.Errorf("nil path finder")
	}
	if src == "" || dst == "" {
		return Path{}, fmt.Errorf("source and destination must be non-empty")
	}
	if !pf.HasNode(src) || !pf.HasNode(dst) {
		return Path{}, fmt.Errorf("unknown or inactive topology node (src=%q dst=%q)", src, dst)
	}
	if src == dst {
		return Path{Src: src, Dst: dst, Nodes: []string{src}}, nil
	}
	res := pf.dijkstra(src, dst, metric, nil, nil)
	p, ok := pf.buildPath(src, dst, res)
	if !ok {
		return Path{}, fmt.Errorf("no route from %q to %q in topology %q", src, dst, pf.Graph.Name)
	}
	return p, nil
}

// DistanceMap returns shortest distances from src to every reachable node.
func (pf *PathFinder) DistanceMap(src string, metric RoutingMetric) map[string]float64 {
	out := map[string]float64{}
	if pf == nil || !pf.HasNode(src) {
		return out
	}
	res := pf.dijkstra(src, "", metric, nil, nil)
	for k, v := range res.dist {
		out[k] = v
	}
	return out
}

// HopDistanceMap returns shortest hop counts from src to every reachable node.
func (pf *PathFinder) HopDistanceMap(src string) map[string]int {
	out := map[string]int{}
	if pf == nil || !pf.HasNode(src) {
		return out
	}
	res := pf.dijkstra(src, "", MetricHops, nil, nil)
	for k, v := range res.hops {
		out[k] = v
	}
	return out
}

// KShortestPaths returns up to k loopless paths ordered by metric cost (default
// latency) using Yen's algorithm with deterministic tie-breaking. Parallel
// links are treated as distinct arcs.
func (pf *PathFinder) KShortestPaths(src, dst string, k int, metric RoutingMetric) ([]Path, error) {
	if pf == nil || pf.Graph == nil {
		return nil, fmt.Errorf("nil path finder")
	}
	if k <= 0 {
		return nil, fmt.Errorf("k must be positive")
	}
	if metric == "" {
		metric = pf.Metric
	}
	first, err := pf.ShortestPathMetric(src, dst, metric)
	if err != nil {
		return nil, err
	}
	accepted := []Path{first}
	acceptedFP := map[string]bool{first.Fingerprint(): true}
	type cand struct {
		path Path
		cost float64
		key  string
	}
	var B []cand
	inB := map[string]bool{}
	for len(accepted) < k {
		prev := accepted[len(accepted)-1]
		for i := 0; i < len(prev.Nodes)-1; i++ {
			spur := prev.Nodes[i]
			rootNodes := append([]string(nil), prev.Nodes[:i+1]...)
			rootLinks := append([]string(nil), prev.Links[:i]...)
			rootKey := strings.Join(rootNodes, "\x00")
			bannedArcs := map[arcKey]bool{}
			for _, q := range accepted {
				if len(q.Nodes) <= i {
					continue
				}
				prefix := strings.Join(q.Nodes[:i+1], "\x00")
				if prefix != rootKey {
					continue
				}
				from := q.Nodes[i]
				to := q.Nodes[i+1]
				linkID := q.Links[i]
				bannedArcs[arcKey{from, to, linkID}] = true
			}
			bannedNodes := map[string]bool{}
			for j := 0; j < i; j++ {
				bannedNodes[rootNodes[j]] = true
			}
			res := pf.dijkstra(spur, dst, metric, bannedNodes, bannedArcs)
			spurPath, ok := pf.buildPath(spur, dst, res)
			if !ok {
				continue
			}
			nodes := append([]string(nil), rootNodes[:len(rootNodes)-1]...)
			nodes = append(nodes, spurPath.Nodes...)
			links := append([]string(nil), rootLinks...)
			links = append(links, spurPath.Links...)
			candidatePath := pf.makePath(src, dst, nodes, links)
			fpKey := candidatePath.Fingerprint()
			if acceptedFP[fpKey] || inB[fpKey] {
				continue
			}
			B = append(B, cand{path: candidatePath, cost: pf.pathCost(candidatePath, metric), key: candidatePath.Key()})
			inB[fpKey] = true
		}
		if len(B) == 0 {
			break
		}
		sort.SliceStable(B, func(i, j int) bool {
			if math.Abs(B[i].cost-B[j].cost) > 1e-9*math.Max(1, math.Max(math.Abs(B[i].cost), math.Abs(B[j].cost))) {
				return B[i].cost < B[j].cost
			}
			if B[i].path.Hops != B[j].path.Hops {
				return B[i].path.Hops < B[j].path.Hops
			}
			if B[i].key != B[j].key {
				return B[i].key < B[j].key
			}
			return B[i].path.Fingerprint() < B[j].path.Fingerprint()
		})
		next := B[0]
		B = B[1:]
		delete(inB, next.path.Fingerprint())
		accepted = append(accepted, next.path)
		acceptedFP[next.path.Fingerprint()] = true
	}
	return accepted, nil
}

// ECMPPaths enumerates up to maxPaths equal-cost shortest paths under the
// finder's metric using a shortest-path DAG. The paths are ordered
// deterministically by node sequence.
func (pf *PathFinder) ECMPPaths(src, dst string, maxPaths int) ([]Path, error) {
	return pf.ECMPPathsMetric(src, dst, maxPaths, pf.Metric)
}

// ECMPPathsMetric enumerates equal-cost shortest paths under metric.
func (pf *PathFinder) ECMPPathsMetric(src, dst string, maxPaths int, metric RoutingMetric) ([]Path, error) {
	if pf == nil || pf.Graph == nil {
		return nil, fmt.Errorf("nil path finder")
	}
	if maxPaths <= 0 {
		maxPaths = 8
	}
	if metric == "" {
		metric = MetricLatency
	}
	if !pf.HasNode(src) || !pf.HasNode(dst) {
		return nil, fmt.Errorf("unknown or inactive topology node (src=%q dst=%q)", src, dst)
	}
	if src == dst {
		return []Path{{Src: src, Dst: dst, Nodes: []string{src}}}, nil
	}
	res := pf.dijkstra(src, "", metric, nil, nil)
	total, ok := res.dist[dst]
	if !ok {
		return nil, fmt.Errorf("no route from %q to %q in topology %q", src, dst, pf.Graph.Name)
	}
	const eps = 1e-9
	tol := eps * math.Max(1, math.Abs(total))
	var out []Path
	nodes := []string{src}
	links := []string{}
	onPath := map[string]bool{src: true}
	var dfs func(cur string)
	dfs = func(cur string) {
		if len(out) >= maxPaths {
			return
		}
		if cur == dst {
			out = append(out, pf.makePath(src, dst, append([]string(nil), nodes...), append([]string(nil), links...)))
			return
		}
		du, ok := res.dist[cur]
		if !ok {
			return
		}
		for _, e := range pf.adj[cur] {
			if onPath[e.To] {
				continue
			}
			dv, seen := res.dist[e.To]
			if !seen {
				continue
			}
			edgeCost := e.Cost
			if metric != "" {
				edgeCost = edgeWeight(e.Link, metric)
			}
			if math.Abs(du+edgeCost-dv) > tol {
				continue
			}
			// Must be possible to reach dst cost-optimally from e.To.
			if dv > total+tol {
				continue
			}
			onPath[e.To] = true
			nodes = append(nodes, e.To)
			links = append(links, e.LinkID)
			dfs(e.To)
			links = links[:len(links)-1]
			nodes = nodes[:len(nodes)-1]
			delete(onPath, e.To)
			if len(out) >= maxPaths {
				return
			}
		}
	}
	dfs(src)
	if len(out) == 0 {
		return nil, fmt.Errorf("no equal-cost route from %q to %q", src, dst)
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Hops != out[j].Hops {
			return out[i].Hops < out[j].Hops
		}
		return out[i].Key() < out[j].Key()
	})
	return out, nil
}

// HashFlowKey computes a deterministic FNV-1a 64-bit hash for ECMP selection.
func HashFlowKey(flowKey string) uint64 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(flowKey))
	return h.Sum64()
}

// SelectECMPPath deterministically picks one of the equal-cost paths from a
// flow key (5-tuple, request ID, or tensor name).
func SelectECMPPath(paths []Path, flowKey string) Path {
	if len(paths) == 0 {
		return Path{}
	}
	if len(paths) == 1 {
		return paths[0].Clone()
	}
	return paths[HashFlowKey(flowKey)%uint64(len(paths))].Clone()
}

// Package-level convenience wrappers.

// ShortestPath finds the latency-shortest path between src and dst.
func ShortestPath(g *TopologyGraph, src, dst string) (Path, error) {
	return NewPathFinder(g, MetricLatency).ShortestPath(src, dst)
}

// KShortestPaths returns up to k latency-ordered loopless paths.
func KShortestPaths(g *TopologyGraph, src, dst string, k int) ([]Path, error) {
	return NewPathFinder(g, MetricLatency).KShortestPaths(src, dst, k, MetricLatency)
}

// ECMPPaths returns up to maxPaths equal-cost latency-shortest paths.
func ECMPPaths(g *TopologyGraph, src, dst string, maxPaths int) ([]Path, error) {
	return NewPathFinder(g, MetricLatency).ECMPPaths(src, dst, maxPaths)
}

// RouteECMP hashes flowKey to pick one ECMP path deterministically.
func RouteECMP(g *TopologyGraph, src, dst, flowKey string, maxPaths int) (Path, error) {
	paths, err := ECMPPaths(g, src, dst, maxPaths)
	if err != nil {
		return Path{}, err
	}
	return SelectECMPPath(paths, flowKey), nil
}

// Reachable returns the set of active node IDs reachable from src using active
// links and switches (unweighted BFS, deterministic).
func Reachable(g *TopologyGraph, src string) []string {
	pf := NewPathFinder(g, MetricHops)
	if pf == nil || !pf.HasNode(src) {
		return nil
	}
	seen := map[string]bool{src: true}
	queue := []string{src}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, e := range pf.adj[cur] {
			if !seen[e.To] {
				seen[e.To] = true
				queue = append(queue, e.To)
			}
		}
	}
	out := make([]string, 0, len(seen))
	for id := range seen {
		out = append(out, id)
	}
	sort.Strings(out)
	return out
}

// ConnectedComponents partitions active nodes into connected components.
func ConnectedComponents(g *TopologyGraph) [][]string {
	pf := NewPathFinder(g, MetricHops)
	seen := map[string]bool{}
	var comps [][]string
	for _, id := range pf.ActiveNodes() {
		if seen[id] {
			continue
		}
		reach := Reachable(g, id)
		comp := make([]string, 0, len(reach))
		for _, r := range reach {
			if !seen[r] {
				seen[r] = true
				comp = append(comp, r)
			}
		}
		sort.Strings(comp)
		comps = append(comps, comp)
	}
	sort.SliceStable(comps, func(i, j int) bool {
		if len(comps[i]) != len(comps[j]) {
			return len(comps[i]) > len(comps[j])
		}
		return comps[i][0] < comps[j][0]
	})
	return comps
}

// IsConnected reports whether every active node is in one component.
func IsConnected(g *TopologyGraph) bool {
	return len(ConnectedComponents(g)) == 1
}
