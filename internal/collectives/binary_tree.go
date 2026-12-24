package collectives

import (
	"fmt"
	"math"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// TreeEdge is one parent->child edge of a logical collective tree together
// with the physical path selected for it.
type TreeEdge struct {
	ID           string   `json:"id"`
	ParentSlot   int      `json:"parent_slot"`
	ChildSlot    int      `json:"child_slot"`
	ParentPos    int      `json:"parent_pos"`
	ChildPos     int      `json:"child_pos"`
	ParentRank   int      `json:"parent_rank"`
	ChildRank    int      `json:"child_rank"`
	ParentDevice string   `json:"parent_device"`
	ChildDevice  string   `json:"child_device"`
	Links        []string `json:"links,omitempty"`
	Hops         int      `json:"hops"`
	LatencyNs    float64  `json:"latency_ns"`
}

// BinaryTree is a balanced binary spanning tree over participating ranks.
// Parent, Children, and Depth are indexed by participant position (the index
// in Ranks/Devices). Tree slots use the classic heap layout: slot 0 is the
// root and slot i has parent (i-1)/2.
type BinaryTree struct {
	ID             string            `json:"id"`
	Kind           string            `json:"kind"`
	Ranks          []int             `json:"ranks"`
	Devices        []string          `json:"devices"`
	OrderRanks     []int             `json:"order_ranks"`
	OrderDevices   []string          `json:"order_devices"`
	OrderPositions []int             `json:"order_positions"`
	RootPos        int               `json:"root_pos"`
	RootRank       int               `json:"root_rank"`
	Parent         []int             `json:"parent"`
	Children       [][]int           `json:"children"`
	Depth          []int             `json:"depth"`
	Levels         [][]int           `json:"levels"`
	Edges          []TreeEdge        `json:"edges"`
	Height         int               `json:"height"`
	MaxHops        int               `json:"max_hops"`
	TotalLatencyNs float64           `json:"total_latency_ns"`
	LinkSet        []string          `json:"link_set,omitempty"`
	Metadata       map[string]string `json:"metadata,omitempty"`
}

// NumNodes returns the number of ranks in the tree.
func (t *BinaryTree) NumNodes() int {
	if t == nil {
		return 0
	}
	return len(t.Ranks)
}

// NodesAtDepth returns participant positions at the given depth.
func (t *BinaryTree) NodesAtDepth(depth int) []int {
	if t == nil || depth < 0 || depth >= len(t.Levels) {
		return nil
	}
	return append([]int(nil), t.Levels[depth]...)
}

// EdgeForChild returns the edge whose child is childPos, or nil.
func (t *BinaryTree) EdgeForChild(childPos int) *TreeEdge {
	if t == nil {
		return nil
	}
	for i := range t.Edges {
		if t.Edges[i].ChildPos == childPos {
			return &t.Edges[i]
		}
	}
	return nil
}

// LinkOverlap returns the number of physical links shared by two trees.
func LinkOverlap(a, b *BinaryTree) int {
	if a == nil || b == nil {
		return 0
	}
	set := make(map[string]bool, len(a.LinkSet))
	for _, l := range a.LinkSet {
		set[l] = true
	}
	n := 0
	for _, l := range b.LinkSet {
		if set[l] {
			n++
		}
	}
	return n
}

// TreeOptions controls balanced tree construction.
type TreeOptions struct {
	ID         string
	Metric     topology.RoutingMetric
	OrderMode  string // locality, given, reverse, alternate, rotate
	RootPos    int
	AvoidLinks map[string]bool
	FromTree   *BinaryTree
}

// DefaultTreeOptions returns deterministic build options.
func DefaultTreeOptions() TreeOptions {
	return TreeOptions{Metric: topology.MetricLatency, OrderMode: "locality"}
}

// BuildBalancedBinaryTree builds a balanced heap-shaped tree over ranks and
// devices, routing every logical edge through physical links.
func BuildBalancedBinaryTree(topo *topology.TopologyGraph, ranks []int, devices []string, options ...TreeOptions) (*BinaryTree, error) {
	opts := DefaultTreeOptions()
	if len(options) > 0 {
		opts = options[0]
	}
	if opts.Metric == "" {
		opts.Metric = topology.MetricLatency
	}
	if len(ranks) == 0 {
		return nil, fmt.Errorf("binary tree requires at least one rank")
	}
	seenRank := map[int]bool{}
	for _, r := range ranks {
		if r < 0 {
			return nil, fmt.Errorf("negative rank %d", r)
		}
		if seenRank[r] {
			return nil, fmt.Errorf("duplicate rank %d", r)
		}
		seenRank[r] = true
	}
	devs := append([]string(nil), devices...)
	if len(devs) == 0 {
		if topo == nil || len(topo.Devices) < len(ranks) {
			return nil, fmt.Errorf("binary tree has no devices and topology cannot supply %d", len(ranks))
		}
		devs = make([]string, len(ranks))
		for i := range devs {
			devs[i] = topo.Devices[i].ID
		}
	}
	if len(devs) != len(ranks) {
		return nil, fmt.Errorf("binary tree got %d devices for %d ranks", len(devs), len(ranks))
	}
	seenDev := map[string]bool{}
	for i, d := range devs {
		if d == "" {
			return nil, fmt.Errorf("empty device for rank %d", ranks[i])
		}
		if seenDev[d] {
			return nil, fmt.Errorf("duplicate device %q in tree", d)
		}
		seenDev[d] = true
		if topo != nil && topo.Device(d) == nil {
			return nil, fmt.Errorf("device %q not found in topology %q", d, topo.Name)
		}
	}
	orderPos := buildTreeOrder(topo, ranks, devs, opts)
	if len(orderPos) != len(ranks) {
		return nil, fmt.Errorf("tree order has %d positions, want %d", len(orderPos), len(ranks))
	}
	if opts.RootPos > 0 && opts.RootPos < len(orderPos) {
		// Rotate the heap order so the requested participant is the root.
		rotate := make([]int, 0, len(orderPos))
		rotate = append(rotate, orderPos[opts.RootPos])
		for i, p := range orderPos {
			if i != opts.RootPos {
				rotate = append(rotate, p)
			}
		}
		orderPos = rotate
	}
	P := len(ranks)
	if opts.ID == "" {
		opts.ID = "tree"
	}
	blocked := opts.AvoidLinks
	if len(blocked) == 0 && opts.FromTree != nil {
		blocked = make(map[string]bool, len(opts.FromTree.LinkSet))
		for _, l := range opts.FromTree.LinkSet {
			blocked[l] = true
		}
	}
	router := NewDeviceRouter(topo, opts.Metric)
	tree := &BinaryTree{
		ID:             opts.ID,
		Kind:           "balanced-binary-tree",
		Ranks:          append([]int(nil), ranks...),
		Devices:        append([]string(nil), devs...),
		OrderPositions: append([]int(nil), orderPos...),
		OrderRanks:     make([]int, P),
		OrderDevices:   make([]string, P),
		Parent:         make([]int, P),
		Children:       make([][]int, P),
		Depth:          make([]int, P),
		Metadata:       map[string]string{},
	}
	for i, pos := range orderPos {
		tree.OrderRanks[i] = ranks[pos]
		tree.OrderDevices[i] = devs[pos]
		tree.Parent[i] = -1
	}
	tree.RootPos = orderPos[0]
	tree.RootRank = ranks[tree.RootPos]
	tree.Parent[tree.RootPos] = -1
	tree.Depth[tree.RootPos] = 0
	linkSet := map[string]bool{}
	blockedEdges := 0
	for slot := 1; slot < P; slot++ {
		parentSlot := (slot - 1) / 2
		parentPos := orderPos[parentSlot]
		childPos := orderPos[slot]
		edge := TreeEdge{
			ID:           fmt.Sprintf("%s-edge-%02d", opts.ID, slot),
			ParentSlot:   parentSlot,
			ChildSlot:    slot,
			ParentPos:    parentPos,
			ChildPos:     childPos,
			ParentRank:   ranks[parentPos],
			ChildRank:    ranks[childPos],
			ParentDevice: devs[parentPos],
			ChildDevice:  devs[childPos],
		}
		var info RouteInfo
		if topo != nil && len(blocked) > 0 {
			info = routeAvoidingLinks(topo, edge.ParentDevice, edge.ChildDevice, blocked, opts.Metric)
		} else {
			info = router.Route(edge.ParentDevice, edge.ChildDevice)
		}
		if topo != nil && !info.Reachable {
			if len(blocked) > 0 {
				blockedEdges++
				info = router.Route(edge.ParentDevice, edge.ChildDevice)
			}
			if !info.Reachable {
				return nil, fmt.Errorf("tree edge %d->%d (%s -> %s) is unreachable", edge.ParentRank, edge.ChildRank, edge.ParentDevice, edge.ChildDevice)
			}
		}
		edge.Links = append([]string(nil), info.Links...)
		edge.Hops = info.Hops
		edge.LatencyNs = info.LatencyNs
		tree.Edges = append(tree.Edges, edge)
		tree.Parent[childPos] = parentPos
		tree.Children[parentPos] = append(tree.Children[parentPos], childPos)
		tree.Depth[childPos] = tree.Depth[parentPos] + 1
		if tree.Depth[childPos] > tree.Height {
			tree.Height = tree.Depth[childPos]
		}
		if edge.Hops > tree.MaxHops {
			tree.MaxHops = edge.Hops
		}
		tree.TotalLatencyNs += edge.LatencyNs
		for _, l := range edge.Links {
			linkSet[l] = true
		}
	}
	tree.Levels = make([][]int, tree.Height+1)
	for _, pos := range orderPos {
		d := tree.Depth[pos]
		tree.Levels[d] = append(tree.Levels[d], pos)
	}
	tree.LinkSet = make([]string, 0, len(linkSet))
	for l := range linkSet {
		tree.LinkSet = append(tree.LinkSet, l)
	}
	sort.Strings(tree.LinkSet)
	tree.Metadata["order_mode"] = opts.OrderMode
	tree.Metadata["edge_count"] = fmt.Sprintf("%d", len(tree.Edges))
	tree.Metadata["avoid_fallbacks"] = fmt.Sprintf("%d", blockedEdges)
	tree.Metadata["link_count"] = fmt.Sprintf("%d", len(tree.LinkSet))
	return tree, nil
}

func buildTreeOrder(topo *topology.TopologyGraph, ranks []int, devices []string, opts TreeOptions) []int {
	P := len(ranks)
	given := make([]int, P)
	for i := range given {
		given[i] = i
	}
	mode := opts.OrderMode
	if mode == "" {
		mode = "locality"
	}
	switch mode {
	case "given":
		return given
	case "reverse":
		for i, j := 0, P-1; i < j; i, j = i+1, j-1 {
			given[i], given[j] = given[j], given[i]
		}
		return given
	case "rotate":
		shift := P / 2
		out := make([]int, P)
		for i := range out {
			out[i] = (i + shift) % P
		}
		return out
	case "locality":
		if topo != nil && P > 1 {
			order, err := OrderRing(topo, ranks, devices, RingOrderOptions{Metric: opts.Metric, MaxTwoOptPasses: 4})
			if err == nil && order.Source != "disconnected" {
				posByRank := make(map[int]int, P)
				for i, r := range ranks {
					posByRank[r] = i
				}
				out := make([]int, 0, P)
				for _, r := range order.Ranks {
					out = append(out, posByRank[r])
				}
				if len(out) == P {
					return out
				}
			}
		}
		return given
	default:
		return given
	}
}

type routeQueueEdge struct {
	to     string
	linkID string
	cost   float64
	lat    float64
	bw     float64
}

// routeAvoidingLinks finds a deterministic shortest route while ignoring the
// blocked physical link IDs. If every route is blocked it returns an
// unreachable RouteInfo.
func routeAvoidingLinks(topo *topology.TopologyGraph, src, dst string, blocked map[string]bool, metric topology.RoutingMetric) RouteInfo {
	info := RouteInfo{Src: src, Dst: dst}
	if topo == nil || topo.Device(src) == nil || topo.Device(dst) == nil {
		return info
	}
	if src == dst {
		info.Reachable = true
		return info
	}
	if metric == "" {
		metric = topology.MetricLatency
	}
	adj := map[string][]routeQueueEdge{}
	nodes := map[string]bool{}
	for _, d := range topo.Devices {
		if d != nil {
			nodes[d.ID] = true
		}
	}
	for _, s := range topo.Switches {
		if s != nil {
			nodes[s.ID] = true
		}
	}
	add := func(l *topology.PhysicalLink, from, to string) {
		bw := l.BandwidthGBs
		if bw <= 0 {
			bw = math.Inf(1)
		}
		cost := l.LatencyNs
		switch metric {
		case topology.MetricHops:
			cost = 1
		case topology.MetricBandwidth:
			if l.BandwidthGBs <= 0 {
				cost = math.Inf(1)
			} else {
				cost = 1e6 / l.BandwidthGBs
			}
		}
		adj[from] = append(adj[from], routeQueueEdge{to: to, linkID: l.ID, cost: cost, lat: l.LatencyNs, bw: bw})
	}
	for _, l := range topo.Links {
		if l == nil || l.Down || blocked[l.ID] {
			continue
		}
		if topo.NodeDown(l.Src) || topo.NodeDown(l.Dst) || !nodes[l.Src] || !nodes[l.Dst] {
			continue
		}
		add(l, l.Src, l.Dst)
		if !l.Directed {
			add(l, l.Dst, l.Src)
		}
	}
	for id := range adj {
		edges := adj[id]
		sort.SliceStable(edges, func(i, j int) bool {
			if edges[i].to != edges[j].to {
				return edges[i].to < edges[j].to
			}
			return edges[i].linkID < edges[j].linkID
		})
	}
	dist := map[string]float64{src: 0}
	prev := map[string]string{}
	prevLink := map[string]string{}
	prevLat := map[string]float64{}
	prevBottleneck := map[string]float64{src: math.Inf(1)}
	visited := map[string]bool{}
	for {
		cur := ""
		best := math.Inf(1)
		ids := make([]string, 0, len(dist))
		for id := range dist {
			if !visited[id] {
				ids = append(ids, id)
			}
		}
		sort.Strings(ids)
		for _, id := range ids {
			if d := dist[id]; d < best-1e-12 || (math.Abs(d-best) <= 1e-12 && cur == "") {
				best = d
				cur = id
			}
		}
		if cur == "" {
			break
		}
		if cur == dst {
			break
		}
		visited[cur] = true
		for _, e := range adj[cur] {
			if visited[e.to] {
				continue
			}
			nd := dist[cur] + e.cost
			od, ok := dist[e.to]
			if !ok || nd < od-1e-12 {
				dist[e.to] = nd
				prev[e.to] = cur
				prevLink[e.to] = e.linkID
				prevLat[e.to] = prevLat[cur] + e.lat
				prevBottleneck[e.to] = math.Min(prevBottleneck[cur], e.bw)
			}
		}
	}
	if _, ok := dist[dst]; !ok {
		return info
	}
	links := []string{}
	for cur := dst; cur != src; cur = prev[cur] {
		links = append(links, prevLink[cur])
	}
	for i, j := 0, len(links)-1; i < j; i, j = i+1, j-1 {
		links[i], links[j] = links[j], links[i]
	}
	info.Reachable = true
	info.Links = links
	info.Hops = len(links)
	info.LatencyNs = prevLat[dst]
	if bw := prevBottleneck[dst]; !math.IsInf(bw, 0) {
		info.BandwidthGBs = bw
	}
	return info
}
