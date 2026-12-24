package topology

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

// TorusCoord is a 3D torus coordinate. For a 2D or 1D torus the unused
// dimensions have size 1 and coordinate 0.
type TorusCoord [3]int

// TorusStep is one hop of a dimension-order torus route.
type TorusStep struct {
	Axis      int        `json:"axis"`
	AxisName  string     `json:"axis_name"`
	Direction int        `json:"direction"`
	Coord     TorusCoord `json:"coord"`
	Index     int        `json:"index"`
	Wrapped   bool       `json:"wrapped"`
}

// TorusRouter implements dimension-order X-then-Y-then-Z wrap-around routing.
type TorusRouter struct {
	Dims      [3]int
	AxisNames [3]string
}

// NewTorusRouter creates a router for the given dimensions. Non-positive
// dimensions are treated as 1.
func NewTorusRouter(dims [3]int) *TorusRouter {
	for i := range dims {
		if dims[i] <= 0 {
			dims[i] = 1
		}
	}
	return &TorusRouter{Dims: dims, AxisNames: [3]string{"x", "y", "z"}}
}

// TorusRouterFromGraph extracts a TorusRouter from a topology graph carrying
// dims_x/dims_y/dims_z metadata (as produced by BuildIronwood3DTorus).
func TorusRouterFromGraph(g *TopologyGraph) (*TorusRouter, error) {
	if g == nil {
		return nil, fmt.Errorf("nil topology graph")
	}
	dx := g.MetadataInt("dims_x")
	dy := g.MetadataInt("dims_y")
	dz := g.MetadataInt("dims_z")
	if dx <= 0 || dy <= 0 || dz <= 0 {
		if dims := g.MetadataInts("dims"); len(dims) == 3 {
			dx, dy, dz = dims[0], dims[1], dims[2]
		}
	}
	if dx <= 0 || dy <= 0 || dz <= 0 {
		return nil, fmt.Errorf("topology %q has no torus dimensions metadata", g.Name)
	}
	return NewTorusRouter([3]int{dx, dy, dz}), nil
}

// Normalize wraps a coordinate into the torus bounds.
func (r *TorusRouter) Normalize(c TorusCoord) TorusCoord {
	out := c
	for i := 0; i < 3; i++ {
		d := r.Dims[i]
		if d <= 0 {
			d = 1
		}
		out[i] = ((c[i] % d) + d) % d
	}
	return out
}

// IndexOf returns the linear index (x fastest, then y, then z) of coord.
func (r *TorusRouter) IndexOf(c TorusCoord) int {
	c = r.Normalize(c)
	return c[0] + c[1]*r.Dims[0] + c[2]*r.Dims[0]*r.Dims[1]
}

// CoordOf returns the coordinate for a linear index.
func (r *TorusRouter) CoordOf(index int) TorusCoord {
	dx, dy, dz := r.Dims[0], r.Dims[1], r.Dims[2]
	total := dx * dy * dz
	if total <= 0 {
		return TorusCoord{}
	}
	if index < 0 {
		index = ((index % total) + total) % total
	}
	if index >= total {
		index = index % total
	}
	xy := dx * dy
	z := index / xy
	rem := index % xy
	y := rem / dx
	x := rem % dx
	return TorusCoord{x, y, z}
}

// NumNodes returns the product of dimensions.
func (r *TorusRouter) NumNodes() int {
	return r.Dims[0] * r.Dims[1] * r.Dims[2]
}

// PerAxisHops returns the minimal hop count along each dimension between src
// and dst accounting for wrap-around.
func (r *TorusRouter) PerAxisHops(src, dst TorusCoord) [3]int {
	src = r.Normalize(src)
	dst = r.Normalize(dst)
	var hops [3]int
	for i := 0; i < 3; i++ {
		d := r.Dims[i]
		if d <= 1 {
			continue
		}
		delta := (dst[i] - src[i] + d) % d
		if delta > d-delta {
			delta = d - delta
		}
		hops[i] = delta
	}
	return hops
}

// HopDistance returns the minimal dimension-order hop count between src and dst.
func (r *TorusRouter) HopDistance(src, dst TorusCoord) int {
	hops := r.PerAxisHops(src, dst)
	return hops[0] + hops[1] + hops[2]
}

// Route computes the deterministic dimension-order X -> Y -> Z path from src
// to dst. The returned steps exclude the source and include the destination;
// an identical source and destination yields an empty slice. On even-sized
// dimensions an antipodal axis difference of dim/2 is resolved in the positive
// direction.
func (r *TorusRouter) Route(src, dst TorusCoord) []TorusStep {
	src = r.Normalize(src)
	dst = r.Normalize(dst)
	cur := src
	var steps []TorusStep
	for axis := 0; axis < 3; axis++ {
		dim := r.Dims[axis]
		if dim <= 1 {
			continue
		}
		delta := (dst[axis] - cur[axis] + dim) % dim
		if delta == 0 {
			continue
		}
		dir := 1
		hops := delta
		if delta > dim-delta {
			dir = -1
			hops = dim - delta
		}
		// If delta == dim-delta (antipodal even dimension) keep dir=+1 as the
		// deterministic tie-break.
		for h := 0; h < hops; h++ {
			prev := cur[axis]
			if dir > 0 {
				cur[axis] = (prev + 1) % dim
			} else {
				cur[axis] = (prev - 1 + dim) % dim
			}
			wrapped := (dir > 0 && prev == dim-1 && cur[axis] == 0) ||
				(dir < 0 && prev == 0 && cur[axis] == dim-1)
			steps = append(steps, TorusStep{
				Axis:      axis,
				AxisName:  r.AxisNames[axis],
				Direction: dir,
				Coord:     cur,
				Index:     r.IndexOf(cur),
				Wrapped:   wrapped,
			})
		}
	}
	return steps
}

// RouteIndices routes between two linear indices.
func (r *TorusRouter) RouteIndices(srcIdx, dstIdx int) []TorusStep {
	return r.Route(r.CoordOf(srcIdx), r.CoordOf(dstIdx))
}

// WrapCount returns how many wrap-around crossings the dimension-order route
// makes.
func (r *TorusRouter) WrapCount(src, dst TorusCoord) int {
	n := 0
	for _, st := range r.Route(src, dst) {
		if st.Wrapped {
			n++
		}
	}
	return n
}

// RouteString renders a route in the form "x+1,y-1,z+1" using coordinate
// steps (useful for routing tables and debugging).
func (r *TorusRouter) RouteString(src, dst TorusCoord) string {
	steps := r.Route(src, dst)
	if len(steps) == 0 {
		return ""
	}
	parts := make([]string, len(steps))
	for i, st := range steps {
		sign := "+"
		if st.Direction < 0 {
			sign = "-"
		}
		parts[i] = st.AxisName + sign + "1"
	}
	return strings.Join(parts, ",")
}

// TorusRouteOnGraph computes the dimension-order wrap-around path between two
// device IDs in a 3D torus topology graph (such as Ironwood). Each device's
// linear Index selects its coordinate. When parallel links exist between two
// nodes the active link with the lexicographically smallest ID is used, and
// down links are skipped.
func TorusRouteOnGraph(g *TopologyGraph, srcID, dstID string) (Path, error) {
	if g == nil {
		return Path{}, fmt.Errorf("nil topology graph")
	}
	router, err := TorusRouterFromGraph(g)
	if err != nil {
		return Path{}, err
	}
	src := g.Device(srcID)
	dst := g.Device(dstID)
	if src == nil {
		return Path{}, fmt.Errorf("unknown torus device %q", srcID)
	}
	if dst == nil {
		return Path{}, fmt.Errorf("unknown torus device %q", dstID)
	}
	total := router.NumNodes()
	if src.Index < 0 || src.Index >= total || dst.Index < 0 || dst.Index >= total {
		return Path{}, fmt.Errorf("device index out of torus bounds (%d, %d, total=%d)", src.Index, dst.Index, total)
	}
	if src.ID == dst.ID {
		return Path{Src: src.ID, Dst: dst.ID, Nodes: []string{src.ID}}, nil
	}
	byIndex := make(map[int]string, len(g.Devices))
	for _, d := range g.Devices {
		if d != nil {
			byIndex[d.Index] = d.ID
		}
	}
	steps := router.RouteIndices(src.Index, dst.Index)
	nodes := make([]string, 0, len(steps)+1)
	nodes = append(nodes, src.ID)
	links := make([]string, 0, len(steps))
	for i, st := range steps {
		nextID, ok := byIndex[st.Index]
		if !ok {
			return Path{}, fmt.Errorf("no torus device at coordinate %v (index %d)", st.Coord, st.Index)
		}
		prevID := nodes[len(nodes)-1]
		link := findActiveLinkBetween(g, prevID, nextID)
		if link == nil {
			return Path{}, fmt.Errorf("no active torus link from %q to %q (step %d axis %s)", prevID, nextID, i, st.AxisName)
		}
		nodes = append(nodes, nextID)
		links = append(links, link.ID)
	}
	path := Path{Src: src.ID, Dst: dst.ID, Nodes: nodes, Links: links, Hops: len(links)}
	bw := math.Inf(1)
	for _, lid := range links {
		l := g.Link(lid)
		if l == nil {
			continue
		}
		path.LatencyNs += l.LatencyNs
		if l.BandwidthGBs < bw {
			bw = l.BandwidthGBs
		}
	}
	if math.IsInf(bw, 1) {
		bw = 0
	}
	path.BandwidthGBs = bw
	return path, nil
}

// findActiveLinkBetween returns the active undirected link connecting a and b
// with the smallest ID, honoring failed switches and down links.
func findActiveLinkBetween(g *TopologyGraph, a, b string) *PhysicalLink {
	if g == nil {
		return nil
	}
	var candidates []*PhysicalLink
	for _, l := range g.Links {
		if l == nil || l.Down || g.NodeDown(l.Src) || g.NodeDown(l.Dst) {
			continue
		}
		if (l.Src == a && l.Dst == b) || (!l.Directed && l.Src == b && l.Dst == a) {
			candidates = append(candidates, l)
		}
	}
	if len(candidates) == 0 {
		return nil
	}
	sort.SliceStable(candidates, func(i, j int) bool { return candidates[i].ID < candidates[j].ID })
	return candidates[0]
}
