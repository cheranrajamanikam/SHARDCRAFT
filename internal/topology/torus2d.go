package topology

import (
	"fmt"
	"math"
	"sort"
)

// Torus2DConfig configures a 2D torus mesh slice.
type Torus2DConfig struct {
	Name             string  `json:"name" yaml:"name"`
	X                int     `json:"x" yaml:"x"`
	Y                int     `json:"y" yaml:"y"`
	Profile          string  `json:"profile" yaml:"profile"`
	LinkBandwidthGBs float64 `json:"link_bandwidth_gbs" yaml:"link_bandwidth_gbs"`
	LatencyNs        float64 `json:"latency_ns" yaml:"latency_ns"`
}

// DefaultTorus2DConfig returns a 2D torus configuration using the Trillium TPU
// profile with per-link ICI bandwidth derived from the chip's aggregate ICI.
func DefaultTorus2DConfig(x, y int) Torus2DConfig {
	if x <= 0 {
		x = 8
	}
	if y <= 0 {
		y = 8
	}
	spec := ProfileTrilliumSpec()
	return Torus2DConfig{
		Name:             fmt.Sprintf("Torus2D-%dx%d", x, y),
		X:                x,
		Y:                y,
		Profile:          ProfileTrillium,
		LinkBandwidthGBs: spec.LinkBandwidthGBs / 4.0,
		LatencyNs:        spec.LinkLatencyNs,
	}
}

// Torus2DDeviceID returns the canonical device ID for a linear torus index.
func Torus2DDeviceID(index int) string {
	return fmt.Sprintf("tpu2d-%03d", index)
}

// BuildTorus2DWithConfig builds a configurable 2D torus mesh slice with
// wrap-around ICI links along X and Y. Dimensions must each be at least 2.
func BuildTorus2DWithConfig(cfg Torus2DConfig) (*TopologyGraph, error) {
	if cfg.X < 2 || cfg.Y < 2 {
		return nil, fmt.Errorf("2D torus requires X>=2 and Y>=2, got %dx%d", cfg.X, cfg.Y)
	}
	profile := cfg.Profile
	if profile == "" {
		profile = ProfileTrillium
	}
	spec, ok := ProfileByName(profile)
	if !ok {
		return nil, fmt.Errorf("unknown torus profile %q", cfg.Profile)
	}
	if cfg.Name == "" {
		cfg.Name = fmt.Sprintf("Torus2D-%dx%d", cfg.X, cfg.Y)
	}
	perLink := cfg.LinkBandwidthGBs
	if perLink <= 0 {
		perLink = spec.LinkBandwidthGBs / 4.0
	}
	latency := cfg.LatencyNs
	if latency <= 0 {
		latency = spec.LinkLatencyNs
	}
	xDim, yDim := cfg.X, cfg.Y
	n := xDim * yDim
	g := &TopologyGraph{
		Name: cfg.Name,
		Kind: TopologyKindTorus2D,
		Metadata: map[string]any{
			"dims":           []int{xDim, yDim},
			"dims_x":         xDim,
			"dims_y":         yDim,
			"chips":          n,
			"profile":        spec.Name,
			"ici_link_gbs":   perLink,
			"links_per_chip": 4,
			"topology":       "2d-torus",
		},
	}
	cx, cy := float64(xDim-1)/2.0, float64(yDim-1)/2.0
	const spacing = 2.2
	for yi := 0; yi < yDim; yi++ {
		for xi := 0; xi < xDim; xi++ {
			idx := xi + yi*xDim
			id := Torus2DDeviceID(idx)
			cp := *specWithNotes(spec)
			d := &ChipNode{
				ID:      id,
				Name:    id,
				Profile: spec.Name,
				Spec:    cp,
				Index:   idx,
				Rack:    0,
				Tray:    yi,
				Domain:  0,
				Rail:    0,
				Grid:    [3]int{xi, yi, 0},
				Coord: Vec3{
					X: (float64(xi) - cx) * spacing,
					Y: 0,
					Z: (float64(yi) - cy) * spacing,
				},
				Labels: map[string]string{
					"profile": spec.Name,
					"x":       fmt.Sprintf("%d", xi),
					"y":       fmt.Sprintf("%d", yi),
					"chip":    fmt.Sprintf("%d", idx),
				},
			}
			if err := g.AddDevice(d); err != nil {
				return nil, err
			}
		}
	}
	addRingLink := func(srcIdx, dstIdx int, axis string, wrap bool) error {
		wrapStr := "false"
		if wrap {
			wrapStr = "true"
		}
		return g.AddLink(&PhysicalLink{
			ID:           fmt.Sprintf("ici-%s-%03d-%03d", axis, srcIdx, dstIdx),
			Src:          Torus2DDeviceID(srcIdx),
			Dst:          Torus2DDeviceID(dstIdx),
			Kind:         LinkKindICI,
			BandwidthGBs: perLink,
			LatencyNs:    latency,
			Labels: map[string]string{
				"axis":     axis,
				"wrap":     wrapStr,
				"topology": "2d-torus",
			},
		})
	}
	for yi := 0; yi < yDim; yi++ {
		for xi := 0; xi < xDim; xi++ {
			src := xi + yi*xDim
			nx := (xi + 1) % xDim
			dstX := nx + yi*xDim
			if err := addRingLink(src, dstX, "x", nx < xi); err != nil {
				return nil, err
			}
			ny := (yi + 1) % yDim
			dstY := xi + ny*xDim
			if err := addRingLink(src, dstY, "y", ny < yi); err != nil {
				return nil, err
			}
		}
	}
	return g, nil
}

// specWithNotes returns a copy of spec with a copied Notes slice.
func specWithNotes(spec ChipSpec) *ChipSpec {
	cp := spec
	cp.Notes = append([]string(nil), spec.Notes...)
	return &cp
}

// BuildTorus2D builds a 2D torus with default Trillium profile settings.
// Non-positive dimensions default to 8.
func BuildTorus2D(x, y int) *TopologyGraph {
	cfg := DefaultTorus2DConfig(x, y)
	g, err := BuildTorus2DWithConfig(cfg)
	if err != nil {
		panic("torus2d construction failed: " + err.Error())
	}
	return g
}

// BuildTorus64 returns the 8x8 2D torus slice preset.
func BuildTorus64() *TopologyGraph {
	cfg := DefaultTorus2DConfig(8, 8)
	cfg.Name = "Torus-64"
	g, err := BuildTorus2DWithConfig(cfg)
	if err != nil {
		panic("torus2d construction failed: " + err.Error())
	}
	return g
}

// Torus2DCoord is a coordinate in a 2D torus.
type Torus2DCoord [2]int

// Torus2DStep is one hop of a 2D dimension-order (X then Y) torus route.
type Torus2DStep struct {
	Axis      int          `json:"axis"`
	AxisName  string       `json:"axis_name"`
	Direction int          `json:"direction"`
	Coord     Torus2DCoord `json:"coord"`
	Index     int          `json:"index"`
	Wrapped   bool         `json:"wrapped"`
}

// Torus2DRouter implements X-then-Y wrap-around routing on a 2D torus.
type Torus2DRouter struct {
	Dims      [2]int
	AxisNames [2]string
}

// NewTorus2DRouter creates a router for a 2D torus with dimensions dx x dy.
func NewTorus2DRouter(dx, dy int) *Torus2DRouter {
	if dx <= 0 {
		dx = 1
	}
	if dy <= 0 {
		dy = 1
	}
	return &Torus2DRouter{Dims: [2]int{dx, dy}, AxisNames: [2]string{"x", "y"}}
}

// Torus2DRouterFromGraph constructs a router from graph metadata.
func Torus2DRouterFromGraph(g *TopologyGraph) (*Torus2DRouter, error) {
	if g == nil {
		return nil, fmt.Errorf("nil topology graph")
	}
	dx := g.MetadataInt("dims_x")
	dy := g.MetadataInt("dims_y")
	if dx <= 0 || dy <= 0 {
		if dims := g.MetadataInts("dims"); len(dims) == 2 {
			dx, dy = dims[0], dims[1]
		}
	}
	if dx <= 0 || dy <= 0 {
		return nil, fmt.Errorf("topology %q has no 2D torus dimensions metadata", g.Name)
	}
	return NewTorus2DRouter(dx, dy), nil
}

// Normalize wraps a coordinate into torus bounds.
func (r *Torus2DRouter) Normalize(c Torus2DCoord) Torus2DCoord {
	return Torus2DCoord{
		((c[0] % r.Dims[0]) + r.Dims[0]) % r.Dims[0],
		((c[1] % r.Dims[1]) + r.Dims[1]) % r.Dims[1],
	}
}

// IndexOf returns the linear index (x + y*X) of coord.
func (r *Torus2DRouter) IndexOf(c Torus2DCoord) int {
	c = r.Normalize(c)
	return c[0] + c[1]*r.Dims[0]
}

// CoordOf returns the coordinate for a linear index.
func (r *Torus2DRouter) CoordOf(index int) Torus2DCoord {
	dx, dy := r.Dims[0], r.Dims[1]
	total := dx * dy
	if total <= 0 {
		return Torus2DCoord{}
	}
	if index < 0 {
		index = ((index % total) + total) % total
	}
	index %= total
	return Torus2DCoord{index % dx, index / dx}
}

// NumNodes returns X*Y.
func (r *Torus2DRouter) NumNodes() int { return r.Dims[0] * r.Dims[1] }

// HopDistance returns the minimal X+Y wrap-around hop count.
func (r *Torus2DRouter) HopDistance(src, dst Torus2DCoord) int {
	src = r.Normalize(src)
	dst = r.Normalize(dst)
	total := 0
	for axis := 0; axis < 2; axis++ {
		d := r.Dims[axis]
		delta := (dst[axis] - src[axis] + d) % d
		if delta > d-delta {
			delta = d - delta
		}
		total += delta
	}
	return total
}

// Route computes the dimension-order X-then-Y path. The result excludes src and
// includes dst; positive direction breaks antipodal ties.
func (r *Torus2DRouter) Route(src, dst Torus2DCoord) []Torus2DStep {
	src = r.Normalize(src)
	dst = r.Normalize(dst)
	cur := src
	var steps []Torus2DStep
	for axis := 0; axis < 2; axis++ {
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
		for h := 0; h < hops; h++ {
			prev := cur[axis]
			if dir > 0 {
				cur[axis] = (prev + 1) % dim
			} else {
				cur[axis] = (prev - 1 + dim) % dim
			}
			wrapped := (dir > 0 && prev == dim-1 && cur[axis] == 0) ||
				(dir < 0 && prev == 0 && cur[axis] == dim-1)
			steps = append(steps, Torus2DStep{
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
func (r *Torus2DRouter) RouteIndices(srcIdx, dstIdx int) []Torus2DStep {
	return r.Route(r.CoordOf(srcIdx), r.CoordOf(dstIdx))
}

// WrapCount returns the number of wrap-around hops on the route.
func (r *Torus2DRouter) WrapCount(src, dst Torus2DCoord) int {
	n := 0
	for _, st := range r.Route(src, dst) {
		if st.Wrapped {
			n++
		}
	}
	return n
}

// Torus2DRouteOnGraph materializes a dimension-order 2D torus route as a Path.
func Torus2DRouteOnGraph(g *TopologyGraph, srcID, dstID string) (Path, error) {
	if g == nil {
		return Path{}, fmt.Errorf("nil topology graph")
	}
	router, err := Torus2DRouterFromGraph(g)
	if err != nil {
		return Path{}, err
	}
	src := g.Device(srcID)
	dst := g.Device(dstID)
	if src == nil || dst == nil {
		return Path{}, fmt.Errorf("unknown 2D torus device (src=%q dst=%q)", srcID, dstID)
	}
	total := router.NumNodes()
	if src.Index < 0 || src.Index >= total || dst.Index < 0 || dst.Index >= total {
		return Path{}, fmt.Errorf("device index out of 2D torus bounds")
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
	nodes := []string{src.ID}
	var links []string
	for _, st := range steps {
		nextID, ok := byIndex[st.Index]
		if !ok {
			return Path{}, fmt.Errorf("no 2D torus device at coordinate %v", st.Coord)
		}
		prevID := nodes[len(nodes)-1]
		link := findActiveLinkBetween(g, prevID, nextID)
		if link == nil {
			return Path{}, fmt.Errorf("no active 2D torus link from %q to %q", prevID, nextID)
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

// sortedLinkIDs is a small deterministic helper used by tests and diagnostics.
func sortedLinkIDs(g *TopologyGraph) []string {
	if g == nil {
		return nil
	}
	ids := make([]string, 0, len(g.Links))
	for _, l := range g.Links {
		if l != nil {
			ids = append(ids, l.ID)
		}
	}
	sort.Strings(ids)
	return ids
}
