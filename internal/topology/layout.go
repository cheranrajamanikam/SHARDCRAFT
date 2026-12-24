package topology

import (
	"fmt"
	"math"
	"sort"
)

// LayoutNode is one renderable node in the 3D studio viewport.
type LayoutNode struct {
	ID         string `json:"id"`
	Kind       string `json:"kind"`
	Profile    string `json:"profile,omitempty"`
	SwitchKind string `json:"switch_kind,omitempty"`
	Group      int    `json:"group,omitempty"`
	Rack       int    `json:"rack,omitempty"`
	Tray       int    `json:"tray,omitempty"`
	Domain     int    `json:"domain,omitempty"`
	Rail       int    `json:"rail,omitempty"`
	Position   Vec3   `json:"position"`
}

// TopologyLayout is the full 3D scene layout for a topology graph.
type TopologyLayout struct {
	Kind     string                `json:"kind"`
	Nodes    []LayoutNode          `json:"nodes"`
	ByID     map[string]LayoutNode `json:"by_id,omitempty"`
	Bounds   Vec3                  `json:"bounds"`
	Center   Vec3                  `json:"center"`
	Metadata map[string]any        `json:"metadata,omitempty"`
}

// Add returns the vector sum.
func (v Vec3) Add(o Vec3) Vec3 { return Vec3{X: v.X + o.X, Y: v.Y + o.Y, Z: v.Z + o.Z} }

// Sub returns v - o.
func (v Vec3) Sub(o Vec3) Vec3 { return Vec3{X: v.X - o.X, Y: v.Y - o.Y, Z: v.Z - o.Z} }

// Scale returns s * v.
func (v Vec3) Scale(s float64) Vec3 { return Vec3{X: v.X * s, Y: v.Y * s, Z: v.Z * s} }

// Length returns the Euclidean length.
func (v Vec3) Length() float64 { return math.Sqrt(v.X*v.X + v.Y*v.Y + v.Z*v.Z) }

// IsZero reports whether all components are exactly zero.
func (v Vec3) IsZero() bool { return v.X == 0 && v.Y == 0 && v.Z == 0 }

// LayoutFor computes deterministic 3D coordinates for every node in the graph.
// Explicit ChipNode.Coord / SwitchNode.Coord values are preserved when set;
// otherwise coordinates are generated from grid positions or topology kind.
func LayoutFor(g *TopologyGraph) *TopologyLayout {
	layout := &TopologyLayout{Kind: "", ByID: map[string]LayoutNode{}, Metadata: map[string]any{}}
	if g == nil {
		return layout
	}
	layout.Kind = g.Kind
	used := map[string]bool{}
	for _, d := range g.Devices {
		if d == nil {
			continue
		}
		pos := d.Coord
		if pos.IsZero() {
			pos = fallbackDevicePosition(g, d)
		}
		ln := LayoutNode{
			ID: d.ID, Kind: NodeKindDevice, Profile: d.Profile,
			Group: d.Domain, Rack: d.Rack, Tray: d.Tray, Domain: d.Domain, Rail: d.Rail,
			Position: pos,
		}
		layout.Nodes = append(layout.Nodes, ln)
		layout.ByID[ln.ID] = ln
		used[ln.ID] = true
	}
	for _, s := range g.Switches {
		if s == nil {
			continue
		}
		pos := s.Coord
		if pos.IsZero() {
			pos = fallbackSwitchPosition(g, s)
		}
		ln := LayoutNode{
			ID: s.ID, Kind: NodeKindSwitch, SwitchKind: s.Kind, Profile: s.Profile,
			Group: s.Domain, Rack: s.Rack, Tray: s.Tray, Domain: s.Domain, Rail: s.Rail,
			Position: pos,
		}
		layout.Nodes = append(layout.Nodes, ln)
		layout.ByID[ln.ID] = ln
		used[ln.ID] = true
	}
	// Any node referenced by links but absent from node slices is skipped.
	bounds := Vec3{}
	for _, n := range layout.Nodes {
		bounds.X = math.Max(bounds.X, math.Abs(n.Position.X))
		bounds.Y = math.Max(bounds.Y, math.Abs(n.Position.Y))
		bounds.Z = math.Max(bounds.Z, math.Abs(n.Position.Z))
	}
	layout.Bounds = bounds
	layout.Center = Vec3{}
	return layout
}

// fallbackDevicePosition places unpositioned devices deterministically by
// topology kind or grid order.
func fallbackDevicePosition(g *TopologyGraph, d *ChipNode) Vec3 {
	if d.Grid != [3]int{} {
		return Vec3{X: float64(d.Grid[0]) * 2.0, Y: float64(d.Grid[1]) * 2.0, Z: float64(d.Grid[2]) * 2.0}
	}
	n := len(g.Devices)
	if n == 0 {
		return Vec3{}
	}
	cols := int(math.Ceil(math.Sqrt(float64(n))))
	idx := d.Index
	if idx < 0 || idx >= n {
		idx = g.DeviceIndex(d.ID)
	}
	if g.Kind == TopologyKindFatTree || g.Kind == TopologyKindDragonfly {
		// Layered rows per rail/group.
		rails := g.MetadataInt("rails")
		if rails <= 0 {
			rails = g.MetadataInt("groups")
		}
		if rails <= 0 {
			rails = 1
		}
		rail := d.Rail
		if g.Kind == TopologyKindDragonfly {
			rail = d.Domain
		}
		per := (n + rails - 1) / rails
		local := idx - rail*per
		if local < 0 || local >= per {
			local = idx % per
		}
		colsLocal := int(math.Ceil(math.Sqrt(float64(per))))
		return Vec3{
			X: float64(local%colsLocal) * 1.6,
			Y: float64(rail) * 3.0,
			Z: float64(local/colsLocal) * 1.6,
		}
	}
	return Vec3{
		X: float64(idx%cols) * 2.0,
		Y: 0,
		Z: float64(idx/cols) * 2.0,
	}
}

func fallbackSwitchPosition(g *TopologyGraph, s *SwitchNode) Vec3 {
	// Place fallback switches above the device cloud, grouped by kind/domain.
	kindOffset := map[string]float64{"spine": 8, "aggregation": 5, "tor": 2, "nvswitch": 3, "router": 3}
	y := kindOffset[s.Kind] + 4
	if y == 4 {
		y = 4
	}
	all := 0
	for _, sw := range g.Switches {
		if sw != nil && sw.Kind == s.Kind {
			all++
		}
	}
	idx := 0
	for _, sw := range g.Switches {
		if sw == s {
			break
		}
		if sw != nil && sw.Kind == s.Kind {
			idx++
		}
	}
	cols := int(math.Ceil(math.Sqrt(float64(maxInt(all, 1)))))
	return Vec3{
		X: float64(idx%cols) * 2.4,
		Y: y,
		Z: float64(idx/cols) * 2.4,
	}
}

// NormalizeLayout scales and centers a layout into a target Three.js bounding
// box (width, height, depth) while preserving aspect ratio. Positions are
// shifted so the bounding box is centered at the origin.
func NormalizeLayout(layout *TopologyLayout, width, height, depth float64) *TopologyLayout {
	if layout == nil {
		return nil
	}
	out := &TopologyLayout{
		Kind:     layout.Kind,
		Nodes:    make([]LayoutNode, len(layout.Nodes)),
		ByID:     make(map[string]LayoutNode, len(layout.Nodes)),
		Metadata: layout.Metadata,
	}
	if width <= 0 {
		width = 10
	}
	if height <= 0 {
		height = 10
	}
	if depth <= 0 {
		depth = 10
	}
	if len(layout.Nodes) == 0 {
		out.Bounds = Vec3{}
		return out
	}
	minP := layout.Nodes[0].Position
	maxP := minP
	for _, n := range layout.Nodes {
		minP.X = math.Min(minP.X, n.Position.X)
		minP.Y = math.Min(minP.Y, n.Position.Y)
		minP.Z = math.Min(minP.Z, n.Position.Z)
		maxP.X = math.Max(maxP.X, n.Position.X)
		maxP.Y = math.Max(maxP.Y, n.Position.Y)
		maxP.Z = math.Max(maxP.Z, n.Position.Z)
	}
	size := Vec3{X: maxP.X - minP.X, Y: maxP.Y - minP.Y, Z: maxP.Z - minP.Z}
	mid := Vec3{X: (minP.X + maxP.X) / 2, Y: (minP.Y + maxP.Y) / 2, Z: (minP.Z + maxP.Z) / 2}
	scale := math.Inf(1)
	if size.X > 0 {
		scale = math.Min(scale, width/size.X)
	}
	if size.Y > 0 {
		scale = math.Min(scale, height/size.Y)
	}
	if size.Z > 0 {
		scale = math.Min(scale, depth/size.Z)
	}
	if math.IsInf(scale, 1) || math.IsNaN(scale) || scale <= 0 {
		scale = 1
	}
	for i, n := range layout.Nodes {
		rel := n.Position.Sub(mid).Scale(scale)
		n.Position = rel
		out.Nodes[i] = n
		out.ByID[n.ID] = n
	}
	out.Bounds = Vec3{X: width, Y: height, Z: depth}
	out.Center = Vec3{}
	return out
}

// GridPosition returns a deterministic 3D coordinate for grid index (x,y,z)
// with spacing s.
func GridPosition(x, y, z int, spacing float64) Vec3 {
	if spacing <= 0 {
		spacing = 1
	}
	return Vec3{X: float64(x) * spacing, Y: float64(y) * spacing, Z: float64(z) * spacing}
}

// RackTrayPosition maps a tray index into a compact rack viewport grid.
func RackTrayPosition(tray, slot, traysPerRow int, spacing float64) Vec3 {
	if traysPerRow <= 0 {
		traysPerRow = 3
	}
	if spacing <= 0 {
		spacing = 1
	}
	row := tray / traysPerRow
	col := tray % traysPerRow
	return Vec3{
		X: (float64(col) - float64(traysPerRow-1)/2) * spacing * 3.0,
		Y: (float64(row) - 1.5) * spacing,
		Z: (float64(slot) - 1.5) * spacing * 0.55,
	}
}

// SortedLayoutNodes returns layout nodes sorted by ID for deterministic tests.
func (l *TopologyLayout) SortedLayoutNodes() []LayoutNode {
	if l == nil {
		return nil
	}
	out := append([]LayoutNode(nil), l.Nodes...)
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// ValidateLayout checks that every graph node has a finite unique layout entry.
func ValidateLayout(g *TopologyGraph, layout *TopologyLayout) error {
	if g == nil || layout == nil {
		return fmt.Errorf("nil graph or layout")
	}
	seen := map[string]bool{}
	for _, n := range layout.Nodes {
		if n.ID == "" {
			return fmt.Errorf("layout node with empty ID")
		}
		if seen[n.ID] {
			return fmt.Errorf("duplicate layout node %q", n.ID)
		}
		seen[n.ID] = true
		if math.IsNaN(n.Position.X) || math.IsNaN(n.Position.Y) || math.IsNaN(n.Position.Z) ||
			math.IsInf(n.Position.X, 0) || math.IsInf(n.Position.Y, 0) || math.IsInf(n.Position.Z, 0) {
			return fmt.Errorf("layout node %q has non-finite position", n.ID)
		}
	}
	for _, id := range g.AllNodeIDs() {
		if !seen[id] {
			return fmt.Errorf("node %q missing from layout", id)
		}
	}
	return nil
}
