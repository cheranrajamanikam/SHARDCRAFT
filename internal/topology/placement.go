package topology

import (
	"fmt"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// PlacementStrategy selects how logical mesh ranks are mapped onto physical
// devices.
type PlacementStrategy string

const (
	// PlacementLinear maps rank i to the i-th device in graph declaration order.
	PlacementLinear PlacementStrategy = "linear"
	// PlacementDomainGrouped sorts devices by domain, rack, tray, index, and ID
	// before assigning ranks, keeping mesh ranks contiguous within domains.
	PlacementDomainGrouped PlacementStrategy = "domain-grouped"
	// PlacementLocality is produced by the topology-aware locality optimizer.
	PlacementLocality PlacementStrategy = "locality"
)

// RankPlacement records the physical assignment of one logical mesh rank.
type RankPlacement struct {
	Rank        int    `json:"rank"`
	Coords      []int  `json:"coords"`
	DeviceID    string `json:"device_id"`
	DeviceIndex int    `json:"device_index"`
	Domain      int    `json:"domain"`
	Rack        int    `json:"rack"`
	Rail        int    `json:"rail"`
	Tray        int    `json:"tray"`
	Grid        [3]int `json:"grid"`
	Coord       Vec3   `json:"coord"`
}

// PlacementPlan maps every logical rank of an ir.DeviceMesh to a physical
// device in a TopologyGraph.
type PlacementPlan struct {
	MeshName      string            `json:"mesh_name"`
	TopologyName  string            `json:"topology_name"`
	Strategy      PlacementStrategy `json:"strategy"`
	AxisNames     []string          `json:"axis_names"`
	AxisSizes     []int             `json:"axis_sizes"`
	TotalRanks    int               `json:"total_ranks"`
	Placements    []RankPlacement   `json:"placements"`
	ByRank        map[int]string    `json:"by_rank"`
	ByDevice      map[string]int    `json:"by_device"`
	UnusedDevices []string          `json:"unused_devices,omitempty"`
}

// MeshAxisStrides returns the row-major stride of each mesh axis (last axis
// fastest). Rank = sum(coords[i] * strides[i]).
func MeshAxisStrides(mesh ir.DeviceMesh) []int {
	n := len(mesh.Axes)
	strides := make([]int, n)
	stride := 1
	for i := n - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= mesh.Axes[i].Size
	}
	return strides
}

// MeshCoordForRank decodes a linear rank into mesh coordinates (last axis
// fastest, standard row-major order).
func MeshCoordForRank(mesh ir.DeviceMesh, rank int) []int {
	n := len(mesh.Axes)
	coords := make([]int, n)
	if n == 0 || rank < 0 {
		return coords
	}
	rem := rank
	for i := n - 1; i >= 0; i-- {
		size := mesh.Axes[i].Size
		if size <= 0 {
			coords[i] = 0
			continue
		}
		coords[i] = rem % size
		rem /= size
	}
	return coords
}

// MeshRankForCoord encodes mesh coordinates into a linear rank.
func MeshRankForCoord(mesh ir.DeviceMesh, coords []int) (int, error) {
	if len(coords) != len(mesh.Axes) {
		return 0, fmt.Errorf("mesh %q has %d axes, got %d coordinates", mesh.Name, len(mesh.Axes), len(coords))
	}
	rank := 0
	for i, c := range coords {
		size := mesh.Axes[i].Size
		if c < 0 || c >= size {
			return 0, fmt.Errorf("coordinate %d out of range for axis %q (size %d)", c, mesh.Axes[i].Name, size)
		}
		rank = rank*size + c
	}
	return rank, nil
}

// PlacementDevices returns all non-nil devices in graph declaration order.
func PlacementDevices(g *TopologyGraph) []*ChipNode {
	if g == nil {
		return nil
	}
	out := make([]*ChipNode, 0, len(g.Devices))
	for _, d := range g.Devices {
		if d != nil {
			out = append(out, d)
		}
	}
	return out
}

// domainGroupedDevices returns devices sorted by Domain, Rack, Tray, Index and
// ID for compact locality.
func domainGroupedDevices(g *TopologyGraph) []*ChipNode {
	devices := PlacementDevices(g)
	sort.SliceStable(devices, func(i, j int) bool {
		a, b := devices[i], devices[j]
		if a.Domain != b.Domain {
			return a.Domain < b.Domain
		}
		if a.Rack != b.Rack {
			return a.Rack < b.Rack
		}
		if a.Tray != b.Tray {
			return a.Tray < b.Tray
		}
		if a.Index != b.Index {
			return a.Index < b.Index
		}
		return a.ID < b.ID
	})
	return devices
}

// MapMeshRanks maps every logical rank of mesh to a physical device using the
// default linear strategy (graph declaration order).
func MapMeshRanks(g *TopologyGraph, mesh *ir.DeviceMesh) (*PlacementPlan, error) {
	return MapMeshRanksWithStrategy(g, mesh, PlacementLinear)
}

// MapMeshRanksWithStrategy maps mesh ranks using linear or domain-grouped
// ordering. The locality strategy is handled by OptimizeLocality.
func MapMeshRanksWithStrategy(g *TopologyGraph, mesh *ir.DeviceMesh, strategy PlacementStrategy) (*PlacementPlan, error) {
	if g == nil {
		return nil, fmt.Errorf("nil topology graph")
	}
	if mesh == nil {
		return nil, fmt.Errorf("nil device mesh")
	}
	if err := mesh.Validate(); err != nil {
		return nil, err
	}
	total := mesh.NumDevices()
	devices := PlacementDevices(g)
	if total > len(devices) {
		return nil, fmt.Errorf("mesh %q requires %d devices but topology %q has %d", mesh.Name, total, g.Name, len(devices))
	}
	var ordered []*ChipNode
	switch strategy {
	case "", PlacementLinear:
		strategy = PlacementLinear
		ordered = devices
	case PlacementDomainGrouped:
		ordered = domainGroupedDevices(g)
	case PlacementLocality:
		return nil, fmt.Errorf("use OptimizeLocality to build a locality placement")
	default:
		return nil, fmt.Errorf("unknown placement strategy %q", strategy)
	}
	selected := ordered[:total]
	order := make([]string, total)
	for i, d := range selected {
		order[i] = d.ID
	}
	return placementPlanFromOrder(g, mesh, order, strategy)
}

// placementPlanFromOrder validates that order has exactly mesh.NumDevices()
// unique devices and builds the full plan.
func placementPlanFromOrder(g *TopologyGraph, mesh *ir.DeviceMesh, order []string, strategy PlacementStrategy) (*PlacementPlan, error) {
	total := mesh.NumDevices()
	if len(order) != total {
		return nil, fmt.Errorf("placement order has %d devices, mesh %q requires %d", len(order), mesh.Name, total)
	}
	plan := &PlacementPlan{
		MeshName:   mesh.Name,
		Strategy:   strategy,
		AxisNames:  mesh.AxisNames(),
		AxisSizes:  make([]int, len(mesh.Axes)),
		TotalRanks: total,
		ByRank:     make(map[int]string, total),
		ByDevice:   make(map[string]int, total),
	}
	for i, a := range mesh.Axes {
		plan.AxisSizes[i] = a.Size
	}
	if g != nil {
		plan.TopologyName = g.Name
	}
	used := map[string]bool{}
	plan.Placements = make([]RankPlacement, total)
	for rank, id := range order {
		if used[id] {
			return nil, fmt.Errorf("device %q assigned to multiple ranks", id)
		}
		var d *ChipNode
		if g != nil {
			d = g.Device(id)
		}
		if d == nil {
			return nil, fmt.Errorf("placement references unknown device %q", id)
		}
		used[id] = true
		plan.Placements[rank] = RankPlacement{
			Rank:        rank,
			Coords:      MeshCoordForRank(*mesh, rank),
			DeviceID:    d.ID,
			DeviceIndex: d.Index,
			Domain:      d.Domain,
			Rack:        d.Rack,
			Rail:        d.Rail,
			Tray:        d.Tray,
			Grid:        d.Grid,
			Coord:       d.Coord,
		}
		plan.ByRank[rank] = id
		plan.ByDevice[id] = rank
	}
	if g != nil {
		for _, d := range PlacementDevices(g) {
			if !used[d.ID] {
				plan.UnusedDevices = append(plan.UnusedDevices, d.ID)
			}
		}
		sort.Strings(plan.UnusedDevices)
	}
	return plan, nil
}

// DevicePlacement returns the placement of a logical rank.
func (p *PlacementPlan) DevicePlacement(rank int) (RankPlacement, bool) {
	if p == nil || rank < 0 || rank >= len(p.Placements) {
		return RankPlacement{}, false
	}
	return p.Placements[rank], true
}

// RankOfDevice returns the logical rank assigned to a physical device.
func (p *PlacementPlan) RankOfDevice(deviceID string) (int, bool) {
	if p == nil {
		return 0, false
	}
	r, ok := p.ByDevice[deviceID]
	return r, ok
}

// DeviceIDsInRankOrder returns physical device IDs ordered by logical rank.
func (p *PlacementPlan) DeviceIDsInRankOrder() []string {
	if p == nil {
		return nil
	}
	out := make([]string, len(p.Placements))
	for i, pl := range p.Placements {
		out[i] = pl.DeviceID
	}
	return out
}

// ValidatePlacementPlan verifies that plan maps every mesh rank exactly once to
// an existing device with coordinates matching the row-major rank encoding.
func ValidatePlacementPlan(g *TopologyGraph, mesh *ir.DeviceMesh, plan *PlacementPlan) error {
	if g == nil || mesh == nil || plan == nil {
		return fmt.Errorf("nil graph, mesh, or placement plan")
	}
	if err := mesh.Validate(); err != nil {
		return err
	}
	total := mesh.NumDevices()
	if plan.TotalRanks != total {
		return fmt.Errorf("plan total ranks %d, mesh requires %d", plan.TotalRanks, total)
	}
	if len(plan.Placements) != total {
		return fmt.Errorf("plan has %d placements, want %d", len(plan.Placements), total)
	}
	seen := map[string]bool{}
	for rank, pl := range plan.Placements {
		if pl.Rank != rank {
			return fmt.Errorf("placement at index %d has rank %d", rank, pl.Rank)
		}
		if g.Device(pl.DeviceID) == nil {
			return fmt.Errorf("rank %d references unknown device %q", rank, pl.DeviceID)
		}
		if seen[pl.DeviceID] {
			return fmt.Errorf("device %q placed more than once", pl.DeviceID)
		}
		seen[pl.DeviceID] = true
		want := MeshCoordForRank(*mesh, rank)
		if len(pl.Coords) != len(want) {
			return fmt.Errorf("rank %d has %d coordinates, want %d", rank, len(pl.Coords), len(want))
		}
		for i := range want {
			if pl.Coords[i] != want[i] {
				return fmt.Errorf("rank %d coords %v, want %v", rank, pl.Coords, want)
			}
		}
		if plan.ByRank[rank] != pl.DeviceID {
			return fmt.Errorf("by-rank map mismatch at rank %d", rank)
		}
		if r, ok := plan.ByDevice[pl.DeviceID]; !ok || r != rank {
			return fmt.Errorf("by-device map mismatch for device %q", pl.DeviceID)
		}
	}
	return nil
}

// MeshNeighborPairs returns all adjacent rank pairs along every mesh axis.
// Each pair is oriented from the lower stride neighbor to the higher one so
// each axis edge appears exactly once. Rank pairs are ordered by rank, then
// axis.
func MeshNeighborPairs(mesh ir.DeviceMesh) [][2]int {
	if mesh.NumDevices() <= 0 {
		return nil
	}
	total := mesh.NumDevices()
	strides := MeshAxisStrides(mesh)
	rankCoords := make(map[int][]int, total)
	for r := 0; r < total; r++ {
		rankCoords[r] = MeshCoordForRank(mesh, r)
	}
	type edge struct {
		pair [2]int
		axis int
	}
	var edges []edge
	for r := 0; r < total; r++ {
		c := rankCoords[r]
		for axis, ax := range mesh.Axes {
			if c[axis]+1 >= ax.Size {
				continue
			}
			nr := r + strides[axis]
			edges = append(edges, edge{pair: [2]int{r, nr}, axis: axis})
		}
	}
	sort.SliceStable(edges, func(i, j int) bool {
		if edges[i].pair[0] != edges[j].pair[0] {
			return edges[i].pair[0] < edges[j].pair[0]
		}
		if edges[i].axis != edges[j].axis {
			return edges[i].axis < edges[j].axis
		}
		return edges[i].pair[1] < edges[j].pair[1]
	})
	out := make([][2]int, len(edges))
	for i, e := range edges {
		out[i] = e.pair
	}
	return out
}
