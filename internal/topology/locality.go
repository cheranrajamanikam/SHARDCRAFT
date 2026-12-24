package topology

import (
	"fmt"
	"math"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

const unreachableHopPenalty = 1e6

// LocalityOptions tunes topology-aware placement optimization.
type LocalityOptions struct {
	// AxisWeights optionally weights mesh axes by name (default 1.0 each).
	AxisWeights map[string]float64
	// CrossRackPenalty is added to the objective for each mesh adjacency edge
	// whose endpoints land in different physical racks (default 4.0).
	CrossRackPenalty float64
	// MaxPasses bounds deterministic pairwise-swap hill climbing (default 32).
	MaxPasses int
}

// DefaultLocalityOptions returns the canonical locality optimizer settings.
func DefaultLocalityOptions() LocalityOptions {
	return LocalityOptions{CrossRackPenalty: 4.0, MaxPasses: 32}
}

// LocalityCost summarizes how well a placement maps mesh adjacency onto the
// physical interconnect.
type LocalityCost struct {
	Score            float64 `json:"score"`
	WeightedHops     float64 `json:"weighted_hops"`
	TotalHops        float64 `json:"total_hops"`
	AverageHops      float64 `json:"average_hops"`
	MeshEdges        int     `json:"mesh_edges"`
	CrossRackEdges   int     `json:"cross_rack_edges"`
	CrossDomainEdges int     `json:"cross_domain_edges"`
	CrossRackHops    float64 `json:"cross_rack_hops"`
	MaxHops          float64 `json:"max_hops"`
	UnreachableEdges int     `json:"unreachable_edges"`
}

type localityEdge struct {
	A      int
	B      int
	Axis   int
	Weight float64
}

func normalizeLocalityOptions(opts LocalityOptions) LocalityOptions {
	if opts.CrossRackPenalty <= 0 {
		opts.CrossRackPenalty = 4.0
	}
	if opts.MaxPasses <= 0 {
		opts.MaxPasses = 32
	}
	return opts
}

func buildLocalityEdges(mesh *ir.DeviceMesh, opts LocalityOptions) ([]localityEdge, error) {
	pairs := MeshNeighborPairs(*mesh)
	strides := MeshAxisStrides(*mesh)
	// Determine which axis each pair varies along by comparing coordinates.
	coords := make([][]int, mesh.NumDevices())
	for r := 0; r < mesh.NumDevices(); r++ {
		coords[r] = MeshCoordForRank(*mesh, r)
	}
	weights := make([]float64, len(mesh.Axes))
	for i, ax := range mesh.Axes {
		w := 1.0
		if v, ok := opts.AxisWeights[ax.Name]; ok {
			if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, fmt.Errorf("invalid locality weight %v for axis %q", v, ax.Name)
			}
			w = v
		}
		weights[i] = w
	}
	edges := make([]localityEdge, 0, len(pairs))
	for _, p := range pairs {
		a, b := p[0], p[1]
		axis := -1
		for i := range mesh.Axes {
			if coords[a][i] != coords[b][i] {
				// Adjacent mesh cells differ on exactly one axis; verify the
				// rank delta equals that axis's stride.
				if b-a == strides[i] {
					axis = i
				}
				break
			}
		}
		if axis < 0 {
			return nil, fmt.Errorf("could not determine mesh axis for neighbor pair %v", p)
		}
		edges = append(edges, localityEdge{A: a, B: b, Axis: axis, Weight: weights[axis]})
	}
	return edges, nil
}

func computeHopDistances(g *TopologyGraph, ids []string) map[string]map[string]float64 {
	out := make(map[string]map[string]float64, len(ids))
	pf := NewPathFinder(g, MetricHops)
	for _, id := range ids {
		dm := pf.DistanceMap(id, MetricHops)
		row := make(map[string]float64, len(dm))
		for k, v := range dm {
			row[k] = v
		}
		out[id] = row
	}
	return out
}

func hopBetween(dist map[string]map[string]float64, a, b string) (float64, bool) {
	if row, ok := dist[a]; ok {
		if h, ok := row[b]; ok {
			return h, true
		}
	}
	return unreachableHopPenalty, false
}

func physicalRackKey(d *ChipNode) string {
	if d == nil {
		return ""
	}
	return fmt.Sprintf("%d:%d", d.Domain, d.Rack)
}

// EvaluateLocality scores a placement plan against the mesh graph using
// shortest-path hop distances between physically placed devices.
func EvaluateLocality(g *TopologyGraph, mesh *ir.DeviceMesh, plan *PlacementPlan, opts LocalityOptions) (LocalityCost, error) {
	if g == nil || mesh == nil || plan == nil {
		return LocalityCost{}, fmt.Errorf("nil graph, mesh, or placement plan")
	}
	if err := ValidatePlacementPlan(g, mesh, plan); err != nil {
		return LocalityCost{}, err
	}
	opts = normalizeLocalityOptions(opts)
	edges, err := buildLocalityEdges(mesh, opts)
	if err != nil {
		return LocalityCost{}, err
	}
	ids := make([]string, len(plan.Placements))
	for i, pl := range plan.Placements {
		ids[i] = pl.DeviceID
	}
	dist := computeHopDistances(g, ids)
	cost := LocalityCost{MeshEdges: len(edges)}
	for _, e := range edges {
		a := plan.Placements[e.A].DeviceID
		b := plan.Placements[e.B].DeviceID
		da := g.Device(a)
		db := g.Device(b)
		h, ok := hopBetween(dist, a, b)
		if !ok {
			cost.UnreachableEdges++
		}
		crossRack := physicalRackKey(da) != physicalRackKey(db)
		crossDomain := da != nil && db != nil && da.Domain != db.Domain
		cost.TotalHops += h
		cost.WeightedHops += e.Weight * h
		if h > cost.MaxHops {
			cost.MaxHops = h
		}
		if crossRack {
			cost.CrossRackEdges++
			cost.CrossRackHops += h
			cost.Score += opts.CrossRackPenalty
		}
		if crossDomain {
			cost.CrossDomainEdges++
		}
		cost.Score += e.Weight * h
	}
	if cost.MeshEdges > 0 {
		cost.AverageHops = cost.TotalHops / float64(cost.MeshEdges)
	}
	return cost, nil
}

// OptimizeLocality searches for a mesh placement minimizing hop distance and
// cross-rack mesh edges. It evaluates deterministic seeds (domain-grouped,
// greedy nearest-neighbor, and declaration order), refines each with
// best-improvement pairwise-swap hill climbing, and returns the lowest-score
// PlacementPlan with Strategy PlacementLocality.
func OptimizeLocality(g *TopologyGraph, mesh *ir.DeviceMesh, opts LocalityOptions) (*PlacementPlan, error) {
	if g == nil {
		return nil, fmt.Errorf("nil topology graph")
	}
	if mesh == nil {
		return nil, fmt.Errorf("nil device mesh")
	}
	if err := mesh.Validate(); err != nil {
		return nil, err
	}
	opts = normalizeLocalityOptions(opts)
	total := mesh.NumDevices()
	all := PlacementDevices(g)
	if total > len(all) {
		return nil, fmt.Errorf("mesh %q requires %d devices but topology %q has %d", mesh.Name, total, g.Name, len(all))
	}
	if total <= 1 {
		order := make([]string, 0, total)
		for _, d := range all[:total] {
			order = append(order, d.ID)
		}
		plan, err := placementPlanFromOrder(g, mesh, order, PlacementLocality)
		if err != nil {
			return nil, err
		}
		return plan, nil
	}
	edges, err := buildLocalityEdges(mesh, opts)
	if err != nil {
		return nil, err
	}
	allIDs := make([]string, len(all))
	for i, d := range all {
		allIDs[i] = d.ID
	}
	dist := computeHopDistances(g, allIDs)

	// Seed candidates (all sliced to the mesh's rank count).
	domainOrder := make([]string, 0, total)
	for _, d := range domainGroupedDevices(g)[:total] {
		domainOrder = append(domainOrder, d.ID)
	}
	linearOrder := make([]string, 0, total)
	for _, d := range all[:total] {
		linearOrder = append(linearOrder, d.ID)
	}
	greedyOrder := greedyNearestOrder(domainOrder, dist)

	candidates := [][]string{domainOrder, greedyOrder, linearOrder}
	incident := make([][]int, total)
	for ei, e := range edges {
		incident[e.A] = append(incident[e.A], ei)
		incident[e.B] = append(incident[e.B], ei)
	}
	devByID := make(map[string]*ChipNode, len(all))
	for _, d := range all {
		devByID[d.ID] = d
	}
	edgeCost := func(order []string, e localityEdge) float64 {
		a := order[e.A]
		b := order[e.B]
		h, _ := hopBetween(dist, a, b)
		c := e.Weight * h
		if physicalRackKey(devByID[a]) != physicalRackKey(devByID[b]) {
			c += opts.CrossRackPenalty
		}
		return c
	}
	bestOrder := append([]string(nil), candidates[0]...)
	bestScore := math.Inf(1)
	// Reusable scratch buffers avoid per-pair map allocations during search.
	edgeStamp := make([]int, len(edges))
	affected := make([]int, 0, len(edges))
	stamp := 0
	for _, cand := range candidates {
		order := append([]string(nil), cand...)
		// hill climbing
		for pass := 0; pass < opts.MaxPasses; pass++ {
			bestI, bestJ := -1, -1
			bestDelta := -1e-9
			for i := 0; i < total; i++ {
				for j := i + 1; j < total; j++ {
					if order[i] == order[j] {
						continue
					}
					// Collect unique affected edges incident to i or j.
					stamp++
					affected = affected[:0]
					for _, ei := range incident[i] {
						if edgeStamp[ei] != stamp {
							edgeStamp[ei] = stamp
							affected = append(affected, ei)
						}
					}
					for _, ei := range incident[j] {
						if edgeStamp[ei] != stamp {
							edgeStamp[ei] = stamp
							affected = append(affected, ei)
						}
					}
					var oldSum, newSum float64
					for _, ei := range affected {
						oldSum += edgeCost(order, edges[ei])
					}
					order[i], order[j] = order[j], order[i]
					for _, ei := range affected {
						newSum += edgeCost(order, edges[ei])
					}
					order[i], order[j] = order[j], order[i]
					delta := newSum - oldSum
					if delta < bestDelta-1e-9 {
						bestDelta = delta
						bestI, bestJ = i, j
					}
				}
			}
			if bestI < 0 {
				break
			}
			order[bestI], order[bestJ] = order[bestJ], order[bestI]
		}
		plan, err := placementPlanFromOrder(g, mesh, order, PlacementLocality)
		if err != nil {
			return nil, err
		}
		cost, err := EvaluateLocality(g, mesh, plan, opts)
		if err != nil {
			return nil, err
		}
		if cost.Score < bestScore-1e-9 {
			bestScore = cost.Score
			bestOrder = append([]string(nil), order...)
		}
	}
	return placementPlanFromOrder(g, mesh, bestOrder, PlacementLocality)
}

// greedyNearestOrder orders devices by repeatedly picking the unvisited device
// with the fewest physical hops from the last placed device (ties by ID).
func greedyNearestOrder(seed []string, dist map[string]map[string]float64) []string {
	n := len(seed)
	if n <= 1 {
		return append([]string(nil), seed...)
	}
	remaining := append([]string(nil), seed...)
	sort.Strings(remaining)
	order := make([]string, 0, n)
	// Start from the lexicographically smallest device for determinism.
	cur := remaining[0]
	remaining = remaining[1:]
	order = append(order, cur)
	for len(remaining) > 0 {
		bestIdx := 0
		bestH := math.Inf(1)
		for i, id := range remaining {
			h, _ := hopBetween(dist, cur, id)
			if h < bestH-1e-9 {
				bestH = h
				bestIdx = i
			}
		}
		cur = remaining[bestIdx]
		order = append(order, cur)
		remaining = append(remaining[:bestIdx], remaining[bestIdx+1:]...)
	}
	return order
}

// LocalityScoreForStrategy maps a mesh onto devices with a named strategy and
// returns the resulting plan and locality cost.
func LocalityScoreForStrategy(g *TopologyGraph, mesh *ir.DeviceMesh, strategy PlacementStrategy, opts LocalityOptions) (*PlacementPlan, LocalityCost, error) {
	var plan *PlacementPlan
	var err error
	if strategy == PlacementLocality {
		plan, err = OptimizeLocality(g, mesh, opts)
	} else {
		plan, err = MapMeshRanksWithStrategy(g, mesh, strategy)
	}
	if err != nil {
		return nil, LocalityCost{}, err
	}
	cost, err := EvaluateLocality(g, mesh, plan, opts)
	if err != nil {
		return nil, LocalityCost{}, err
	}
	return plan, cost, nil
}
