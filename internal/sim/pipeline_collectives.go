package sim

import (
	"fmt"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/internal/shardy"
	"github.com/cheranrajamanikam/shardcraft/internal/topology"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// PipelineCollective binds one compiler-synthesized collective to its physical
// algorithm plan and simulation result.
type PipelineCollective struct {
	Synthetic shardy.SyntheticCollective
	Op        collectives.CollectiveOp
	Plan      *collectives.AlgoPlan
	Sim       *SimulationResult
}

func mapCollectiveKind(kind ir.ExplicitCollectiveKind) (collectives.OpKind, bool) {
	switch kind {
	case ir.CollectiveAllReduce:
		return collectives.OpAllReduce, true
	case ir.CollectiveAllGather:
		return collectives.OpAllGather, true
	case ir.CollectiveReduceScatter, ir.CollectiveAllSlice:
		return collectives.OpReduceScatter, true
	case ir.CollectiveAllToAll:
		return collectives.OpAllToAll, true
	case ir.CollectiveCollectivePermute:
		return collectives.OpCollectivePermute, true
	}
	return "", false
}

func shardedDivisor(ts *ir.TensorSharding, mesh ir.DeviceMesh) int {
	if ts == nil {
		return 1
	}
	seen := map[string]bool{}
	div := 1
	for _, dim := range ts.Dims {
		for _, axis := range dim.Axes {
			if seen[axis.Name] {
				continue
			}
			seen[axis.Name] = true
			if a, ok := mesh.Axis(axis.Name); ok && a.Size > 1 {
				div *= a.Size
			}
		}
	}
	if div < 1 {
		return 1
	}
	return div
}

func axisGroupSize(c shardy.SyntheticCollective, mesh ir.DeviceMesh) int {
	axes := c.Axes
	if len(axes) == 0 && c.Axis != "" {
		axes = []string{c.Axis}
	}
	seen := map[string]bool{}
	size := 1
	for _, name := range axes {
		if seen[name] {
			continue
		}
		seen[name] = true
		if a, ok := mesh.Axis(name); ok && a.Size > 0 {
			size *= a.Size
		}
	}
	if size <= 1 {
		size = mesh.NumDevices()
	}
	if size <= 0 {
		size = 1
	}
	return size
}

func collectiveOpFromSynthetic(c shardy.SyntheticCollective, g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, topo *topology.TopologyGraph) (collectives.CollectiveOp, error) {
	kind, ok := mapCollectiveKind(c.Kind)
	if !ok {
		return collectives.CollectiveOp{}, fmt.Errorf("unsupported synthesized collective kind %q", c.Kind)
	}
	group := axisGroupSize(c, g.Mesh)
	if group > len(topo.Devices) {
		group = len(topo.Devices)
	}
	if group < 1 {
		group = 1
	}
	op := collectives.CollectiveOp{
		ID:        c.ID,
		Kind:      kind,
		Bytes:     c.Bytes,
		Reduction: collectives.ReduceSum,
	}
	for i := 0; i < group; i++ {
		op.Ranks = append(op.Ranks, i)
		op.Devices = append(op.Devices, topo.Devices[i].ID)
	}
	if op.Bytes <= 0 {
		if t, ok := g.Tensors[c.Tensor]; ok && t != nil {
			tsSharding := shardings[c.Tensor]
			div := shardedDivisor(&tsSharding, g.Mesh)
			if div <= 0 {
				div = 1
			}
			op.Bytes = t.Bytes() / float64(div)
		}
	}
	if op.Bytes <= 0 {
		op.Bytes = 1 << 16
	}
	if kind == collectives.OpCollectivePermute {
		if len(c.SourceTargets) > 0 {
			op.SourceTargets = append([][2]int(nil), c.SourceTargets...)
		} else {
			for i := 0; i < group; i++ {
				op.SourceTargets = append(op.SourceTargets, [2]int{i, (i + 1) % group})
			}
		}
	}
	return op, nil
}

func planPipelineCollectives(g *ir.ComputationGraph, synthesis *shardy.SynthesisPlan, shardings map[string]ir.TensorSharding, topo *topology.TopologyGraph, algorithm string) ([]PipelineCollective, error) {
	items := make([]shardy.SyntheticCollective, 0)
	if synthesis != nil {
		items = append(items, synthesis.Collectives...)
	}
	for i, ec := range g.ExplicitCollectives {
		tensor := ""
		if len(ec.Outputs) > 0 {
			tensor = ec.Outputs[0]
		} else if len(ec.Inputs) > 0 {
			tensor = ec.Inputs[0]
		}
		axes := append([]string(nil), ec.Axes...)
		if len(axes) == 0 && ec.Axis != "" {
			axes = []string{ec.Axis}
		}
		bytes := 0.0
		if t := g.Tensors[tensor]; t != nil {
			bytes = t.Bytes()
		}
		name := ec.Name
		if name == "" {
			name = "explicit_" + string(ec.Kind) + "_" + itoaSim(i)
		}
		items = append(items, shardy.SyntheticCollective{
			ID: name, Kind: ec.Kind, Tensor: tensor, Input: tensor, Output: tensor,
			Axis: ec.Axis, Axes: axes, Bytes: bytes,
			Reason: "explicit " + string(ec.Kind) + " collective", Phase: "explicit",
			SourceTargets: append([][2]int(nil), ec.SourceTargets...),
		})
	}
	if len(items) == 0 {
		// Replicated/naive baseline: one full-tensor AllReduce across the mesh.
		largest := ""
		maxBytes := 0.0
		for name, t := range g.Tensors {
			if t != nil && t.Bytes() > maxBytes {
				largest, maxBytes = name, t.Bytes()
			}
		}
		if largest == "" {
			maxBytes = 1 << 16
		}
		items = append(items, shardy.SyntheticCollective{
			ID: "naive_all_reduce", Kind: ir.CollectiveAllReduce,
			Tensor: largest, Bytes: maxBytes, Reason: "replicated baseline AllReduce",
		})
	}
	sort.SliceStable(items, func(i, j int) bool {
		if items[i].Order != items[j].Order {
			return items[i].Order < items[j].Order
		}
		return items[i].ID < items[j].ID
	})
	const maxCollectives = 16
	if len(items) > maxCollectives {
		items = items[:maxCollectives]
	}
	selector := collectives.NewHeuristicSelector()
	out := make([]PipelineCollective, 0, len(items))
	for _, c := range items {
		op, err := collectiveOpFromSynthetic(c, g, shardings, topo)
		if err != nil {
			return nil, err
		}
		var plan *collectives.AlgoPlan
		algo := resolvePipelineAlgorithm(algorithm)
		if algo != "" {
			if planner, ok := collectives.PlannerByName(algo); ok && planner.Supports(op.Kind) {
				plan, err = planner.Plan(op, topo, collectives.PlanOptions{})
			}
		}
		if plan == nil || err != nil {
			plan, err = selector.Plan(op, topo, collectives.PlanOptions{})
		}
		if err != nil {
			return nil, fmt.Errorf("plan collective %s (%s): %w", c.ID, op.Kind, err)
		}
		out = append(out, PipelineCollective{Synthetic: c, Op: op, Plan: plan})
	}
	return out, nil
}

func resolvePipelineAlgorithm(name string) string {
	key := strings.ToLower(strings.TrimSpace(name))
	key = strings.ReplaceAll(key, "_", "-")
	switch key {
	case "":
		return ""
	case "pat", "pat-ar", "pat-all-reduce":
		return collectives.AlgoPATAllReduce
	case "ring", "ring-ar", "ring-all-reduce":
		return "ring-allreduce"
	case "tree", "double-tree", "dbt":
		return collectives.AlgoDoubleTree
	case "hd", "halving-doubling-ar":
		return collectives.AlgoHalvingDoubling
	case "dual-ring", "ring-dual":
		return "dual-ring"
	case "nvls", "hierarchical-nvls":
		return key
	case "a2a", "alltoall", "all-to-all", "pairwise-all-to-all":
		return collectives.AlgoPairwiseAllToAll
	case "hierarchical-alltoall", "hierarchical-all-to-all":
		return collectives.AlgoHierarchicalAllToAll
	case "permute", "collective-permute":
		return collectives.AlgoCollectivePermute
	default:
		return key
	}
}
