package shardy

import (
	"fmt"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// TransitionKind classifies the minimal collective needed to realize a
// sharding transition.
type TransitionKind string

const (
	TransitionNone              TransitionKind = "none"
	TransitionAllGather         TransitionKind = "all_gather"
	TransitionReduceScatter     TransitionKind = "reduce_scatter"
	TransitionAllReduce         TransitionKind = "all_reduce"
	TransitionAllToAll          TransitionKind = "all_to_all"
	TransitionCollectivePermute TransitionKind = "collective_permute"
	TransitionMixed             TransitionKind = "mixed"
)

// Transition describes one minimal collective transition between shardings.
type Transition struct {
	Tensor          string            `json:"tensor,omitempty"`
	Kind            TransitionKind    `json:"kind"`
	Axis            string            `json:"axis"`
	FromDim         int               `json:"from_dim"`
	ToDim           int               `json:"to_dim"`
	From            ir.TensorSharding `json:"from"`
	To              ir.TensorSharding `json:"to"`
	Bytes           float64           `json:"bytes"`
	VolumeBytes     float64           `json:"volume_bytes"`
	TimeMs          float64           `json:"time_ms"`
	UnreducedBefore bool              `json:"unreduced_before,omitempty"`
	UnreducedAfter  bool              `json:"unreduced_after,omitempty"`
	Description     string            `json:"description"`
}

func singleTransitionCost(model MeshCostModel, axis string, bytes float64, factor float64) (volume, ms float64) {
	link := model.Link(axis)
	group := link.Size
	if group <= 1 {
		return 0, 0
	}
	volume = TransitBytes(bytes, group) * factor
	ms = model.AlphaMs + link.LatencyUs/1000.0 + TransferMs(volume, link.BandwidthGBs)
	return volume, ms
}

// AnalyzeTensorReshard returns the minimal list of collective transitions
// needed to convert tensor from sharding `from` to `to`. A replicated tensor
// can be sliced locally into a sharded one at zero communication cost.
func AnalyzeTensorReshard(tensor string, shape ir.TensorShape, dtype ir.DType, from, to ir.TensorSharding, model MeshCostModel) []Transition {
	if from.Key() == to.Key() {
		return nil
	}
	elems := shape.NumElements()
	if elems < 0 {
		elems = 0
	}
	bytes := float64(elems) * dtype.Bytes()
	fromLoc := axisLocations(from)
	toLoc := axisLocations(to)
	fromUnred, toUnred := map[string]bool{}, map[string]bool{}
	for _, a := range from.Unreduced {
		fromUnred[a.Name] = true
	}
	for _, a := range to.Unreduced {
		toUnred[a.Name] = true
	}
	axisSet := map[string]bool{}
	for a := range fromLoc {
		axisSet[a] = true
	}
	for a := range toLoc {
		axisSet[a] = true
	}
	for a := range fromUnred {
		axisSet[a] = true
	}
	for a := range toUnred {
		axisSet[a] = true
	}
	axes := make([]string, 0, len(axisSet))
	for a := range axisSet {
		axes = append(axes, a)
	}
	sort.Strings(axes)
	var out []Transition
	makeTransition := func(kind TransitionKind, axis string, fromDim, toDim int, factor float64, desc string) {
		volume, ms := singleTransitionCost(model, axis, bytes, factor)
		out = append(out, Transition{
			Tensor: tensor, Kind: kind, Axis: axis, FromDim: fromDim, ToDim: toDim,
			From: from, To: to, Bytes: bytes, VolumeBytes: volume, TimeMs: ms,
			UnreducedBefore: fromUnred[axis], UnreducedAfter: toUnred[axis],
			Description: desc,
		})
	}
	for _, axis := range axes {
		fd, fSharded := fromLoc[axis]
		td, tSharded := toLoc[axis]
		fU, tU := fromUnred[axis], toUnred[axis]
		if !fSharded {
			fd = -1
		}
		if !tSharded {
			td = -1
		}
		switch {
		case fSharded && !tSharded:
			if fU && !tU {
				makeTransition(TransitionAllReduce, axis, fd, td, 2, fmt.Sprintf("drop sharding on %s and reduce partial sums with all_reduce", axis))
			} else {
				makeTransition(TransitionAllGather, axis, fd, td, 1, fmt.Sprintf("assemble shards on %s with all_gather", axis))
			}
		case !fSharded && tSharded:
			if fU && !tU {
				makeTransition(TransitionReduceScatter, axis, fd, td, 1, fmt.Sprintf("reduce partial sums and keep %s sharded with reduce_scatter", axis))
			}
			// Replicated -> sharded is a local slice; no transition emitted.
		case fSharded && tSharded:
			switch {
			case fd != td:
				makeTransition(TransitionAllToAll, axis, fd, td, 1, fmt.Sprintf("move axis %s from dim %d to dim %d with all_to_all", axis, fd, td))
			case fU && !tU:
				makeTransition(TransitionReduceScatter, axis, fd, td, 1, fmt.Sprintf("reduce-scatter unreduced axis %s across its sharded dimension", axis))
			}
		default:
			if fU && !tU {
				makeTransition(TransitionAllReduce, axis, -1, -1, 2, fmt.Sprintf("reduce replicated partial sums on %s with all_reduce", axis))
			}
		}
	}
	return out
}

// AnalyzeReshard is the tensor-name-free variant of AnalyzeTensorReshard.
func AnalyzeReshard(shape ir.TensorShape, dtype ir.DType, from, to ir.TensorSharding, model MeshCostModel) []Transition {
	return AnalyzeTensorReshard("", shape, dtype, from, to, model)
}

// AnalyzeGraphReshard classifies transitions for every tensor whose sharding
// differs between from and to. Missing entries default to replicated.
func AnalyzeGraphReshard(g *ir.ComputationGraph, from, to map[string]ir.TensorSharding, model MeshCostModel) []Transition {
	if g == nil {
		return nil
	}
	names := make([]string, 0, len(g.Tensors))
	for name := range g.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	var out []Transition
	for _, name := range names {
		t := g.Tensors[name]
		f := ir.TensorSharding{Mesh: g.Mesh.Name}
		if s, ok := from[name]; ok {
			f = s
		}
		toS := ir.TensorSharding{Mesh: g.Mesh.Name}
		if s, ok := to[name]; ok {
			toS = s
		}
		f.EnsureDims(t.Shape.Rank())
		toS.EnsureDims(t.Shape.Rank())
		out = append(out, AnalyzeTensorReshard(name, t.Shape, t.DType, f, toS, model)...)
	}
	return out
}

// ClassifyTransitions returns the single minimal collective kind when all
// transitions agree, "none" when empty, or "mixed" otherwise.
func ClassifyTransitions(ts []Transition) TransitionKind {
	if len(ts) == 0 {
		return TransitionNone
	}
	first := ts[0].Kind
	for _, t := range ts[1:] {
		if t.Kind != first {
			return TransitionMixed
		}
	}
	return first
}

// MinimalCollectives returns the deduplicated kinds present in transitions, in
// deterministic order.
func MinimalCollectives(ts []Transition) []TransitionKind {
	seen := map[TransitionKind]bool{}
	var out []TransitionKind
	for _, t := range ts {
		if !seen[t.Kind] {
			seen[t.Kind] = true
			out = append(out, t.Kind)
		}
	}
	return out
}

// SummarizeTransitions returns total volume, time, and a compact description.
func SummarizeTransitions(ts []Transition) (volumeBytes, timeMs float64, summary string) {
	for _, t := range ts {
		volumeBytes += t.VolumeBytes
		timeMs += t.TimeMs
	}
	if len(ts) == 0 {
		return 0, 0, "none"
	}
	kinds := MinimalCollectives(ts)
	parts := make([]string, 0, len(kinds))
	for _, k := range kinds {
		parts = append(parts, string(k))
	}
	summary = joinComma(parts)
	return volumeBytes, timeMs, summary
}
