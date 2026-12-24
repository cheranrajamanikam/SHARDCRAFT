package shardy

import (
	"fmt"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// ShardingCandidate is one alternative sharding for a tensor, typically
// produced by sharding one previously unsharded open dimension.
type ShardingCandidate struct {
	Tensor      string            `json:"tensor"`
	Sharding    ir.TensorSharding `json:"sharding"`
	Dim         int               `json:"dim"`
	Axis        string            `json:"axis,omitempty"`
	Kind        string            `json:"kind"`
	Score       float64           `json:"score"`
	LocalBytes  float64           `json:"local_bytes"`
	Description string            `json:"description"`
}

// CandidateOptions controls candidate generation.
type CandidateOptions struct {
	MaxCandidates      int      `json:"max_candidates"`
	IncludeReplication bool     `json:"include_replication"`
	AxisOrder          []string `json:"axis_order,omitempty"`
	PreferBatch        bool     `json:"prefer_batch"`
	AllowMultiAxis     bool     `json:"allow_multi_axis"`
}

// DefaultCandidateOptions returns bounded, deterministic candidate settings.
func DefaultCandidateOptions() CandidateOptions {
	return CandidateOptions{MaxCandidates: 8, IncludeReplication: true, PreferBatch: true, AllowMultiAxis: true}
}

// CandidateSet groups all generated alternatives for one tensor.
type CandidateSet struct {
	Tensor     string              `json:"tensor"`
	Base       ir.TensorSharding   `json:"base"`
	Candidates []ShardingCandidate `json:"candidates"`
}

func candidateAxisOrder(mesh ir.DeviceMesh, order []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, ax := range order {
		if _, ok := mesh.Axis(ax); ok && !seen[ax] {
			seen[ax] = true
			out = append(out, ax)
		}
	}
	// Add remaining axes in canonical round order (DP, TP, ZeRO, EP, PP), then
	// mesh declaration order for custom axes.
	rounds := []PriorityRound{RoundDP, RoundTP, RoundZeRO, RoundEP, RoundPP}
	for _, round := range rounds {
		for _, ax := range mesh.Axes {
			if !seen[ax.Name] && roundForAxisName(ax.Name) == round {
				seen[ax.Name] = true
				out = append(out, ax.Name)
			}
		}
	}
	for _, ax := range mesh.Axes {
		if !seen[ax.Name] {
			seen[ax.Name] = true
			out = append(out, ax.Name)
		}
	}
	return out
}

// GenerateTensorCandidates enumerates open-dimension sharding candidates for
// one tensor. Candidates always pass ValidateShape and use each mesh axis at
// most once. The base sharding is included when IncludeReplication is set.
func GenerateTensorCandidates(t *ir.TensorNode, mesh ir.DeviceMesh, current ir.TensorSharding, order []string, opts CandidateOptions) []ShardingCandidate {
	if t == nil {
		return nil
	}
	if opts.MaxCandidates == 0 {
		opts.MaxCandidates = DefaultCandidateOptions().MaxCandidates
	}
	base := current.Clone()
	if base.Mesh == "" {
		base.Mesh = mesh.Name
	}
	base.EnsureDims(t.Shape.Rank())
	seen := map[string]bool{}
	var cands []ShardingCandidate
	add := func(cand ir.TensorSharding, dim int, axis, kind, desc string) {
		cand.EnsureDims(t.Shape.Rank())
		if cand.Mesh == "" {
			cand.Mesh = mesh.Name
		}
		key := cand.Key()
		if seen[key] {
			return
		}
		if err := cand.ValidateShape(mesh, t.Shape); err != nil {
			return
		}
		seen[key] = true
		localBytes := cand.LocalBytes(mesh, t.Shape, t.DType)
		full := t.Bytes()
		score := full - localBytes
		if opts.PreferBatch && dim >= 0 && dim < t.Shape.Rank() {
			// Mildly prefer sharding the largest leading dimension (batch) if
			// all else is equal.
			if dim == 0 {
				score += 1
			}
		}
		cands = append(cands, ShardingCandidate{
			Tensor: t.Name, Sharding: cand, Dim: dim, Axis: axis, Kind: kind,
			Score: score, LocalBytes: localBytes, Description: desc,
		})
	}
	// Base candidate.
	add(base, -1, "", "base", "current sharding")
	// Explicitly replicated alternative when no closed dimension pins the
	// tensor to its current sharding.
	if len(base.AllAxes()) > 0 && opts.IncludeReplication {
		repl := ir.TensorSharding{Mesh: base.Mesh}
		repl.EnsureDims(t.Shape.Rank())
		allowed := true
		for d, dim := range base.Dims {
			if dim.Closed && len(dim.Axes) > 0 {
				allowed = false
				break
			}
			if dim.Closed {
				repl.Dims[d].Closed = true
				repl.Dims[d].Priority = dim.Priority
			}
		}
		if allowed {
			add(repl, -1, "", "replicated", "replicated baseline")
		}
	}
	axes := candidateAxisOrder(mesh, opts.AxisOrder)
	for d, dim := range base.Dims {
		if dim.Closed || d >= t.Shape.Rank() {
			continue
		}
		curProd, err := base.AxisProduct(mesh, d)
		if err != nil {
			curProd = 1
		}
		for _, axis := range axes {
			if _, used := AxisAlreadyUsed(base, axis); used {
				continue
			}
			ax, ok := mesh.Axis(axis)
			if !ok || t.Shape[d]%int64(curProd*ax.Size) != 0 {
				continue
			}
			cand := base.Clone()
			cand.EnsureDims(t.Shape.Rank())
			cand.Dims[d].Axes = append(cand.Dims[d].Axes, ir.AxisRef{Name: axis})
			add(cand, d, axis, "shard_dim", fmt.Sprintf("shard dim %d on axis %s", d, axis))
		}
	}
	// Multi-axis combinations for an unsharded open dimension (e.g. TP+DP).
	if opts.AllowMultiAxis {
		baseCount := len(cands)
		for d, dim := range base.Dims {
			if dim.Closed || len(dim.Axes) > 0 || d >= t.Shape.Rank() {
				continue
			}
			for i := 0; i < len(axes); i++ {
				for j := i + 1; j < len(axes); j++ {
					a, oka := mesh.Axis(axes[i])
					b, okb := mesh.Axis(axes[j])
					if !oka || !okb {
						continue
					}
					if int64(a.Size*b.Size) > 0 && t.Shape[d]%int64(a.Size*b.Size) != 0 {
						continue
					}
					cand := base.Clone()
					cand.EnsureDims(t.Shape.Rank())
					cand.Dims[d].Axes = []ir.AxisRef{{Name: axes[i]}, {Name: axes[j]}}
					add(cand, d, axes[i]+"+"+axes[j], "shard_dim_combo", fmt.Sprintf("shard dim %d on axes %s,%s", d, axes[i], axes[j]))
				}
			}
		}
		_ = baseCount
	}
	sort.SliceStable(cands, func(i, j int) bool {
		if cands[i].Score != cands[j].Score {
			return cands[i].Score > cands[j].Score
		}
		return cands[i].Sharding.Key() < cands[j].Sharding.Key()
	})
	if opts.MaxCandidates > 0 && len(cands) > opts.MaxCandidates {
		cands = cands[:opts.MaxCandidates]
	}
	return cands
}

// GenerateCandidates runs GenerateTensorCandidates for every tensor in g in
// deterministic tensor-name order. current may be nil or partial; missing
// entries start replicated.
func GenerateCandidates(g *ir.ComputationGraph, current map[string]ir.TensorSharding, opts CandidateOptions) []CandidateSet {
	if g == nil {
		return nil
	}
	rounds := DefaultRoundSpecs(g.Mesh)
	var axisOrder []string
	for _, spec := range rounds {
		axisOrder = append(axisOrder, spec.Axes...)
	}
	names := make([]string, 0, len(g.Tensors))
	for name := range g.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	out := make([]CandidateSet, 0, len(names))
	for _, name := range names {
		t := g.Tensors[name]
		base := ir.TensorSharding{Mesh: g.Mesh.Name}
		base.EnsureDims(t.Shape.Rank())
		if current != nil {
			if seed, ok := current[name]; ok {
				base = seed.Clone()
			} else if t.Sharding != nil {
				base = t.Sharding.Clone()
			}
		} else if t.Sharding != nil {
			base = t.Sharding.Clone()
		}
		base.EnsureDims(t.Shape.Rank())
		cands := GenerateTensorCandidates(t, g.Mesh, base, axisOrder, opts)
		out = append(out, CandidateSet{Tensor: name, Base: base, Candidates: cands})
	}
	return out
}
