package shardy

import (
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// ConflictPolicy controls how competing sharding axes are resolved when two
// axes cannot both shard the same tensor dimension (their product does not
// divide the extent, or one axis is already consumed by another dimension).
type ConflictPolicy struct {
	// PreferBatch gives batch/token dimensions and batch-like axes priority.
	PreferBatch bool `json:"prefer_batch"`
	// PreferLargestExtent ranks axes by mesh extent, largest first.
	PreferLargestExtent bool `json:"prefer_largest_extent"`
	// PreferBatchAxes names axes that receive the batch preference.
	PreferBatchAxes []string `json:"prefer_batch_axes,omitempty"`
	// AxisRank optionally pins a global axis ordering (lower wins).
	AxisRank map[string]int `json:"axis_rank,omitempty"`
}

// DefaultConflictPolicy prefers batch dimensions and larger mesh extents,
// breaking remaining ties lexicographically for deterministic results.
func DefaultConflictPolicy() ConflictPolicy {
	return ConflictPolicy{
		PreferBatch:         true,
		PreferLargestExtent: true,
		PreferBatchAxes:     []string{"data", "dp", "batch", "token"},
	}
}

// ConflictDecision describes why an axis set won a conflict.
type ConflictDecision struct {
	Axes     []string `json:"axes"`
	Dropped  []string `json:"dropped,omitempty"`
	Score    float64  `json:"score"`
	Reason   string   `json:"reason"`
	BatchDim bool     `json:"batch_dim"`
}

// IsBatchDim reports whether the dimension is a batch/token axis for an op
// according to its sharding rule factors.
func IsBatchDim(rule OpShardingRule, ref TensorDimRef) bool {
	for _, f := range rule.Factors {
		if f.Kind != FactorBatch && f.Kind != FactorToken && f.Kind != FactorSequence {
			continue
		}
		for _, d := range f.Dims {
			if d == ref {
				return true
			}
		}
	}
	return false
}

// LargestDimPreference returns the dimensions of shape sorted by extent
// descending with earlier dimensions winning ties. Useful for choosing which
// dimension receives a scarce mesh axis.
func LargestDimPreference(shape ir.TensorShape) []int {
	order := make([]int, shape.Rank())
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool {
		return shape[order[i]] > shape[order[j]]
	})
	return order
}

// AxisScore computes the heuristic desirability of an axis candidate.
func (p ConflictPolicy) AxisScore(c AxisCandidate, batchDim bool) float64 {
	score := 0.0
	if p.PreferLargestExtent {
		score += c.Extent * 1e6
	}
	if p.PreferBatch {
		batch := c.IsBatch
		for _, a := range p.PreferBatchAxes {
			if a == c.Axis {
				batch = true
				break
			}
		}
		if batch {
			score += 1e15
		}
	}
	if rank, ok := p.AxisRank[c.Axis]; ok {
		score += float64(1000-rank) * 1e12
	}
	if c.Priority != 0 {
		score += float64(1000-c.Priority) * 1e9
	}
	return score
}

// ResolveAxisConflict selects the best compatible subset of candidates for one
// tensor dimension. Existing axes are preserved when tied with an incoming
// axis so repeated propagation is monotone and idempotent. The returned axes
// are ordered by descending score and their product is guaranteed to divide the
// dimension extent.
func ResolveAxisConflict(mesh ir.DeviceMesh, shape ir.TensorShape, dim int, candidates []AxisCandidate, policy ConflictPolicy, batchDim bool) ConflictDecision {
	decision := ConflictDecision{BatchDim: batchDim}
	if dim < 0 || dim >= shape.Rank() {
		decision.Reason = "dimension out of range"
		return decision
	}
	merged := map[string]AxisCandidate{}
	index := map[string]int{}
	for i, c := range candidates {
		if c.Axis == "" {
			continue
		}
		if existing, ok := merged[c.Axis]; ok {
			if c.Priority != 0 && (existing.Priority == 0 || c.Priority < existing.Priority) {
				existing.Priority = c.Priority
			}
			existing.IsBatch = existing.IsBatch || c.IsBatch
			if c.Extent > existing.Extent {
				existing.Extent = c.Extent
			}
			merged[c.Axis] = existing
			continue
		}
		merged[c.Axis] = c
		index[c.Axis] = i
	}
	if len(merged) == 0 {
		decision.Reason = "no candidate axes"
		return decision
	}
	unique := make([]AxisCandidate, 0, len(merged))
	for _, c := range merged {
		if c.Extent == 0 {
			if ax, ok := mesh.Axis(c.Axis); ok {
				c.Extent = float64(ax.Size)
			}
		}
		unique = append(unique, c)
	}
	// Higher score wins. On ties keep original candidate order (earlier wins),
	// which places existing axes before freshly incoming ones.
	sort.SliceStable(unique, func(i, j int) bool {
		si := policy.AxisScore(unique[i], batchDim)
		sj := policy.AxisScore(unique[j], batchDim)
		if si != sj {
			return si > sj
		}
		return index[unique[i].Axis] < index[unique[j].Axis]
	})
	var chosen []string
	prod := 1
	for _, c := range unique {
		ax, ok := mesh.Axis(c.Axis)
		if !ok {
			decision.Dropped = append(decision.Dropped, c.Axis)
			continue
		}
		if shape[dim]%int64(prod*ax.Size) != 0 {
			decision.Dropped = append(decision.Dropped, c.Axis)
			continue
		}
		chosen = append(chosen, c.Axis)
		prod *= ax.Size
	}
	decision.Axes = chosen
	decision.Score = 0
	for _, name := range chosen {
		c := merged[name]
		decision.Score += policy.AxisScore(c, batchDim)
	}
	if len(decision.Dropped) > 0 {
		decision.Reason = "conflict resolved: dropped incompatible axes"
	} else if len(chosen) > 1 {
		decision.Reason = "compatible axes combined"
	} else {
		decision.Reason = "single axis selected"
	}
	return decision
}

// ChooseWinningAxis resolves a one-dimensional conflict between existing and
// incoming axis names using the policy. It returns the winning axis or "".
func ChooseWinningAxis(mesh ir.DeviceMesh, shape ir.TensorShape, dim int, existing, incoming []string, policy ConflictPolicy, batchDim bool) string {
	var cands []AxisCandidate
	for _, a := range existing {
		cands = append(cands, AxisCandidate{Axis: a, FromGroup: true})
	}
	for _, a := range incoming {
		cands = append(cands, AxisCandidate{Axis: a, IsBatch: batchDim})
	}
	d := ResolveAxisConflict(mesh, shape, dim, cands, policy, batchDim)
	if len(d.Axes) == 0 {
		return ""
	}
	return d.Axes[0]
}

// BestAxisForExtent returns the first mesh axis in priority order whose size
// divides extent and is not currently used by ts. Candidates are ranked by
// batch preference, then size, then error/success.
func BestAxisForExtent(mesh ir.DeviceMesh, ts ir.TensorSharding, shape ir.TensorShape, dim int, policy ConflictPolicy, batchDim bool, excluded map[string]bool) (string, bool) {
	if dim < 0 || dim >= shape.Rank() || dim >= len(ts.Dims) || ts.Dims[dim].Closed {
		return "", false
	}
	cands := make([]AxisCandidate, 0, len(mesh.Axes))
	for _, ax := range mesh.Axes {
		if excluded != nil && excluded[ax.Name] {
			continue
		}
		if _, used := AxisAlreadyUsed(ts, ax.Name); used {
			continue
		}
		cands = append(cands, AxisCandidate{Axis: ax.Name, Extent: float64(ax.Size), IsBatch: batchDim, Priority: ax.Size})
	}
	d := ResolveAxisConflict(mesh, shape, dim, cands, policy, batchDim)
	if len(d.Axes) == 0 {
		return "", false
	}
	return d.Axes[0], true
}
