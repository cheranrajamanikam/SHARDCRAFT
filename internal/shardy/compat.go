package shardy

import (
	"fmt"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// AxisCandidate is a sharding axis proposed for a tensor dimension.
type AxisCandidate struct {
	Axis      string
	Round     int
	Priority  int
	Extent    float64
	IsBatch   bool
	FromGroup bool
}

// ShardingCompatibility reports whether a set of axes can shard a dimension.
type ShardingCompatibility struct {
	OK      bool     `json:"ok"`
	Axes    []string `json:"axes"`
	Product int      `json:"product"`
	Extent  int64    `json:"extent"`
	Local   int64    `json:"local"`
	Reason  string   `json:"reason,omitempty"`
}

// CheckCompatibility validates an axis set against mesh and extent divisibility.
func CheckCompatibility(mesh ir.DeviceMesh, shape ir.TensorShape, dim int, axes []string) ShardingCompatibility {
	out := ShardingCompatibility{Axes: append([]string(nil), axes...)}
	if dim < 0 || dim >= shape.Rank() {
		out.Reason = fmt.Sprintf("dimension %d out of range for rank %d", dim, shape.Rank())
		return out
	}
	out.Extent = shape[dim]
	prod, err := mesh.AxisProduct(axes)
	if err != nil {
		out.Reason = err.Error()
		return out
	}
	out.Product = prod
	if prod > 0 && shape[dim]%int64(prod) != 0 {
		out.Reason = fmt.Sprintf("extent %d not divisible by axis product %d", shape[dim], prod)
		return out
	}
	out.Local = shape[dim] / int64(prod)
	out.OK = true
	return out
}

// AxisAlreadyUsed reports whether axis shards any dimension of ts.
func AxisAlreadyUsed(ts ir.TensorSharding, axis string) (int, bool) {
	for d, dim := range ts.Dims {
		for _, a := range dim.Axes {
			if a.Name == axis || (len(a.SubAxes) > 0 && a.SubAxes[0] == axis) {
				return d, true
			}
		}
	}
	return -1, false
}

// AddAxisCompat adds axis to dim if compatible, open, and not already used.
func AddAxisCompat(ts *ir.TensorSharding, mesh ir.DeviceMesh, shape ir.TensorShape, dim int, axis string) (bool, string) {
	if ts == nil || dim < 0 || dim >= len(ts.Dims) || dim >= shape.Rank() {
		return false, "dimension out of range"
	}
	if ts.Dims[dim].Closed {
		return false, "dimension is closed"
	}
	if usedDim, used := AxisAlreadyUsed(*ts, axis); used {
		if usedDim == dim {
			return false, ""
		}
		return false, fmt.Sprintf("axis %s already shards dimension %d", axis, usedDim)
	}
	cur := ts.AxisNames(dim)
	next := append(append([]string(nil), cur...), axis)
	compat := CheckCompatibility(mesh, shape, dim, next)
	if !compat.OK {
		return false, compat.Reason
	}
	ts.Dims[dim].Axes = append(ts.Dims[dim].Axes, ir.AxisRef{Name: axis})
	return true, ""
}

// SplitAxisRef splits a composite axis reference (e.g. a sub-axis such as
// "data" with children ["dp0","dp1"]) into atomic AxisRefs. When no sub-axes
// exist it returns the reference unchanged.
func SplitAxisRef(ref ir.AxisRef) []ir.AxisRef {
	if len(ref.SubAxes) == 0 {
		return []ir.AxisRef{{Name: ref.Name}}
	}
	out := make([]ir.AxisRef, 0, len(ref.SubAxes))
	for _, sub := range ref.SubAxes {
		out = append(out, ir.AxisRef{Name: ref.Name, SubAxes: []string{sub}})
	}
	return out
}

// SplitDimensionSharding rewrites composite axis refs inside a dimension.
func SplitDimensionSharding(dim ir.DimensionSharding) ir.DimensionSharding {
	out := ir.DimensionSharding{Closed: dim.Closed, Priority: dim.Priority}
	for _, a := range dim.Axes {
		out.Axes = append(out.Axes, SplitAxisRef(a)...)
	}
	return out
}

// RankCandidates orders candidate axes by round, batch preference, extent, and
// axis name, then greedily keeps those whose combined product divides extent.
func RankCandidates(mesh ir.DeviceMesh, shape ir.TensorShape, dim int, candidates []AxisCandidate, preferBatch bool, existing ir.TensorSharding) []string {
	ordered := append([]AxisCandidate(nil), candidates...)
	sort.SliceStable(ordered, func(i, j int) bool {
		a, b := ordered[i], ordered[j]
		if a.Priority != b.Priority {
			return a.Priority < b.Priority
		}
		if preferBatch && a.IsBatch != b.IsBatch {
			return a.IsBatch
		}
		if a.Extent != b.Extent {
			return a.Extent > b.Extent
		}
		return a.Axis < b.Axis
	})
	chosen := append([]string(nil), existing.AxisNames(dim)...)
	for _, c := range ordered {
		already := false
		for _, n := range chosen {
			if n == c.Axis {
				already = true
				break
			}
		}
		if already {
			continue
		}
		if _, used := AxisAlreadyUsed(existing, c.Axis); used {
			continue
		}
		if compat := CheckCompatibility(mesh, shape, dim, append(append([]string(nil), chosen...), c.Axis)); compat.OK {
			chosen = append(chosen, c.Axis)
		}
	}
	return chosen
}

// AxisListString formats axes canonically.
func AxisListString(axes []string) string { return strings.Join(axes, "*") }
