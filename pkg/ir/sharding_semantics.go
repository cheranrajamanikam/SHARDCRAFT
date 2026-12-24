package ir

import (
	"fmt"
	"sort"
	"strings"
)

// Validate checks that a tensor sharding references known mesh axes exactly
// once overall and does not exceed the tensor rank.
func (ts TensorSharding) Validate(mesh DeviceMesh, rank int) error {
	if len(ts.Dims) > rank {
		return fmt.Errorf("sharding has %d dims for rank-%d tensor", len(ts.Dims), rank)
	}
	seen := map[string]bool{}
	for i, d := range ts.Dims {
		if d.Closed && len(d.Axes) == 0 {
			return fmt.Errorf("dimension %d is closed but has no sharding axes", i)
		}
		for _, a := range d.Axes {
			if _, ok := mesh.Axis(a.Name); !ok {
				return fmt.Errorf("dimension %d references unknown mesh axis %q", i, a.Name)
			}
			if seen[a.Name] {
				return fmt.Errorf("mesh axis %q appears more than once in sharding", a.Name)
			}
			seen[a.Name] = true
		}
	}
	for _, a := range ts.Unreduced {
		if _, ok := mesh.Axis(a.Name); !ok {
			return fmt.Errorf("unreduced set references unknown mesh axis %q", a.Name)
		}
	}
	if ts.Mesh != "" && mesh.Name != "" && ts.Mesh != mesh.Name {
		return fmt.Errorf("sharding targets mesh @%s but graph mesh is @%s", ts.Mesh, mesh.Name)
	}
	return nil
}

// Validate checks sharding validity and mesh-divisibility against shape.
func (ts TensorSharding) ValidateShape(mesh DeviceMesh, shape TensorShape) error {
	if err := ts.Validate(mesh, shape.Rank()); err != nil {
		return err
	}
	for i, d := range ts.Dims {
		if len(d.Axes) == 0 {
			continue
		}
		names := make([]string, len(d.Axes))
		for j, a := range d.Axes {
			names[j] = a.Name
		}
		prod, err := mesh.AxisProduct(names)
		if err != nil {
			return fmt.Errorf("dimension %d: %w", i, err)
		}
		if prod > 0 && shape[i]%int64(prod) != 0 {
			return fmt.Errorf("dimension %d extent %d is not divisible by axis product %d (%s)", i, shape[i], prod, strings.Join(names, "*"))
		}
	}
	return nil
}

// AxisProduct returns the total sharding factor for tensor dimension dim.
func (ts TensorSharding) AxisProduct(mesh DeviceMesh, dim int) (int, error) {
	if dim < 0 || dim >= len(ts.Dims) {
		return 1, nil
	}
	names := ts.AxisNames(dim)
	if len(names) == 0 {
		return 1, nil
	}
	return mesh.AxisProduct(names)
}

// LocalShape computes the per-device shape after applying sharding. The second
// result is false when some sharded dimension is not evenly divisible.
func (ts TensorSharding) LocalShape(mesh DeviceMesh, shape TensorShape) (TensorShape, bool) {
	out := make(TensorShape, shape.Rank())
	exact := true
	for i, extent := range shape {
		prod, err := ts.AxisProduct(mesh, i)
		if err != nil || prod <= 0 {
			out[i] = extent
			exact = false
			continue
		}
		local, ok := LocalExtent(extent, prod)
		out[i] = local
		if !ok {
			exact = false
		}
	}
	return out, exact
}

// LocalElements returns the number of elements resident on one device.
func (ts TensorSharding) LocalElements(mesh DeviceMesh, shape TensorShape) int64 {
	local, _ := ts.LocalShape(mesh, shape)
	return local.NumElements()
}

// LocalBytes returns the per-device footprint for dtype.
func (ts TensorSharding) LocalBytes(mesh DeviceMesh, shape TensorShape, dtype DType) float64 {
	return float64(ts.LocalElements(mesh, shape)) * dtype.Bytes()
}

// ClosedDims returns sorted tensor dimensions that are closed to propagation.
func (ts TensorSharding) ClosedDims() []int {
	var out []int
	for i, d := range ts.Dims {
		if d.Closed {
			out = append(out, i)
		}
	}
	return out
}

// CheckClosedCompatible rejects a transition that changes a closed dimension.
// This implements the closed-dimension invariant from Shardy: pinning a dim
// prevents later propagation rounds from splitting, merging, or removing axes.
func (ts TensorSharding) CheckClosedCompatible(next TensorSharding) error {
	for i, cur := range ts.Dims {
		if !cur.Closed {
			continue
		}
		if i >= len(next.Dims) {
			return fmt.Errorf("closed dimension %d missing from target sharding", i)
		}
		if !axisSetsEqual(cur.Axes, next.Dims[i].Axes) {
			return fmt.Errorf("closed dimension %d cannot change from {%s} to {%s}", i, axisNames(cur.Axes), axisNames(next.Dims[i].Axes))
		}
	}
	return nil
}

// MergeClosed transfers closed pins from an existing sharding into an updated
// one after verifying compatibility.
func (ts TensorSharding) MergeClosed(existing TensorSharding) (TensorSharding, error) {
	out := ts.Clone()
	if err := existing.CheckClosedCompatible(out); err != nil {
		return existing.Clone(), err
	}
	for i := range out.Dims {
		if i < len(existing.Dims) && existing.Dims[i].Closed {
			out.Dims[i].Closed = true
			out.Dims[i].Priority = existing.Dims[i].Priority
		}
	}
	return out, nil
}

// SplitLargestAxis replaces the largest open sharding candidate with axis. It
// returns true when the sharding changed. Closed dims are never modified.
func SplitAxis(ts *TensorSharding, mesh DeviceMesh, shape TensorShape, dim int, axis string) bool {
	if ts == nil || dim < 0 || dim >= shape.Rank() || dim >= len(ts.Dims) {
		return false
	}
	if ts.Dims[dim].Closed || ts.DimHasAxis(dim, axis) {
		return false
	}
	if _, ok := mesh.Axis(axis); !ok {
		return false
	}
	for _, d := range ts.Dims {
		for _, a := range d.Axes {
			if a.Name == axis {
				return false
			}
		}
	}
	prod, _ := ts.AxisProduct(mesh, dim)
	ax, _ := mesh.Axis(axis)
	if prod*ax.Size > 0 && shape[dim]%int64(prod*ax.Size) != 0 {
		return false
	}
	ts.Dims[dim].Axes = append(ts.Dims[dim].Axes, A(axis))
	return true
}

// AddUnreduced records an unreduced axis if not already present.
func (ts *TensorSharding) AddUnreduced(axis string) bool {
	for _, a := range ts.Unreduced {
		if a.Name == axis {
			return false
		}
	}
	ts.Unreduced = append(ts.Unreduced, A(axis))
	return true
}

// RemoveUnreduced removes an axis from the unreduced set.
func (ts *TensorSharding) RemoveUnreduced(axis string) bool {
	for i, a := range ts.Unreduced {
		if a.Name == axis {
			ts.Unreduced = append(ts.Unreduced[:i], ts.Unreduced[i+1:]...)
			return true
		}
	}
	return false
}

// HasUnreduced reports whether axis is unreduced.
func (ts TensorSharding) HasUnreduced(axis string) bool {
	for _, a := range ts.Unreduced {
		if a.Name == axis {
			return true
		}
	}
	return false
}

// SortedUnreduced returns unreduced axis names sorted canonically.
func (ts TensorSharding) SortedUnreduced() []string {
	out := ts.UnreducedNames()
	sort.Strings(out)
	return out
}

// ShardingPerValue.Validate checks each value sharding against the mesh.
func (s ShardingPerValue) Validate(numValues int, mesh DeviceMesh) error {
	if len(s) != numValues {
		return fmt.Errorf("expected %d value shardings, got %d", numValues, len(s))
	}
	for i, ts := range s {
		if err := ts.Validate(mesh, len(ts.Dims)); err != nil {
			return fmt.Errorf("value %d: %w", i, err)
		}
	}
	return nil
}

// ClonePerValue deep-copies a per-value sharding slice.
func ClonePerValue(in ShardingPerValue) ShardingPerValue {
	out := make(ShardingPerValue, len(in))
	for i, s := range in {
		out[i] = s.Clone()
	}
	return out
}

func axisNames(axes []AxisRef) string {
	parts := make([]string, len(axes))
	for i, a := range axes {
		parts[i] = a.Name
	}
	return strings.Join(parts, ", ")
}

func axisSetsEqual(a, b []AxisRef) bool {
	if len(a) != len(b) {
		return false
	}
	x := make([]string, len(a))
	y := make([]string, len(b))
	for i := range a {
		x[i] = a[i].String()
		y[i] = b[i].String()
	}
	sort.Strings(x)
	sort.Strings(y)
	for i := range x {
		if x[i] != y[i] {
			return false
		}
	}
	return true
}
