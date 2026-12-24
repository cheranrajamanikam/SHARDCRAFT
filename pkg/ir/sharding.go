package ir

import (
	"fmt"
	"strings"
)

// AxisRef references a mesh axis inside a sharding attribute. SubAxes models a
// split of a physical axis and is preserved for future sub-axis refinement.
type AxisRef struct {
	Name    string   `json:"name" yaml:"name"`
	SubAxes []string `json:"sub_axes,omitempty" yaml:"sub_axes,omitempty"`
}

// A is shorthand for constructing an AxisRef.
func A(name string) AxisRef { return AxisRef{Name: name} }

// String renders the axis name, optionally with sub-axis factors.
func (a AxisRef) String() string {
	if len(a.SubAxes) == 0 {
		return a.Name
	}
	return a.Name + "(" + strings.Join(a.SubAxes, ",") + ")"
}

// DimensionSharding describes how one tensor dimension is partitioned. A closed
// dimension is pinned and may not be re-sharded by propagation.
type DimensionSharding struct {
	Axes     []AxisRef `json:"axes,omitempty" yaml:"axes,omitempty"`
	Closed   bool      `json:"closed,omitempty" yaml:"closed,omitempty"`
	Priority int       `json:"priority,omitempty" yaml:"priority,omitempty"`
}

// TensorSharding is the Shardy-style sharding of one tensor value.
type TensorSharding struct {
	Mesh      string              `json:"mesh" yaml:"mesh"`
	Dims      []DimensionSharding `json:"dims,omitempty" yaml:"dims,omitempty"`
	Unreduced []AxisRef           `json:"unreduced,omitempty" yaml:"unreduced,omitempty"`
}

// AxisNames returns the sharding axes attached to tensor dimension dim.
func (ts TensorSharding) AxisNames(dim int) []string {
	if dim < 0 || dim >= len(ts.Dims) {
		return nil
	}
	out := make([]string, 0, len(ts.Dims[dim].Axes))
	for _, a := range ts.Dims[dim].Axes {
		out = append(out, a.Name)
	}
	return out
}

// DimHasAxis reports whether tensor dimension dim is sharded on axis.
func (ts TensorSharding) DimHasAxis(dim int, axis string) bool {
	for _, n := range ts.AxisNames(dim) {
		if n == axis {
			return true
		}
	}
	return false
}

// AllAxes returns every sharding axis referenced by any dimension.
func (ts TensorSharding) AllAxes() []string {
	seen := map[string]bool{}
	var out []string
	for _, d := range ts.Dims {
		for _, a := range d.Axes {
			if !seen[a.Name] {
				seen[a.Name] = true
				out = append(out, a.Name)
			}
		}
	}
	return out
}

// UnreducedNames returns unreduced axis names in declaration order.
func (ts TensorSharding) UnreducedNames() []string {
	out := make([]string, len(ts.Unreduced))
	for i, a := range ts.Unreduced {
		out[i] = a.Name
	}
	return out
}

// UnreducedKey returns a canonical comma-joined sorted key of unreduced axes.
func (ts TensorSharding) UnreducedKey() string {
	return strings.Join(ts.UnreducedNames(), ",")
}

// IsReplicated reports whether no dimension or unreduced axis is sharded.
func (ts TensorSharding) IsReplicated() bool {
	for _, d := range ts.Dims {
		if len(d.Axes) > 0 {
			return false
		}
	}
	return len(ts.Unreduced) == 0
}

// Clone returns a deep copy.
func (ts TensorSharding) Clone() TensorSharding {
	out := TensorSharding{Mesh: ts.Mesh}
	if len(ts.Dims) > 0 {
		out.Dims = make([]DimensionSharding, len(ts.Dims))
		for i, d := range ts.Dims {
			out.Dims[i] = DimensionSharding{Closed: d.Closed, Priority: d.Priority}
			if len(d.Axes) > 0 {
				out.Dims[i].Axes = append([]AxisRef(nil), d.Axes...)
			}
		}
	}
	if len(ts.Unreduced) > 0 {
		out.Unreduced = append([]AxisRef(nil), ts.Unreduced...)
	}
	return out
}

// EnsureDims pads the per-dimension sharding list to rank dimensions.
func (ts *TensorSharding) EnsureDims(rank int) {
	for len(ts.Dims) < rank {
		ts.Dims = append(ts.Dims, DimensionSharding{})
	}
	if len(ts.Dims) > rank {
		ts.Dims = ts.Dims[:rank]
	}
}

// Normalize trims unreferenced dimensions and omits empty axis slices.
func (ts TensorSharding) Normalize(rank int) TensorSharding {
	out := ts.Clone()
	if len(out.Dims) > rank {
		out.Dims = out.Dims[:rank]
	}
	for len(out.Dims) < rank {
		out.Dims = append(out.Dims, DimensionSharding{})
	}
	return out
}

// Equal reports deep semantic equality, ignoring nil-vs-empty slices.
func (ts TensorSharding) Equal(other TensorSharding) bool {
	if ts.Mesh != other.Mesh || len(ts.Dims) != len(other.Dims) || len(ts.Unreduced) != len(other.Unreduced) {
		return false
	}
	for i := range ts.Dims {
		a, b := ts.Dims[i], other.Dims[i]
		if a.Closed != b.Closed || a.Priority != b.Priority || len(a.Axes) != len(b.Axes) {
			return false
		}
		for j := range a.Axes {
			if a.Axes[j].Name != b.Axes[j].Name || strings.Join(a.Axes[j].SubAxes, ",") != strings.Join(b.Axes[j].SubAxes, ",") {
				return false
			}
		}
	}
	for i := range ts.Unreduced {
		if ts.Unreduced[i].Name != other.Unreduced[i].Name {
			return false
		}
	}
	return true
}

// FormatAttr renders the canonical #sdy.sharding<...> attribute.
func (ts TensorSharding) FormatAttr() string {
	dims := make([]string, len(ts.Dims))
	for i, d := range ts.Dims {
		if len(d.Axes) == 0 {
			dims[i] = "{}"
			continue
		}
		parts := make([]string, len(d.Axes))
		for j, a := range d.Axes {
			parts[j] = fmt.Sprintf("%q", a.Name)
		}
		inner := "{" + strings.Join(parts, ", ") + "}"
		if d.Closed {
			inner += " closed"
		}
		if d.Priority != 0 {
			inner += " priority=" + itoa(d.Priority)
		}
		dims[i] = inner
	}
	attr := fmt.Sprintf("#sdy.sharding<@%s, [%s]", ts.Mesh, strings.Join(dims, ", "))
	if len(ts.Unreduced) > 0 {
		parts := make([]string, len(ts.Unreduced))
		for i, a := range ts.Unreduced {
			parts[i] = fmt.Sprintf("%q", a.Name)
		}
		attr += ", unreduced={" + strings.Join(parts, ", ") + "}"
	}
	return attr + ">"
}

// ShardingPerValue holds one sharding per result or operand of an op.
type ShardingPerValue []TensorSharding
