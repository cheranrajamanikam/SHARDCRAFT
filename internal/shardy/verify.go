package shardy

import (
	"fmt"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// ShardingViolation is one post-partitioning verification finding.
type ShardingViolation struct {
	Code    string `json:"code"`
	Tensor  string `json:"tensor,omitempty"`
	Op      string `json:"op,omitempty"`
	Dim     int    `json:"dim,omitempty"`
	Axis    string `json:"axis,omitempty"`
	Message string `json:"message"`
}

// PostVerificationReport summarizes sharding consistency and local shapes.
type PostVerificationReport struct {
	OK                 bool                      `json:"ok"`
	Issues             []ShardingViolation       `json:"issues,omitempty"`
	LocalShapes        map[string]ir.TensorShape `json:"local_shapes,omitempty"`
	LocalElements      map[string]int64          `json:"local_elements,omitempty"`
	LocalBytes         map[string]float64        `json:"local_bytes,omitempty"`
	CheckedTensors     int                       `json:"checked_tensors"`
	CheckedOps         int                       `json:"checked_ops"`
	ConstraintsChecked int                       `json:"constraints_checked"`
	UnreducedAxes      int                       `json:"unreduced_axes"`
	MaxLocalBytes      float64                   `json:"max_local_bytes"`
	MaxLocalTensor     string                    `json:"max_local_tensor,omitempty"`
}

func (r *PostVerificationReport) add(v ShardingViolation) {
	r.Issues = append(r.Issues, v)
}

// VerifyShardingConsistency validates schema, divisibility, closed-dimension
// constraints, and local shapes for a sharding assignment.
func VerifyShardingConsistency(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding) PostVerificationReport {
	rep := PostVerificationReport{
		LocalShapes:   map[string]ir.TensorShape{},
		LocalElements: map[string]int64{},
		LocalBytes:    map[string]float64{},
	}
	if g == nil {
		rep.add(ShardingViolation{Code: "V_NIL_GRAPH", Message: "graph is nil"})
		return rep
	}
	names := make([]string, 0, len(g.Tensors))
	for name := range g.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	normalized := make(map[string]ir.TensorSharding, len(names))
	for _, name := range names {
		t := g.Tensors[name]
		if t == nil {
			continue
		}
		rep.CheckedTensors++
		var ts ir.TensorSharding
		if shardings != nil {
			if s, ok := shardings[name]; ok {
				ts = s.Clone()
			} else if t.Sharding != nil {
				ts = t.Sharding.Clone()
			} else {
				ts = ir.TensorSharding{Mesh: g.Mesh.Name}
			}
		} else if t.Sharding != nil {
			ts = t.Sharding.Clone()
		} else {
			ts = ir.TensorSharding{Mesh: g.Mesh.Name}
		}
		if len(ts.Dims) > t.Shape.Rank() {
			rep.add(ShardingViolation{Code: "V_RANK_MISMATCH", Tensor: name, Message: fmt.Sprintf("sharding has %d dims for rank-%d tensor", len(ts.Dims), t.Shape.Rank())})
		}
		if ts.Mesh == "" {
			ts.Mesh = g.Mesh.Name
		}
		if ts.Mesh != g.Mesh.Name {
			rep.add(ShardingViolation{Code: "V_MESH_MISMATCH", Tensor: name, Message: fmt.Sprintf("sharding mesh %q does not match graph mesh %q", ts.Mesh, g.Mesh.Name)})
		}
		ts.EnsureDims(t.Shape.Rank())
		normalized[name] = ts
		if err := ts.ValidateShape(g.Mesh, t.Shape); err != nil {
			code := "V_SHARDING_INVALID"
			msg := err.Error()
			switch {
			case strings.Contains(msg, "divid") || strings.Contains(msg, "extent"):
				code = "V_DIVISIBILITY"
			case strings.Contains(msg, "duplicate") || strings.Contains(msg, "unknown") || strings.Contains(msg, "mesh"):
				code = "V_AXIS"
			case strings.Contains(msg, "closed"):
				code = "V_CLOSED"
			}
			rep.add(ShardingViolation{Code: code, Tensor: name, Message: msg})
			continue
		}
		local, exact := ts.LocalShape(g.Mesh, t.Shape)
		if !exact {
			rep.add(ShardingViolation{Code: "V_LOCAL_SHAPE", Tensor: name, Message: "local shape is not exact for the assigned axis products"})
			continue
		}
		localElems := ts.LocalElements(g.Mesh, t.Shape)
		localBytes := ts.LocalBytes(g.Mesh, t.Shape, t.DType)
		if localElems > t.Shape.NumElements() {
			rep.add(ShardingViolation{Code: "V_LOCAL_OVERFLOW", Tensor: name, Message: "local element count exceeds full tensor element count"})
		}
		rep.LocalShapes[name] = local
		rep.LocalElements[name] = localElems
		rep.LocalBytes[name] = localBytes
		if localBytes > rep.MaxLocalBytes {
			rep.MaxLocalBytes = localBytes
			rep.MaxLocalTensor = name
		}
		for _, ax := range ts.SortedUnreduced() {
			rep.UnreducedAxes++
			if _, ok := g.Mesh.Axis(ax); !ok {
				rep.add(ShardingViolation{Code: "V_UNREDUCED_AXIS", Tensor: name, Axis: ax, Message: fmt.Sprintf("unreduced axis %q is not in mesh %q", ax, g.Mesh.Name)})
			}
		}
	}
	// Explicit constraints must be honored by the final assignment.
	for _, c := range g.Constraints() {
		if c.Sharding == nil {
			continue
		}
		t, ok := g.Tensors[c.Target]
		if !ok {
			rep.add(ShardingViolation{Code: "V_CONSTRAINT_TARGET", Tensor: c.Target, Message: "sharding_constraint targets unknown tensor"})
			continue
		}
		rep.ConstraintsChecked++
		want := c.Sharding.Clone()
		want.EnsureDims(t.Shape.Rank())
		got, ok := normalized[c.Target]
		if !ok {
			rep.add(ShardingViolation{Code: "V_CONSTRAINT_MISMATCH", Tensor: c.Target, Message: "constrained tensor has no valid sharding"})
			continue
		}
		for d := 0; d < len(want.Dims); d++ {
			if !axisSetsEqualStrings(got.AxisNames(d), want.AxisNames(d)) || got.Dims[d].Closed != want.Dims[d].Closed {
				rep.add(ShardingViolation{Code: "V_CONSTRAINT_MISMATCH", Tensor: c.Target, Dim: d, Message: fmt.Sprintf("dimension %d sharding %v (closed=%v) does not match constraint %v (closed=%v)", d, got.AxisNames(d), got.Dims[d].Closed, want.AxisNames(d), want.Dims[d].Closed)})
			}
		}
	}
	// Op-factor consistency: operand dimensions sharing a factor must carry the
	// same axes, and non-contracting result dims must match their operand dims.
	for _, op := range g.Ops {
		if op == nil {
			continue
		}
		rep.CheckedOps++
		rule := BuildRule(op, g)
		for _, f := range rule.Factors {
			if f.Kind == FactorContracting {
				var sets [][]string
				for _, ref := range f.InputsOf() {
					if ax, ok := factorRefAxes(g, normalized, op, ref); ok {
						sets = append(sets, ax)
					}
				}
				if len(sets) >= 2 {
					for i := 1; i < len(sets); i++ {
						if !axisSetsEqualStrings(sets[0], sets[i]) {
							rep.add(ShardingViolation{Code: "V_FACTOR_MISMATCH", Op: op.IDOrName(), Message: fmt.Sprintf("contracting factor %s has mismatched operand axes %v vs %v", f.Name, sets[0], sets[i])})
							break
						}
					}
				}
				continue
			}
			refs := append(append([]TensorDimRef(nil), f.InputsOf()...), f.ResultsOf()...)
			var inputAxes [][]string
			var inputSet bool
			for _, ref := range f.InputsOf() {
				if ax, ok := factorRefAxes(g, normalized, op, ref); ok {
					if !inputSet {
						inputAxes = append(inputAxes, ax)
						inputSet = true
					} else if !axisSetsEqualStrings(inputAxes[0], ax) {
						rep.add(ShardingViolation{Code: "V_FACTOR_MISMATCH", Op: op.IDOrName(), Message: fmt.Sprintf("factor %s has mismatched operand axes %v vs %v", f.Name, inputAxes[0], ax)})
						break
					}
				}
			}
			if !inputSet || len(f.ResultsOf()) == 0 {
				continue
			}
			for _, ref := range f.ResultsOf() {
				ax, ok := factorRefAxes(g, normalized, op, ref)
				if !ok {
					continue
				}
				if axisSetsEqualStrings(inputAxes[0], ax) {
					continue
				}
				// Closed result dims are user-pinned and may intentionally
				// differ from operand sharding.
				name, _, _ := solverRefName(op, ref)
				if name != "" {
					if ts, exists := normalized[name]; exists && ref.Dim >= 0 && ref.Dim < len(ts.Dims) && ts.Dims[ref.Dim].Closed {
						continue
					}
				}
				// Skip dimensions whose extents differ (true broadcast).
				_ = refs
				rep.add(ShardingViolation{Code: "V_FACTOR_MISMATCH", Op: op.IDOrName(), Message: fmt.Sprintf("factor %s result axes %v do not match operand axes %v", f.Name, ax, inputAxes[0])})
			}
		}
	}
	sort.SliceStable(rep.Issues, func(i, j int) bool {
		a, b := rep.Issues[i], rep.Issues[j]
		if a.Op != b.Op {
			return a.Op < b.Op
		}
		if a.Tensor != b.Tensor {
			return a.Tensor < b.Tensor
		}
		if a.Dim != b.Dim {
			return a.Dim < b.Dim
		}
		if a.Code != b.Code {
			return a.Code < b.Code
		}
		return a.Message < b.Message
	})
	rep.OK = len(rep.Issues) == 0
	return rep
}

func solverRefName(op *ir.GraphOp, ref TensorDimRef) (string, *ir.TensorNode, bool) {
	if op == nil {
		return "", nil, false
	}
	list := op.Inputs
	if ref.Result {
		list = op.Outputs
	}
	if ref.Index < 0 || ref.Index >= len(list) {
		return "", nil, false
	}
	// Tensor is looked up by caller from normalized map; name only here.
	return list[ref.Index], nil, true
}

func factorRefAxes(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, op *ir.GraphOp, ref TensorDimRef) ([]string, bool) {
	name, _, ok := solverRefName(op, ref)
	if !ok {
		return nil, false
	}
	t, exists := g.Tensors[name]
	if !exists || t == nil || ref.Dim < 0 || ref.Dim >= t.Shape.Rank() {
		return nil, false
	}
	ts, exists := shardings[name]
	if !exists {
		return nil, false
	}
	return ts.AxisNames(ref.Dim), true
}

// VerifyPartition is the full post-partitioning check: sharding consistency,
// local shape validity, constraint agreement, and solver convergence when a
// PropagationResult is supplied.
func VerifyPartition(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, result *PropagationResult) PostVerificationReport {
	if shardings == nil && result != nil {
		shardings = result.Shardings
	}
	rep := VerifyShardingConsistency(g, shardings)
	if result != nil && !result.Converged {
		rep.add(ShardingViolation{Code: "V_NOT_CONVERGED", Message: fmt.Sprintf("propagation did not converge after %d iteration(s): %s", result.Iterations, result.Audit.StopReason)})
	}
	// Recompute OK after potential convergence issue.
	rep.OK = len(rep.Issues) == 0
	return rep
}

// LocalShardingSummary renders local shapes for diagnostics.
func LocalShardingSummary(rep PostVerificationReport) string {
	names := make([]string, 0, len(rep.LocalShapes))
	for n := range rep.LocalShapes {
		names = append(names, n)
	}
	sort.Strings(names)
	parts := make([]string, 0, len(names))
	for _, n := range names {
		parts = append(parts, n+"="+rep.LocalShapes[n].String())
	}
	return strings.Join(parts, ", ")
}
