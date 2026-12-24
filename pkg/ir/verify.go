package ir

import (
	"fmt"
	"strings"
)

// GraphIssue is one structured verification finding.
type GraphIssue struct {
	Code    string `json:"code"`
	Tensor  string `json:"tensor,omitempty"`
	Op      string `json:"op,omitempty"`
	Message string `json:"message"`
}

func (i GraphIssue) String() string {
	loc := ""
	if i.Op != "" {
		loc = " op=" + i.Op
	} else if i.Tensor != "" {
		loc = " tensor=" + i.Tensor
	}
	return fmt.Sprintf("%s%s: %s", i.Code, loc, i.Message)
}

// VerificationError aggregates graph issues into one error.
type VerificationError struct{ Issues []GraphIssue }

func (e *VerificationError) Error() string {
	parts := make([]string, 0, len(e.Issues))
	for _, i := range e.Issues {
		parts = append(parts, i.String())
	}
	return "graph verification failed: " + strings.Join(parts, "; ")
}

// Verify checks graph structure, dtype/shape consistency, mesh divisibility,
// directives, and explicit collective references.
func Verify(g *ComputationGraph) []GraphIssue {
	var issues []GraphIssue
	add := func(code, tensor, op, msg string) {
		issues = append(issues, GraphIssue{Code: code, Tensor: tensor, Op: op, Message: msg})
	}
	if g == nil {
		add("E_NIL_GRAPH", "", "", "graph is nil")
		return issues
	}
	if err := g.Mesh.Validate(); err != nil {
		add("E_MESH", "", "", err.Error())
	}
	if len(g.Ops) == 0 {
		add("E_EMPTY_GRAPH", "", "", "graph has no operations")
	}
	if len(g.Tensors) == 0 {
		add("E_EMPTY_TENSORS", "", "", "graph has no tensors")
	}
	for name, t := range g.Tensors {
		if t == nil {
			add("E_NIL_TENSOR", name, "", "nil tensor node")
			continue
		}
		if t.Name != name {
			add("E_TENSOR_NAME", name, "", fmt.Sprintf("tensor key %q differs from node name %q", name, t.Name))
		}
		if err := t.Shape.Validate(); err != nil {
			add("E_SHAPE", name, "", err.Error())
		}
		if _, err := ParseDType(string(t.DType)); err != nil {
			add("E_DTYPE", name, "", err.Error())
		}
		if t.Sharding != nil {
			if err := t.Sharding.ValidateShape(g.Mesh, t.Shape); err != nil {
				add("E_DIVISIBILITY", name, "", err.Error())
			}
		}
	}
	for _, op := range g.Ops {
		if op == nil {
			add("E_NIL_OP", "", "", "nil op")
			continue
		}
		if _, err := ParseOpKind(string(op.Kind)); err != nil {
			add("E_OP_KIND", "", op.IDOrName(), err.Error())
		}
		if len(op.Inputs) == 0 {
			add("E_NO_INPUT", "", op.IDOrName(), "op has no inputs")
		}
		if len(op.Outputs) == 0 {
			add("E_NO_OUTPUT", "", op.IDOrName(), "op has no outputs")
		}
		for _, in := range op.Inputs {
			if _, ok := g.Tensors[in]; !ok {
				add("E_UNKNOWN_TENSOR", in, op.IDOrName(), "input tensor is not declared")
			}
		}
		for _, out := range op.Outputs {
			t, ok := g.Tensors[out]
			if !ok {
				add("E_UNKNOWN_TENSOR", out, op.IDOrName(), "output tensor is not declared")
				continue
			}
			if t.Producer != "" && t.Producer != op.ID {
				add("E_MULTI_PRODUCER", out, op.IDOrName(), fmt.Sprintf("tensor already produced by %q", t.Producer))
			}
		}
		validateOpShapes(op, g, add)
	}
	if _, err := g.TopologicalSort(); err != nil {
		add("E_TOPOLOGY", "", "", err.Error())
	}
	for _, d := range g.Directives {
		validateDirective(d, g, add)
	}
	for _, c := range g.ExplicitCollectives {
		validateCollective(c, g, add)
	}
	return issues
}

// VerifyGraph returns nil when the graph is valid, otherwise a VerificationError.
func VerifyGraph(g *ComputationGraph) error {
	issues := Verify(g)
	if len(issues) == 0 {
		return nil
	}
	return &VerificationError{Issues: issues}
}

// VerifyDivisibility checks shardings against mesh axis sizes.
func VerifyDivisibility(g *ComputationGraph, shardings map[string]TensorSharding) []GraphIssue {
	var issues []GraphIssue
	if g == nil {
		return []GraphIssue{{Code: "E_NIL_GRAPH", Message: "graph is nil"}}
	}
	for name, ts := range shardings {
		t, ok := g.Tensors[name]
		if !ok {
			issues = append(issues, GraphIssue{Code: "E_UNKNOWN_TENSOR", Tensor: name, Message: "sharded tensor not in graph"})
			continue
		}
		if err := ts.ValidateShape(g.Mesh, t.Shape); err != nil {
			issues = append(issues, GraphIssue{Code: "E_DIVISIBILITY", Tensor: name, Message: err.Error()})
		}
	}
	return issues
}

func validateOpShapes(op *GraphOp, g *ComputationGraph, add func(string, string, string, string)) {
	in := func(i int) *TensorNode {
		if i >= len(op.Inputs) {
			return nil
		}
		return g.Tensors[op.Inputs[i]]
	}
	out := func(i int) *TensorNode {
		if i >= len(op.Outputs) {
			return nil
		}
		return g.Tensors[op.Outputs[i]]
	}
	switch op.Kind {
	case OpDotGeneral:
		lhs, rhs, o := in(0), in(1), out(0)
		if lhs == nil || rhs == nil || o == nil {
			return
		}
		if lhs.DType != rhs.DType {
			add("E_DTYPE_MISMATCH", "", op.IDOrName(), fmt.Sprintf("dot_general operands use %s and %s", lhs.DType, rhs.DType))
		}
		if o.DType != lhs.DType && o.DType != FP32 {
			add("E_DTYPE_MISMATCH", o.Name, op.IDOrName(), fmt.Sprintf("dot_general result %s does not match operand dtype %s", o.DType, lhs.DType))
		}
		if lhs.Shape.Rank() > 0 && rhs.Shape.Rank() > 1 {
			lk := lhs.Shape.Dim(lhs.Shape.Rank() - 1)
			rk := rhs.Shape.Dim(rhs.Shape.Rank() - 2)
			if _, contract := DotContractingDims(op, lhs.Shape, rhs.Shape); len(contract) >= 2 {
				lk = lhs.Shape.Dim(contract[0])
				rk = rhs.Shape.Dim(contract[1])
			}
			if lk != rk {
				add("E_SHAPE_MISMATCH", o.Name, op.IDOrName(), fmt.Sprintf("dot_general contracting extents differ: %d vs %d", lk, rk))
			}
		}
	case OpFlashAttention:
		q, k, v, o := in(0), in(1), in(2), out(0)
		if q == nil || k == nil || v == nil || o == nil {
			return
		}
		if !q.Shape.Equal(k.Shape) || !q.Shape.Equal(v.Shape) {
			add("E_SHAPE_MISMATCH", o.Name, op.IDOrName(), "flash_attention Q/K/V shapes must match")
		}
		if !q.Shape.Equal(o.Shape) {
			add("E_SHAPE_MISMATCH", o.Name, op.IDOrName(), "flash_attention output must match Q shape")
		}
		if !q.Shape.Equal(k.Shape) {
			return
		}
	case OpElementwise, OpLayerNorm, OpSoftmax, OpReduce, OpTranspose, OpReshape, OpBroadcastInDim, OpGather, OpScatter:
		if o := out(0); o != nil {
			if len(o.Shape) == 0 && op.Kind != OpReduce {
				add("E_SHAPE", o.Name, op.IDOrName(), "output of tensor op must have positive rank")
			}
		}
	}
}

func validateDirective(d Directive, g *ComputationGraph, add func(string, string, string, string)) {
	id := d.ID
	if id == "" {
		id = "directive"
	}
	checkSharding := func(ts *TensorSharding, target, label string) {
		if ts == nil {
			add("E_DIRECTIVE", target, id, label+" has no sharding")
			return
		}
		t, ok := g.Tensors[target]
		if !ok {
			return
		}
		if err := ts.ValidateShape(g.Mesh, t.Shape); err != nil {
			add("E_DIRECTIVE_DIVISIBILITY", target, id, label+": "+err.Error())
		}
	}
	switch d.Kind {
	case DirectiveShardingConstraint:
		if _, ok := g.Tensors[d.Target]; !ok {
			add("E_DIRECTIVE_TARGET", d.Target, id, "sharding_constraint target tensor not found")
			return
		}
		checkSharding(d.Sharding, d.Target, "constraint")
	case DirectiveShardingGroup:
		if len(d.Targets) < 2 {
			add("E_DIRECTIVE", "", id, "sharding_group needs at least two targets")
		}
		for _, tname := range d.Targets {
			if _, ok := g.Tensors[tname]; !ok {
				add("E_DIRECTIVE_TARGET", tname, id, "sharding_group target tensor not found")
			}
		}
	case DirectivePropagationBarrier:
		if d.Direction != "" {
			if _, err := ParseBarrierDirection(string(d.Direction)); err != nil {
				add("E_DIRECTIVE", d.Target, id, err.Error())
			}
		}
		if d.Target != "" {
			if _, ok := g.Tensors[d.Target]; !ok {
				if _, ok2 := g.Op(d.Target); !ok2 {
					add("E_DIRECTIVE_TARGET", d.Target, id, "propagation_barrier target not found")
				}
			}
		}
	case DirectiveManualComputation:
		if len(d.Inputs) == 0 || len(d.Outputs) == 0 {
			add("E_DIRECTIVE", "", id, "manual_computation needs inputs and outputs")
		}
		for _, tname := range append(append([]string{}, d.Inputs...), d.Outputs...) {
			if _, ok := g.Tensors[tname]; !ok {
				add("E_DIRECTIVE_TARGET", tname, id, "manual_computation tensor not found")
			}
		}
		if len(d.Shardings) > 0 {
			for i, ts := range d.Shardings {
				var tname string
				if i < len(d.Inputs) {
					tname = d.Inputs[i]
				} else if i-len(d.Inputs) < len(d.Outputs) {
					tname = d.Outputs[i-len(d.Inputs)]
				}
				if t, ok := g.Tensors[tname]; ok {
					if err := ts.ValidateShape(g.Mesh, t.Shape); err != nil {
						add("E_DIRECTIVE_DIVISIBILITY", tname, id, err.Error())
					}
				}
			}
		}
	case DirectiveReshard:
		if _, ok := g.Tensors[d.Target]; !ok {
			add("E_DIRECTIVE_TARGET", d.Target, id, "reshard target tensor not found")
			return
		}
		checkSharding(d.Sharding, d.Target, "reshard")
	default:
		add("E_DIRECTIVE_KIND", d.Target, id, fmt.Sprintf("unknown directive kind %q", d.Kind))
	}
}

func validateCollective(c ExplicitCollective, g *ComputationGraph, add func(string, string, string, string)) {
	id := c.Name
	if id == "" {
		id = "collective"
	}
	if _, err := ParseExplicitCollectiveKind(string(c.Kind)); err != nil {
		add("E_COLLECTIVE_KIND", "", id, err.Error())
	}
	if len(c.Inputs) == 0 || len(c.Outputs) == 0 {
		add("E_COLLECTIVE", "", id, "collective requires inputs and outputs")
	}
	for _, in := range c.Inputs {
		if _, ok := g.Tensors[in]; !ok {
			add("E_UNKNOWN_TENSOR", in, id, "collective input not found")
		}
	}
	for _, out := range c.Outputs {
		if t, ok := g.Tensors[out]; !ok {
			add("E_UNKNOWN_TENSOR", out, id, "collective output not found")
		} else if c.OutSharding != nil {
			if err := c.OutSharding.ValidateShape(g.Mesh, t.Shape); err != nil {
				add("E_COLLECTIVE_DIVISIBILITY", out, id, err.Error())
			}
		}
	}
}
