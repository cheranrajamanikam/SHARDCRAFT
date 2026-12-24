// Package shardy implements axis-based sharding propagation, priority rounds,
// cost-model auto-partitioning, and minimal collective synthesis inspired by
// OpenXLA Shardy's factor-based propagation model.
package shardy

import (
	"fmt"
	"strconv"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func itoa(n int) string { return strconv.Itoa(n) }

// FactorKind classifies the role a tensor dimension plays inside an op.
type FactorKind string

const (
	FactorBatch          FactorKind = "batch"
	FactorContracting    FactorKind = "contracting"
	FactorNonContracting FactorKind = "non_contracting"
	FactorElementwise    FactorKind = "elementwise"
	FactorReduction      FactorKind = "reduction"
	FactorSequence       FactorKind = "sequence"
	FactorHead           FactorKind = "head"
	FactorHidden         FactorKind = "hidden"
	FactorExpert         FactorKind = "expert"
	FactorToken          FactorKind = "token"
	FactorSpatial        FactorKind = "spatial"
	FactorLayout         FactorKind = "layout"
)

// TensorDimRef identifies one dimension of an operand or result. Result=false
// addresses Inputs[Index]; Result=true addresses Outputs[Index].
type TensorDimRef struct {
	Result bool `json:"result"`
	Index  int  `json:"index"`
	Dim    int  `json:"dim"`
}

// Factor ties together all tensor dimensions that must share one sharding
// decision (e.g. the contracting K axis of a matmul, or the batch axis across
// all attention tensors).
type Factor struct {
	Name string         `json:"name"`
	Kind FactorKind     `json:"kind"`
	Dims []TensorDimRef `json:"dims"`
}

// OpShardingRule is the factor decomposition of one operation.
type OpShardingRule struct {
	Op          string    `json:"op"`
	OpKind      ir.OpKind `json:"op_kind"`
	Factors     []Factor  `json:"factors"`
	Contracting bool      `json:"has_contracting"`
	Reduction   bool      `json:"has_reduction"`
	Notes       []string  `json:"notes,omitempty"`
}

// InputsOf returns operand dims participating in the factor.
func (f Factor) InputsOf() []TensorDimRef {
	var out []TensorDimRef
	for _, d := range f.Dims {
		if !d.Result {
			out = append(out, d)
		}
	}
	return out
}

// ResultsOf returns result dims participating in the factor.
func (f Factor) ResultsOf() []TensorDimRef {
	var out []TensorDimRef
	for _, d := range f.Dims {
		if d.Result {
			out = append(out, d)
		}
	}
	return out
}

// FactorByKind returns factors matching kind.
func (r OpShardingRule) FactorByKind(kind FactorKind) []Factor {
	var out []Factor
	for _, f := range r.Factors {
		if f.Kind == kind {
			out = append(out, f)
		}
	}
	return out
}

// FactorByName looks up a factor by its canonical name.
func (r OpShardingRule) FactorByName(name string) (Factor, bool) {
	for _, f := range r.Factors {
		if f.Name == name {
			return f, true
		}
	}
	return Factor{}, false
}

// Validate checks structural sanity of a rule.
func (r OpShardingRule) Validate() error {
	if len(r.Factors) == 0 {
		return fmt.Errorf("rule %s has no factors", r.Op)
	}
	seen := map[string]bool{}
	for _, f := range r.Factors {
		if f.Name == "" {
			return fmt.Errorf("rule %s has unnamed factor", r.Op)
		}
		if seen[f.Name] {
			return fmt.Errorf("rule %s has duplicate factor %q", r.Op, f.Name)
		}
		seen[f.Name] = true
		if len(f.Dims) == 0 {
			return fmt.Errorf("rule %s factor %q has no dims", r.Op, f.Name)
		}
		for _, d := range f.Dims {
			if d.Index < 0 || d.Dim < 0 {
				return fmt.Errorf("rule %s factor %q has negative index", r.Op, f.Name)
			}
		}
	}
	return nil
}

// BuildRule factorizes op according to the OpenXLA Shardy factor-rule model.
func BuildRule(op *ir.GraphOp, g *ir.ComputationGraph) OpShardingRule {
	rule := OpShardingRule{Op: op.IDOrName(), OpKind: op.Kind}
	if g == nil {
		return rule
	}
	inputs := make([]*ir.TensorNode, len(op.Inputs))
	for i, n := range op.Inputs {
		inputs[i] = g.Tensors[n]
	}
	outputs := make([]*ir.TensorNode, len(op.Outputs))
	for i, n := range op.Outputs {
		outputs[i] = g.Tensors[n]
	}
	switch op.Kind {
	case ir.OpElementwise, ir.OpLayerNorm:
		rule = buildElementwiseRule(rule, op, inputs, outputs)
	case ir.OpDotGeneral:
		rule = buildDotRule(rule, op, inputs, outputs)
	case ir.OpFlashAttention:
		rule = buildAttentionRule(rule, op, inputs, outputs)
	case ir.OpMoERouter:
		rule = buildMoERule(rule, op, inputs, outputs)
	case ir.OpReduce, ir.OpSoftmax:
		rule = buildReduceRule(rule, op, inputs, outputs)
	case ir.OpTranspose, ir.OpReshape:
		rule = buildLayoutRule(rule, op, inputs, outputs)
	case ir.OpBroadcastInDim, ir.OpGather, ir.OpScatter:
		rule = buildGatherRule(rule, op, inputs, outputs)
	case ir.OpConvolution:
		rule = buildConvRule(rule, op, inputs, outputs)
	default:
		rule.Factors = []Factor{{Name: "fallback", Kind: FactorElementwise, Dims: []TensorDimRef{inRef(0, 0)}}}
	}
	if rule.Validate() != nil {
		// Guarantee a structurally valid rule even for malformed graphs.
		rule.Factors = []Factor{{Name: "fallback", Kind: FactorElementwise, Dims: []TensorDimRef{inRef(0, 0)}}}
	}
	return rule
}

func inRef(index, dim int) TensorDimRef  { return TensorDimRef{Result: false, Index: index, Dim: dim} }
func outRef(index, dim int) TensorDimRef { return TensorDimRef{Result: true, Index: index, Dim: dim} }

func addFactor(rule *OpShardingRule, name string, kind FactorKind, dims ...TensorDimRef) {
	if len(dims) == 0 {
		return
	}
	rule.Factors = append(rule.Factors, Factor{Name: name, Kind: kind, Dims: dims})
	switch kind {
	case FactorContracting:
		rule.Contracting = true
	case FactorReduction:
		rule.Reduction = true
	}
}

func rankOf(t *ir.TensorNode) int {
	if t == nil {
		return 0
	}
	return t.Shape.Rank()
}

func dimExtent(t *ir.TensorNode, dim int) int64 {
	if t == nil || dim < 0 || dim >= t.Shape.Rank() {
		return 0
	}
	return t.Shape[dim]
}

func atOrNil(list []*ir.TensorNode, i int) *ir.TensorNode {
	if i < 0 || i >= len(list) {
		return nil
	}
	return list[i]
}

// FactorOf returns the factor containing the given tensor dimension.
func (r OpShardingRule) FactorOf(ref TensorDimRef) (Factor, bool) {
	for _, f := range r.Factors {
		for _, d := range f.Dims {
			if d == ref {
				return f, true
			}
		}
	}
	return Factor{}, false
}

// FactorsForTensor returns all factors touching one operand/result.
func (r OpShardingRule) FactorsForTensor(result bool, index int) []Factor {
	var out []Factor
	for _, f := range r.Factors {
		for _, d := range f.Dims {
			if d.Result == result && d.Index == index {
				out = append(out, f)
				break
			}
		}
	}
	return out
}
