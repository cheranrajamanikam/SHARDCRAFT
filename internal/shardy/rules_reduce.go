package shardy

import "github.com/cheranrajamanikam/shardcraft/pkg/ir"

// buildReduceRule covers reduce, softmax, transpose, and reshape: the same
// entry point dispatches to layout handling. Reduce axes are marked as
// reduction factors; non-reduced input dims align in order with the output.
func buildReduceRule(rule OpShardingRule, op *ir.GraphOp, inputs, outputs []*ir.TensorNode) OpShardingRule {
	switch op.Kind {
	case ir.OpTranspose, ir.OpReshape:
		return buildLayoutRule(rule, op, inputs, outputs)
	}
	in, out := atOrNil(inputs, 0), atOrNil(outputs, 0)
	if in == nil || out == nil {
		return rule
	}
	if op.Kind == ir.OpSoftmax {
		return buildSoftmaxRule(rule, op, in, out)
	}
	rank := in.Shape.Rank()
	reduced := map[int]bool{}
	axes := op.AttrInts("axes")
	if len(axes) == 0 {
		axes = []int{rank - 1}
	}
	for _, a := range axes {
		if a < 0 {
			a += rank
		}
		if a >= 0 && a < rank {
			reduced[a] = true
		}
	}
	od := 0
	for d := 0; d < rank; d++ {
		if reduced[d] {
			addFactor(&rule, "reduce_"+itoa(d), FactorReduction, inRef(0, d))
			continue
		}
		refs := []TensorDimRef{inRef(0, d)}
		if od < out.Shape.Rank() {
			refs = append(refs, outRef(0, od))
		}
		addFactor(&rule, "keep_"+itoa(od), FactorNonContracting, refs...)
		od++
	}
	if len(rule.Factors) == 0 {
		addFactor(&rule, "fallback", FactorElementwise, inRef(0, 0), outRef(0, 0))
	}
	return rule
}

func buildSoftmaxRule(rule OpShardingRule, op *ir.GraphOp, in, out *ir.TensorNode) OpShardingRule {
	rank := in.Shape.Rank()
	axis := op.AttrInt("axis", rank-1)
	if axis < 0 {
		axis += rank
	}
	for d := 0; d < rank && d < out.Shape.Rank(); d++ {
		if d == axis {
			addFactor(&rule, "softmax_axis_"+itoa(d), FactorReduction, inRef(0, d), outRef(0, d))
		} else {
			addFactor(&rule, "softmax_dim_"+itoa(d), FactorElementwise, inRef(0, d), outRef(0, d))
		}
	}
	return rule
}

// buildLayoutRule handles transpose (perm attribute) and reshape (same-rank /
// same-extent elementwise alignment, otherwise conservative replication).
func buildLayoutRule(rule OpShardingRule, op *ir.GraphOp, inputs, outputs []*ir.TensorNode) OpShardingRule {
	in, out := atOrNil(inputs, 0), atOrNil(outputs, 0)
	if in == nil || out == nil {
		return rule
	}
	irank, orank := in.Shape.Rank(), out.Shape.Rank()
	if op.Kind == ir.OpTranspose {
		perm := op.AttrInts("perm")
		if len(perm) == 0 {
			perm = op.AttrInts("permutation")
		}
		if len(perm) != irank {
			perm = make([]int, irank)
			for i := range perm {
				perm[i] = irank - 1 - i
			}
		}
		for od := 0; od < orank; od++ {
			id := perm[od]
			if id >= 0 && id < irank {
				addFactor(&rule, "perm_"+itoa(od), FactorLayout, inRef(0, id), outRef(0, od))
			}
		}
		return rule
	}
	// Reshape: only same-rank shapes preserve axis meaning; otherwise keep
	// dimensions conservative (single dims without cross-factor links).
	if irank == orank {
		for d := 0; d < irank; d++ {
			addFactor(&rule, "reshape_"+itoa(d), FactorElementwise, inRef(0, d), outRef(0, d))
		}
		return rule
	}
	if in.Shape.NumElements() == out.Shape.NumElements() && (irank == 1 || orank == 1) {
		dims := make([]TensorDimRef, 0, irank+orank)
		for d := 0; d < irank; d++ {
			dims = append(dims, inRef(0, d))
		}
		for d := 0; d < orank; d++ {
			dims = append(dims, outRef(0, d))
		}
		addFactor(&rule, "reshape_flat", FactorLayout, dims...)
		return rule
	}
	for d := 0; d < irank; d++ {
		addFactor(&rule, "reshape_in_"+itoa(d), FactorElementwise, inRef(0, d))
	}
	for d := 0; d < orank; d++ {
		addFactor(&rule, "reshape_out_"+itoa(d), FactorElementwise, outRef(0, d))
	}
	return rule
}
