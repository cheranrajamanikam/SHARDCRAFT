package shardy

import "github.com/cheranrajamanikam/shardcraft/pkg/ir"

// buildElementwiseRule aligns trailing dimensions across all operands and the
// result. Broadcasted dimensions (extent 1) do not join a factor; layer_norm's
// final hidden dimension is marked as a reduction dimension because partial
// normalization statistics require a full hidden axis.
func buildElementwiseRule(rule OpShardingRule, op *ir.GraphOp, inputs, outputs []*ir.TensorNode) OpShardingRule {
	out := atOrNil(outputs, 0)
	if out == nil {
		return rule
	}
	or := out.Shape.Rank()
	maxRank := or
	for _, in := range inputs {
		if in != nil && in.Shape.Rank() > maxRank {
			maxRank = in.Shape.Rank()
		}
	}
	hiddenDim := -1
	if op.Kind == ir.OpLayerNorm {
		hiddenDim = or - 1
		if v := op.AttrInt("feature_dim", -1); v >= 0 && v < or {
			hiddenDim = v
		}
	}
	for d := 0; d < maxRank; d++ {
		refs := make([]TensorDimRef, 0, len(inputs)+1)
		kind := FactorElementwise
		name := "elem"
		// Align from the right so broadcasting is automatically handled.
		od := or - maxRank + d
		outValid := od >= 0 && od < or
		if outValid {
			if od == hiddenDim {
				kind = FactorReduction
				name = "hidden_reduce"
			}
			refs = append(refs, outRef(0, od))
			name = name + "_" + itoa(od)
		}
		for i, in := range inputs {
			if in == nil || in.Shape.Rank() == 0 {
				continue
			}
			id := in.Shape.Rank() - (maxRank - d)
			if id < 0 || id >= in.Shape.Rank() {
				continue
			}
			if in.Shape[id] == 1 && outValid && out.Shape[od] != 1 {
				continue // broadcasted input dimension
			}
			refs = append(refs, inRef(i, id))
		}
		if len(refs) >= 2 {
			addFactor(&rule, name+"_"+itoa(d), kind, refs...)
		}
	}
	if len(rule.Factors) == 0 {
		addFactor(&rule, "replicated", FactorElementwise, outRef(0, 0))
	}
	return rule
}
