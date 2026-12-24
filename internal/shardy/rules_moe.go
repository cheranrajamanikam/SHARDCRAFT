package shardy

import "github.com/cheranrajamanikam/shardcraft/pkg/ir"

// buildMoERule factorizes a router op on [T, H] -> [T, E]: tokens are aligned
// across input and logits, the hidden dimension is a reduction factor on the
// input, and the expert dimension is the expert-parallel sharding factor.
// Dispatch/combine are synthesized as sdy.all_to_all around the expert FFN.
func buildMoERule(rule OpShardingRule, op *ir.GraphOp, inputs, outputs []*ir.TensorNode) OpShardingRule {
	x, logits := atOrNil(inputs, 0), atOrNil(outputs, 0)
	if x == nil || logits == nil || x.Shape.Rank() < 2 || logits.Shape.Rank() < 2 {
		if logits != nil {
			addFactor(&rule, "fallback", FactorElementwise, outRef(0, 0))
		}
		return rule
	}
	xr, or := x.Shape.Rank(), logits.Shape.Rank()
	addFactor(&rule, "token", FactorToken, inRef(0, 0), outRef(0, 0))
	addFactor(&rule, "hidden", FactorHidden, inRef(0, xr-1), outRef(0, or-1))
	addFactor(&rule, "expert", FactorExpert, outRef(0, or-1))
	addFactor(&rule, "gate_weight", FactorHidden, inRef(0, xr-1))
	if w := atOrNil(inputs, 1); w != nil && w.Shape.Rank() >= 2 {
		// Optional router weight [H, E].
		addFactor(&rule, "router_weight", FactorExpert, inRef(1, 1))
	}
	return rule
}
