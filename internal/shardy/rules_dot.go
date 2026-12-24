package shardy

import "github.com/cheranrajamanikam/shardcraft/pkg/ir"

// buildDotRule models dot_general as batch factors, one contracting factor, and
// non-contracting M/N factors. LHS is [..., M, K], RHS is [..., K, N] and the
// result is [..., M, N]. Explicit batch_dims are honored when present.
func buildDotRule(rule OpShardingRule, op *ir.GraphOp, inputs, outputs []*ir.TensorNode) OpShardingRule {
	lhs, rhs, out := atOrNil(inputs, 0), atOrNil(inputs, 1), atOrNil(outputs, 0)
	if lhs == nil || rhs == nil || out == nil {
		return rule
	}
	lr, rr, or := lhs.Shape.Rank(), rhs.Shape.Rank(), out.Shape.Rank()
	if lr < 2 || rr < 2 || or < 2 {
		addFactor(&rule, "fallback", FactorElementwise, inRef(0, 0), outRef(0, 0))
		return rule
	}
	_, contract := ir.DotContractingDims(op, lhs.Shape, rhs.Shape)
	lhsK, rhsK := lr-1, rr-2
	if len(contract) >= 2 {
		lhsK, rhsK = contract[0], contract[1]
	}
	lhsM, rhsN := lr-2, rr-1
	// Explicit batch dims share names across LHS, RHS, and output.
	batchDims := op.AttrInts("batch_dims")
	if len(batchDims) == 0 && or > 2 {
		// Inferred leading batch dimensions.
		nb := or - 2
		for i := 0; i < nb && i < lr && i < rr; i++ {
			batchDims = append(batchDims, i)
		}
		// Handle lhs-only batch (e.g. lhs 3D, rhs 2D): output leading dims.
		if len(batchDims) == 0 && lr == or {
			for i := 0; i < lr-2; i++ {
				batchDims = append(batchDims, i)
			}
		}
	}
	for bi, bd := range batchDims {
		var dims []TensorDimRef
		if bd >= 0 && bd < lr {
			dims = append(dims, inRef(0, bd))
		}
		// RHS batch dimension exists only when RHS has more than 2 dims.
		if rr > 2 && bd < rr-2 {
			dims = append(dims, inRef(1, bd))
		}
		if bi < or-2 {
			dims = append(dims, outRef(0, bi))
		}
		if len(dims) >= 2 {
			addFactor(&rule, "batch_"+itoa(bi), FactorBatch, dims...)
		}
	}
	addFactor(&rule, "contracting", FactorContracting, inRef(0, lhsK), inRef(1, rhsK))
	addFactor(&rule, "M", FactorNonContracting, inRef(0, lhsM), outRef(0, or-2))
	addFactor(&rule, "N", FactorNonContracting, inRef(1, rhsN), outRef(0, or-1))
	return rule
}
