package shardy

import "github.com/cheranrajamanikam/shardcraft/pkg/ir"

// buildAttentionRule factorizes flash_attention for [B, H, S, D] Q/K/V/O:
// batch and head factors span all four tensors, the query sequence axis links
// Q and O, K/V sequence axes use a kv_sequence factor that follows sequence
// sharding for ring attention, and head_dim spans all tensors. Rank-3 inputs
// omit the batch factor.
func buildAttentionRule(rule OpShardingRule, op *ir.GraphOp, inputs, outputs []*ir.TensorNode) OpShardingRule {
	q, k, v, out := atOrNil(inputs, 0), atOrNil(inputs, 1), atOrNil(inputs, 2), atOrNil(outputs, 0)
	if q == nil || k == nil || v == nil || out == nil {
		return rule
	}
	rank := q.Shape.Rank()
	offset := 0
	if rank == 4 {
		addFactor(&rule, "batch", FactorBatch, inRef(0, 0), inRef(1, 0), inRef(2, 0), outRef(0, 0))
		offset = 1
	}
	if rank >= 4 {
		addFactor(&rule, "head", FactorHead, inRef(0, offset), inRef(1, offset), inRef(2, offset), outRef(0, offset))
	}
	seqDim := offset + 1
	headDim := offset + 2
	if seqDim < rank && headDim < rank {
		// Sequence parallel and context parallel share the sequence factor so
		// K/V follow Q across propagation; the simulator models ring traffic.
		addFactor(&rule, "sequence_q", FactorSequence, inRef(0, seqDim), outRef(0, seqDim), inRef(1, seqDim), inRef(2, seqDim))
	}
	if headDim < rank {
		addFactor(&rule, "head_dim", FactorElementwise, inRef(0, headDim), inRef(1, headDim), inRef(2, headDim), outRef(0, headDim))
	}
	if len(rule.Factors) == 0 {
		addFactor(&rule, "fallback", FactorElementwise, outRef(0, 0))
	}
	return rule
}
