package shardy

import "github.com/cheranrajamanikam/shardcraft/pkg/ir"

// buildGatherRule factorizes broadcast_in_dim, gather, and scatter.
func buildGatherRule(rule OpShardingRule, op *ir.GraphOp, inputs, outputs []*ir.TensorNode) OpShardingRule {
	in, out := atOrNil(inputs, 0), atOrNil(outputs, 0)
	if in == nil || out == nil {
		return rule
	}
	switch op.Kind {
	case ir.OpBroadcastInDim:
		bd := op.AttrInts("broadcast_dimensions")
		if len(bd) == 0 && out.Shape.Rank() >= in.Shape.Rank() {
			// Default trailing alignment.
			for i := 0; i < in.Shape.Rank(); i++ {
				bd = append(bd, out.Shape.Rank()-in.Shape.Rank()+i)
			}
		}
		for id, od := range bd {
			if id < in.Shape.Rank() && od >= 0 && od < out.Shape.Rank() {
				addFactor(&rule, "broadcast_"+itoa(id), FactorLayout, inRef(0, id), outRef(0, od))
			}
		}
	case ir.OpGather:
		// Generic gather: map the leading batch/offset dims when ranks align.
		mapGatherDims(&rule, in, out, op.AttrInts("offset_dims"), op.AttrInts("start_index_map"))
	case ir.OpScatter:
		// Scatter mirrors gather; updates flow like an elementwise input.
		for i := 0; i < len(inputs); i++ {
			addFactor(&rule, "scatter_guard_"+itoa(i), FactorElementwise, inRef(i, 0))
		}
		for d := 0; d < in.Shape.Rank() && d < out.Shape.Rank(); d++ {
			addFactor(&rule, "scatter_"+itoa(d), FactorElementwise, inRef(0, d), outRef(0, d))
		}
	}
	if len(rule.Factors) == 0 {
		addFactor(&rule, "layout_fallback", FactorLayout, outRef(0, 0))
	}
	return rule
}

func mapGatherDims(rule *OpShardingRule, in, out *ir.TensorNode, offsetDims, startMap []int) {
	orank := out.Shape.Rank()
	if len(offsetDims) == 0 {
		// Assume output dims beyond the index-depth align with input dims.
		for d := 0; d < in.Shape.Rank() && d < orank; d++ {
			od := orank - in.Shape.Rank() + d
			if od >= 0 {
				addFactor(rule, "gather_"+itoa(d), FactorLayout, inRef(0, d), outRef(0, od))
			}
		}
		return
	}
	// Offset dims typically correspond to non-indexed input dims in order.
	used := map[int]bool{}
	for _, d := range startMap {
		used[d] = true
	}
	id := 0
	for _, od := range offsetDims {
		for id < in.Shape.Rank() && used[id] {
			id++
		}
		if id < in.Shape.Rank() && od >= 0 && od < orank {
			addFactor(rule, "gather_off_"+itoa(od), FactorLayout, inRef(0, id), outRef(0, od))
			id++
		}
	}
}

// buildConvRule models NCHW (or NHWC when attrs.channels_last=true) convolution
// as batch, output-channel, input-channel (contracting), and spatial factors.
func buildConvRule(rule OpShardingRule, op *ir.GraphOp, inputs, outputs []*ir.TensorNode) OpShardingRule {
	in, filter, out := atOrNil(inputs, 0), atOrNil(inputs, 1), atOrNil(outputs, 0)
	if in == nil || filter == nil || out == nil || in.Shape.Rank() < 3 || filter.Shape.Rank() < 3 || out.Shape.Rank() < 3 {
		addFactor(&rule, "conv_fallback", FactorLayout, outRef(0, 0))
		return rule
	}
	channelsLast := op.AttrBool("channels_last", false)
	irank, orank := in.Shape.Rank(), out.Shape.Rank()
	if channelsLast {
		addFactor(&rule, "batch", FactorBatch, inRef(0, 0), outRef(0, 0))
		addFactor(&rule, "channel_in", FactorContracting, inRef(0, irank-1), inRef(1, filter.Shape.Rank()-1))
		addFactor(&rule, "channel_out", FactorNonContracting, inRef(1, filter.Shape.Rank()-1-1), outRef(0, orank-1))
		for s := 1; s < irank-1 && s < orank-1; s++ {
			fi := s
			addFactor(&rule, "spatial_"+itoa(s), FactorSpatial, inRef(0, s), inRef(1, fi), outRef(0, s))
		}
		return rule
	}
	addFactor(&rule, "batch", FactorBatch, inRef(0, 0), outRef(0, 0))
	addFactor(&rule, "channel_in", FactorContracting, inRef(0, 1), inRef(1, 1))
	addFactor(&rule, "channel_out", FactorNonContracting, inRef(1, 0), outRef(0, 1))
	for s := 2; s < irank && s < orank; s++ {
		addFactor(&rule, "spatial_"+itoa(s), FactorSpatial, inRef(0, s), inRef(1, s), outRef(0, s))
	}
	return rule
}
