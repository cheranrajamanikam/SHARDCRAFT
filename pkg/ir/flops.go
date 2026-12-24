package ir

import (
	"math"
)

// EstimateOpFLOPs returns the floating-point operation count for one op. Values
// are float64 because trillion-parameter models exceed 64-bit counters.
func EstimateOpFLOPs(op *GraphOp, g *ComputationGraph) float64 {
	if op == nil || g == nil {
		return 0
	}
	out := g.Tensors[first(op.Outputs)]
	outElems := 0.0
	if out != nil {
		outElems = float64(out.Elements())
	}
	in := func(i int) *TensorNode {
		if i < 0 || i >= len(op.Inputs) {
			return nil
		}
		return g.Tensors[op.Inputs[i]]
	}
	switch op.Kind {
	case OpDotGeneral:
		lhs, rhs := in(0), in(1)
		if lhs == nil || rhs == nil {
			return 0
		}
		batch, contract := DotContractingDims(op, lhs.Shape, rhs.Shape)
		k := int64(1)
		if len(contract) >= 2 {
			// Combined [lhsContracting, ...] pairs; mirror indices belong to rhs.
			k = lhs.Shape.Dim(contract[0])
		} else {
			for _, d := range contract {
				k *= lhs.Shape.Dim(d)
			}
		}
		if len(contract) == 0 {
			k = lhs.Shape.Dim(lhs.Shape.Rank() - 1)
		}
		// Output shape contains batch + M + N; 2*M*N*K per batch element.
		_ = batch
		if outElems > 0 {
			return 2.0 * outElems * float64(k)
		}
		// Fall back to M*N (non-batch) when no typed output exists.
		m := lhs.Shape.NumElements() / max64(k, 1)
		n := rhs.Shape.NumElements() / max64(k, 1)
		return 2.0 * float64(m*n*k)
	case OpConvolution:
		rhs := in(1)
		kernel := 1.0
		if rhs != nil && rhs.Shape.Rank() > 1 {
			kernel = float64(rhs.Shape.NumElements()) / float64(max64(rhs.Shape.Dim(0), 1))
			if op.AttrBool("channels_last", false) {
				kernel = float64(rhs.Shape.NumElements()) / float64(max64(rhs.Shape.Dim(rhs.Shape.Rank()-1), 1))
			}
		}
		return 2.0 * outElems * kernel
	case OpFlashAttention:
		q := in(0)
		if q == nil || q.Shape.Rank() < 3 {
			return 4.0 * outElems
		}
		sh := q.Shape
		var b, h, s, d int64
		switch sh.Rank() {
		case 4:
			b, h, s, d = sh[0], sh[1], sh[2], sh[3]
		case 3:
			b, h, s, d = 1, sh[0], sh[1], sh[2]
		default:
			s, d = sh[sh.Rank()-2], sh[sh.Rank()-1]
			b, h = 1, 1
		}
		// QK^T (2*S*S*D) + PV (2*S*S*D) + softmax (~5*S*S) per head.
		return float64(b*h) * (4.0*float64(s)*float64(s)*float64(d) + 5.0*float64(s)*float64(s))
	case OpMoERouter:
		x := in(0)
		logits := out
		if x == nil || x.Shape.Rank() < 2 {
			return outElems * 2
		}
		hidden := x.Shape.Dim(x.Shape.Rank() - 1)
		tokens := x.Shape.NumElements() / max64(hidden, 1)
		experts := int64(op.AttrInt("num_experts", 0))
		if logits != nil && logits.Shape.Rank() >= 1 {
			experts = logits.Shape.Dim(logits.Shape.Rank() - 1)
		}
		if experts <= 0 {
			experts = 8
		}
		return 2.0 * float64(tokens*experts*hidden)
	case OpElementwise:
		mult := 1.0
		if op.AttrString("activation", "") != "" || op.AttrBool("gelu", false) || op.AttrBool("silu", false) {
			mult = 4.0
		}
		return outElems * mult
	case OpLayerNorm:
		return 8.0 * outElems
	case OpSoftmax:
		return 5.0 * outElems
	case OpReduce:
		x := in(0)
		if x != nil {
			return float64(x.Elements())
		}
		return outElems
	case OpTranspose, OpReshape, OpBroadcastInDim, OpGather, OpScatter, OpParameter:
		return 0
	default:
		return outElems
	}
}

// EstimateGraphFLOPs sums FLOPs across all ops.
func EstimateGraphFLOPs(g *ComputationGraph) float64 {
	if g == nil {
		return 0
	}
	total := 0.0
	for _, op := range g.Ops {
		total += EstimateOpFLOPs(op, g)
	}
	return total
}

// OpDataBytes returns the total input+output bytes touched by an op.
func OpDataBytes(op *GraphOp, g *ComputationGraph) float64 {
	if op == nil || g == nil {
		return 0
	}
	total := 0.0
	seen := map[string]bool{}
	for _, name := range op.Inputs {
		if t, ok := g.Tensors[name]; ok && !seen[name] {
			seen[name] = true
			total += t.Bytes()
		}
	}
	for _, name := range op.Outputs {
		if t, ok := g.Tensors[name]; ok && !seen[name] {
			seen[name] = true
			total += t.Bytes()
		}
	}
	return total
}

// EstimateArithmeticIntensity returns FLOPs per byte of operand traffic.
func EstimateArithmeticIntensity(op *GraphOp, g *ComputationGraph) float64 {
	bytes := OpDataBytes(op, g)
	if bytes <= 0 {
		return 0
	}
	return EstimateOpFLOPs(op, g) / bytes
}

// DotContractingDims resolves contracting dimensions for dot_general. It
// understands the default matmul convention as well as explicit
// contracting_dims = [lhsDim, rhsDim], lhs_contracting_dims / rhs_contracting_dims,
// and lists of contracting dims.
func DotContractingDims(op *GraphOp, lhs, rhs TensorShape) (batch []int, contract []int) {
	lr, rr := lhs.Rank(), rhs.Rank()
	if lr == 0 || rr == 0 {
		return nil, nil
	}
	if op != nil {
		if v := op.AttrInts("lhs_contracting_dims"); len(v) > 0 {
			contract = append(contract, v...)
		} else if m := op.AttrIntMatrix("contracting_dims"); len(m) >= 2 && len(m[0]) > 0 {
			contract = append(contract, m[0]...)
		} else if m := op.AttrIntMatrix("contracting_dims"); len(m) == 1 && len(m[0]) > 0 {
			contract = append(contract, m[0]...)
		} else if v := op.AttrInts("contracting_dims"); len(v) >= 2 && v[0] != v[1] {
			contract = append(contract, v[0], v[1])
		} else if v := op.AttrInts("contracting_dims"); len(v) == 1 {
			contract = append(contract, v[0])
		}
		if b := op.AttrInts("batch_dims"); len(b) > 0 {
			batch = append(batch, b...)
		}
	}
	if len(contract) == 0 {
		contract = []int{lr - 1}
		if rr >= 2 {
			contract = append(contract, rr-2)
		} else {
			contract = append(contract, 0)
		}
	}
	return batch, contract
}

// EstimateRooflineMs estimates the minimum op latency from peak TFLOPS and HBM
// bandwidth, returning compute-limited and memory-limited milliseconds.
func EstimateRooflineMs(op *GraphOp, g *ComputationGraph, peakTFLOPS, hbmBandwidthGBs float64) (computeMs, memoryMs float64) {
	flops := EstimateOpFLOPs(op, g)
	bytes := OpDataBytes(op, g)
	if peakTFLOPS > 0 {
		computeMs = flops / (peakTFLOPS * 1e12) * 1e3
	}
	if hbmBandwidthGBs > 0 {
		memoryMs = bytes / (hbmBandwidthGBs * 1e9) * 1e3
	}
	return computeMs, memoryMs
}

// RoundSig rounds to a fixed number of significant digits for display helpers.
func RoundSig(v float64, digits int) float64 {
	if v == 0 || math.IsNaN(v) || math.IsInf(v, 0) {
		return v
	}
	p := math.Pow(10, float64(digits)-math.Ceil(math.Log10(math.Abs(v))))
	return math.Round(v*p) / p
}

func first(s []string) string {
	if len(s) == 0 {
		return ""
	}
	return s[0]
}

func max64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}
