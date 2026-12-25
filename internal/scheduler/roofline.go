// Package scheduler models hardware Roofline op durations, dual-stream DAG
// scheduling, pipeline parallelism, utilization metrics, critical paths,
// what-if sweeps, and Perfetto/scorecard exports.
package scheduler

import (
	"fmt"
	"math"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// HardwareSpec describes the accelerator limits used by Roofline timing.
type HardwareSpec struct {
	Name             string  `json:"name"`
	BF16TFLOPS       float64 `json:"bf16_tflops"`
	FP8TFLOPS        float64 `json:"fp8_tflops"`
	HBMGB            float64 `json:"hbm_gb"`
	HBMBandwidthGBs  float64 `json:"hbm_bandwidth_gbs"`
	LinkBandwidthGBs float64 `json:"link_bandwidth_gbs"`
}

// DefaultHardware returns the GB300 NVL72 accelerator profile.
func DefaultHardware() HardwareSpec { return HardwareFromProfile(topology.ProfileGB300) }

// HardwareFromProfile converts a topology hardware profile into Roofline
// limits. Unknown profiles fall back to the default GB300 profile.
func HardwareFromProfile(profile string) HardwareSpec {
	spec, ok := topology.ProfileByName(profile)
	if !ok {
		spec = topology.MustProfile(topology.ProfileGB300)
	}
	return HardwareSpec{
		Name:             spec.Name,
		BF16TFLOPS:       spec.BF16TFLOPS,
		FP8TFLOPS:        spec.FP8TFLOPS,
		HBMGB:            spec.HBMGB,
		HBMBandwidthGBs:  spec.HBMBandwidthGBs,
		LinkBandwidthGBs: spec.LinkBandwidthGBs,
	}
}

// RooflineResult is the compute/memory decomposition of one graph op.
type RooflineResult struct {
	OpID                string  `json:"op_id"`
	Flops               float64 `json:"flops"`
	DataBytes           float64 `json:"data_bytes"`
	ArithmeticIntensity float64 `json:"arithmetic_intensity"`
	ComputeMs           float64 `json:"compute_ms"`
	MemoryMs            float64 `json:"memory_ms"`
	DurationMs          float64 `json:"duration_ms"`
	RidgePoint          float64 `json:"ridge_point"`
	Bottleneck          string  `json:"bottleneck"`
}

// RooflineSummary aggregates op-level durations across a computation graph.
type RooflineSummary struct {
	Hardware   HardwareSpec     `json:"hardware"`
	TotalFlops float64          `json:"total_flops"`
	TotalBytes float64          `json:"total_bytes"`
	ComputeMs  float64          `json:"compute_ms"`
	MemoryMs   float64          `json:"memory_ms"`
	DurationMs float64          `json:"duration_ms"`
	RidgePoint float64          `json:"ridge_point"`
	CriticalOp string           `json:"critical_op,omitempty"`
	Ops        []RooflineResult `json:"ops"`
}

func hardwareForOp(g *ir.ComputationGraph, op *ir.GraphOp, hw HardwareSpec) (peakTFLOPS, hbmGBs float64) {
	peakTFLOPS = hw.BF16TFLOPS
	if peakTFLOPS <= 0 {
		peakTFLOPS = 1000
	}
	hbmGBs = hw.HBMBandwidthGBs
	if hbmGBs <= 0 {
		hbmGBs = 1000
	}
	if op != nil {
		dt := op.AttrString("dtype", "")
		if dt == "" && g != nil && len(op.Outputs) > 0 {
			if t, ok := g.Tensor(op.Outputs[0]); ok && t != nil {
				dt = string(t.DType)
			}
		}
		if dt == "FP8" || dt == "fp8" || dt == "e4m3fn" || dt == "e5m2" {
			if hw.FP8TFLOPS > 0 {
				peakTFLOPS = hw.FP8TFLOPS
			}
		}
	}
	return peakTFLOPS, hbmGBs
}

// RooflineOpDuration computes the compute/memory Roofline time of one op.
func RooflineOpDuration(op *ir.GraphOp, g *ir.ComputationGraph, hw HardwareSpec) RooflineResult {
	res := RooflineResult{OpID: op.IDOrName()}
	peak, hbm := hardwareForOp(g, op, hw)
	res.Flops = ir.EstimateOpFLOPs(op, g)
	res.DataBytes = ir.OpDataBytes(op, g)
	if res.DataBytes > 0 {
		res.ArithmeticIntensity = res.Flops / res.DataBytes
	}
	res.RidgePoint = peak * 1e12 / (hbm * 1e9)
	res.ComputeMs, res.MemoryMs = ir.EstimateRooflineMs(op, g, peak, hbm)
	if res.ComputeMs < 0 {
		res.ComputeMs = 0
	}
	if res.MemoryMs < 0 {
		res.MemoryMs = 0
	}
	if res.ComputeMs >= res.MemoryMs {
		res.DurationMs = res.ComputeMs
		res.Bottleneck = "compute"
	} else {
		res.DurationMs = res.MemoryMs
		res.Bottleneck = "memory"
	}
	return res
}

// RooflineGraph evaluates every op in a computation graph under hw.
func RooflineGraph(g *ir.ComputationGraph, hw HardwareSpec) RooflineSummary {
	sum := RooflineSummary{Hardware: hw, Ops: make([]RooflineResult, 0)}
	if g == nil {
		return sum
	}
	ops, err := g.TopologicalSort()
	if err != nil {
		ops = append([]*ir.GraphOp(nil), g.Ops...)
	}
	for _, op := range ops {
		r := RooflineOpDuration(op, g, hw)
		sum.Ops = append(sum.Ops, r)
		sum.TotalFlops += r.Flops
		sum.TotalBytes += r.DataBytes
		sum.ComputeMs += r.ComputeMs
		sum.MemoryMs += r.MemoryMs
		sum.DurationMs += r.DurationMs
		if r.DurationMs > 0 && (sum.CriticalOp == "" || r.DurationMs > maxRooflineOp(sum.Ops, r.OpID)) {
			sum.CriticalOp = r.OpID
		}
	}
	if len(sum.Ops) > 0 {
		sum.RidgePoint = sum.Ops[0].RidgePoint
	}
	return sum
}

func maxRooflineOp(ops []RooflineResult, except string) float64 {
	m := 0.0
	for _, o := range ops {
		if o.OpID != except && o.DurationMs > m {
			m = o.DurationMs
		}
	}
	return m
}

// EffectiveTFLOPS estimates achieved compute throughput in TFLOPS.
func EffectiveTFLOPS(flops, durationMs float64) float64 {
	if durationMs <= 0 || math.IsNaN(durationMs) {
		return 0
	}
	return flops / (durationMs * 1e9)
}

// SortedRooflineOps returns op results sorted by descending duration.
func SortedRooflineOps(sum RooflineSummary) []RooflineResult {
	out := append([]RooflineResult(nil), sum.Ops...)
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].DurationMs != out[j].DurationMs {
			return out[i].DurationMs > out[j].DurationMs
		}
		return out[i].OpID < out[j].OpID
	})
	return out
}

// RooflineSummaryText returns a compact human-readable summary.
func RooflineSummaryText(sum RooflineSummary) string {
	return fmt.Sprintf("%s ops=%d flops=%.3g duration=%.4fms ridge=%.1f FLOP/B critical=%s",
		sum.Hardware.Name, len(sum.Ops), sum.TotalFlops, sum.DurationMs, sum.RidgePoint, sum.CriticalOp)
}
