package scheduler

import (
	"fmt"
	"math"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// StepMetrics summarizes achieved utilization and losses for one training
// or inference step.
type StepMetrics struct {
	TotalMs           float64 `json:"total_ms"`
	ComputeMs         float64 `json:"compute_ms"`
	CommMs            float64 `json:"comm_ms"`
	ExposedCommMs     float64 `json:"exposed_comm_ms"`
	OverlapMs         float64 `json:"overlap_ms"`
	OverlapPct        float64 `json:"overlap_pct"`
	PipelineBubbleMs  float64 `json:"pipeline_bubble_ms"`
	PipelineBubblePct float64 `json:"pipeline_bubble_pct"`
	TotalFlops        float64 `json:"total_flops"`
	TotalHBMBytes     float64 `json:"total_hbm_bytes"`
	EffectiveTFLOPS   float64 `json:"effective_tflops"`
	EffectiveHBMBWGBs float64 `json:"effective_hbm_gbs"`
	PeakTFLOPS        float64 `json:"peak_tflops"`
	PeakHBMBWGBs      float64 `json:"peak_hbm_gbs"`
	MFU               float64 `json:"mfu"`
	HFU               float64 `json:"hfu"`
	ExposedCommPct    float64 `json:"exposed_comm_pct"`
}

// ComputeStepMetrics combines Roofline FLOPs/HBM totals with a dual-stream
// DAG schedule and optional pipeline-parallel schedule.
func ComputeStepMetrics(hw HardwareSpec, g *ir.ComputationGraph, dag *DAGSchedule, pipe *PipelineSchedule) StepMetrics {
	m := StepMetrics{
		PeakTFLOPS:   hw.BF16TFLOPS,
		PeakHBMBWGBs: hw.HBMBandwidthGBs,
	}
	roof := RooflineGraph(g, hw)
	m.TotalFlops = roof.TotalFlops
	m.TotalHBMBytes = roof.TotalBytes
	m.ComputeMs = roof.DurationMs
	if dag != nil {
		m.ComputeMs = dag.ComputeMs
		m.CommMs = dag.CommMs
		m.ExposedCommMs = dag.ExposedCommMs
		m.OverlapMs = dag.OverlapMs
		if dag.MakespanMs > m.TotalMs {
			m.TotalMs = dag.MakespanMs
		}
	}
	if pipe != nil {
		replicas := float64(max(pipe.Config.Microbatches, 1))
		m.TotalFlops *= replicas
		m.TotalHBMBytes *= replicas
		m.PipelineBubbleMs = pipe.BubbleMs
		m.PipelineBubblePct = pipe.BubblePct
		if pipe.MakespanMs > m.TotalMs {
			m.TotalMs = pipe.MakespanMs
		}
		pipeComm, pipeExposed := pipelineCommunicationMetrics(pipe)
		m.CommMs += pipeComm
		m.ExposedCommMs += pipeExposed
		m.OverlapMs += math.Max(0, pipeComm-pipeExposed)
	}
	if m.TotalMs <= 0 {
		return m
	}
	m.OverlapPct = 100 * m.OverlapMs / math.Max(1e-12, m.CommMs)
	m.ExposedCommPct = 100 * m.ExposedCommMs / m.TotalMs
	m.EffectiveTFLOPS = m.TotalFlops / (m.TotalMs * 1e9)
	m.EffectiveHBMBWGBs = m.TotalHBMBytes / (m.TotalMs * 1e6) // bytes / (ms*1e6) = GB/s
	if m.PeakTFLOPS > 0 {
		m.MFU = math.Min(1, m.EffectiveTFLOPS/m.PeakTFLOPS)
	}
	if m.PeakHBMBWGBs > 0 {
		m.HFU = math.Min(1, m.EffectiveHBMBWGBs/m.PeakHBMBWGBs)
	}
	return m
}

func pipelineCommunicationMetrics(pipe *PipelineSchedule) (commMs, exposedMs float64) {
	for _, op := range pipe.Ops {
		if op.Phase == "comm_forward" || op.Phase == "comm_backward" {
			commMs += op.DurationMs
		}
	}
	// Aggregate compute busy time per stage (mutual exclusion per stage).
	byStage := map[int][][2]float64{}
	for _, op := range pipe.Ops {
		if !op.Bubble && (op.Phase == "forward" || op.Phase == "backward") {
			byStage[op.Stage] = append(byStage[op.Stage], [2]float64{op.StartMs, op.EndMs})
		}
	}
	for _, op := range pipe.Ops {
		if op.Phase != "comm_forward" && op.Phase != "comm_backward" {
			continue
		}
		overlap := 0.0
		for _, windows := range byStage {
			for _, w := range windows {
				lo, hi := math.Max(op.StartMs, w[0]), math.Min(op.EndMs, w[1])
				if hi > lo {
					overlap += hi - lo
					break // one compute lane per stage
				}
			}
		}
		if overlap > op.DurationMs {
			overlap = op.DurationMs
		}
		exposedMs += op.DurationMs - overlap
	}
	return commMs, exposedMs
}

// MetricsSummary returns a compact scorecard line.
func MetricsSummary(m StepMetrics) string {
	return fmt.Sprintf("step=%.4fms MFU=%.1f%% HFU=%.1f%% exposed_comm=%.4fms (%.1f%%) bubble=%.1f%% overlap=%.1f%%",
		m.TotalMs, m.MFU*100, m.HFU*100, m.ExposedCommMs, m.ExposedCommPct, m.PipelineBubblePct, m.OverlapPct)
}
