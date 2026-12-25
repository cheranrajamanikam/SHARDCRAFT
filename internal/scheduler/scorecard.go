package scheduler

import (
	"fmt"
	"os"
	"strings"
)

// ScorecardInput aggregates scheduler and simulation results for reporting.
type ScorecardInput struct {
	Title          string
	Topology       string
	HardwareName   string
	Mesh           string
	Ranks          int
	Collectives    int
	Microbatches   int
	Hardware       HardwareSpec
	Roofline       RooflineSummary
	DAG            *DAGSchedule
	Overlap        *OverlapReport
	Pipeline       *PipelineSchedule
	Metrics        StepMetrics
	Critical       *CriticalPathReport
	Sweep          *WhatIfSweepReport
	BarrierSummary string
	ChaosSummary   string
}

// GenerateMarkdownScorecard renders an architecture and MFU scorecard.
func GenerateMarkdownScorecard(in ScorecardInput) string {
	var b strings.Builder
	title := in.Title
	if title == "" {
		title = "SHARDCRAFT Architecture & MFU Scorecard"
	}
	fmt.Fprintf(&b, "# %s\n\n", title)
	fmt.Fprintf(&b, "- **Topology:** %s  \n", orDash(in.Topology))
	fmt.Fprintf(&b, "- **Device mesh:** %s (%d ranks)  \n", orDash(in.Mesh), in.Ranks)
	fmt.Fprintf(&b, "- **Hardware:** %s (%.0f BF16 TFLOPS, %.0f GB/s HBM)  \n",
		orDash(in.HardwareName), in.Hardware.BF16TFLOPS, in.Hardware.HBMBandwidthGBs)
	fmt.Fprintf(&b, "- **Ops / collectives / microbatches:** %d / %d / %d\n\n",
		len(in.Roofline.Ops), in.Collectives, in.Microbatches)

	b.WriteString("## Step Performance\n\n")
	b.WriteString("| Metric | Value |\n| --- | ---: |\n")
	fmt.Fprintf(&b, "| Step time | %.4f ms |\n", in.Metrics.TotalMs)
	fmt.Fprintf(&b, "| Compute time | %.4f ms |\n", in.Metrics.ComputeMs)
	fmt.Fprintf(&b, "| Communication time | %.4f ms |\n", in.Metrics.CommMs)
	fmt.Fprintf(&b, "| Exposed communication | %.4f ms (%.1f%%) |\n", in.Metrics.ExposedCommMs, in.Metrics.ExposedCommPct)
	fmt.Fprintf(&b, "| Overlapped communication | %.4f ms (%.1f%%) |\n", in.Metrics.OverlapMs, in.Metrics.OverlapPct)
	fmt.Fprintf(&b, "| Pipeline bubble | %.4f ms (%.1f%%) |\n", in.Metrics.PipelineBubbleMs, in.Metrics.PipelineBubblePct)
	fmt.Fprintf(&b, "| Effective / peak TFLOPS | %.1f / %.1f |\n", in.Metrics.EffectiveTFLOPS, in.Metrics.PeakTFLOPS)
	fmt.Fprintf(&b, "| **MFU** | **%.2f%%** |\n", in.Metrics.MFU*100)
	fmt.Fprintf(&b, "| **HFU** | **%.2f%%** |\n", in.Metrics.HFU*100)
	if in.DAG != nil {
		fmt.Fprintf(&b, "| Dual-stream makespan | %s |\n", DAGScheduleSummary(in.DAG))
	}
	b.WriteString("\n")

	if len(in.Roofline.Ops) > 0 {
		b.WriteString("## Roofline Operation Breakdown\n\n")
		b.WriteString("| Op | FLOPs | HBM Bytes | AI (FLOP/B) | Compute ms | Memory ms | Duration ms | Bottleneck |\n")
		b.WriteString("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n")
		for _, op := range SortedRooflineOps(in.Roofline) {
			fmt.Fprintf(&b, "| %s | %.3g | %.3g | %.2f | %.4f | %.4f | %.4f | %s |\n",
				op.OpID, op.Flops, op.DataBytes, op.ArithmeticIntensity,
				op.ComputeMs, op.MemoryMs, op.DurationMs, op.Bottleneck)
		}
		b.WriteString("\n")
	}
	if in.Overlap != nil {
		fmt.Fprintf(&b, "## Async Overlap\n\n- Prefetched AllGather: %d\n- Backward ReduceScatter overlaps: %d\n- Communication saved: %.4f ms\n\n",
			in.Overlap.Prefetched, in.Overlap.BackwardOverlapped, in.Overlap.SavedMs)
	}
	if in.Pipeline != nil {
		fmt.Fprintf(&b, "## Pipeline Parallelism\n\n- Schedule: %s\n- Stages / microbatches: %d / %d\n- Makespan: %.4f ms, bubble: %.1f%%, peak active stages: %d\n\n",
			in.Pipeline.Config.Schedule, in.Pipeline.Config.Stages, in.Pipeline.Config.Microbatches,
			in.Pipeline.MakespanMs, in.Pipeline.BubblePct, in.Pipeline.PeakActiveStages)
	}
	if in.Critical != nil && len(in.Critical.Bottlenecks) > 0 {
		b.WriteString("## Top 5 Bottlenecks\n\n")
		b.WriteString("| Op | Stream | Duration ms | Slack ms | Critical | Reason |\n")
		b.WriteString("| --- | --- | ---: | ---: | :---: | --- |\n")
		for _, bn := range in.Critical.Bottlenecks {
			fmt.Fprintf(&b, "| %s | %s | %.4f | %.4f | %t | %s |\n",
				bn.OpID, bn.Stream, bn.DurationMs, bn.SlackMs, bn.Critical, bn.Reason)
		}
		b.WriteString("\n")
	}
	if in.Sweep != nil && len(in.Sweep.Scenarios) > 0 {
		b.WriteString("## What-If Sweep\n\n")
		b.WriteString("| Scenario | Mesh | Algo | Step ms | Delta ms | MFU |\n")
		b.WriteString("| --- | --- | --- | ---: | ---: | ---: |\n")
		fmt.Fprintf(&b, "| %s | %s | baseline | %.4f | 0.0000 | %.2f%% |\n",
			in.Sweep.Baseline.Name, in.Sweep.Baseline.Mesh, in.Sweep.Baseline.EstimatedStepMs, in.Sweep.Baseline.MFU*100)
		for _, sc := range RankWhatIfScenarios(in.Sweep) {
			fmt.Fprintf(&b, "| %s | %s | %s | %.4f | %+.4f | %.2f%% |\n",
				sc.Name, sc.Mesh, sc.Algorithm, sc.EstimatedStepMs, sc.DeltaStepMs, sc.MFU*100)
		}
		fmt.Fprintf(&b, "\n**Recommended:** %s (%.4f ms)\n\n", in.Sweep.Best.Name, in.Sweep.Best.EstimatedStepMs)
	}
	if in.BarrierSummary != "" || in.ChaosSummary != "" {
		b.WriteString("## Simulation Notes\n\n")
		if in.BarrierSummary != "" {
			fmt.Fprintf(&b, "- Barriers: %s\n", in.BarrierSummary)
		}
		if in.ChaosSummary != "" {
			fmt.Fprintf(&b, "- Chaos: %s\n", in.ChaosSummary)
		}
		b.WriteString("\n")
	}
	return b.String()
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

// WriteScorecard writes the Markdown scorecard to path.
func WriteScorecard(path string, in ScorecardInput) error {
	return os.WriteFile(path, []byte(GenerateMarkdownScorecard(in)), 0o644)
}
