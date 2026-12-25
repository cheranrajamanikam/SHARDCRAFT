package scheduler

import (
	"math"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// WhatIfScenario describes an alternative mesh/algorithm configuration.
type WhatIfScenario struct {
	Name           string
	Mesh           ir.DeviceMesh
	Algorithm      string  // collective algorithm override (ring-allreduce, nvls, pat-allreduce, double-binary-tree)
	CollCommFactor float64 // explicit multiplier on collective durations
	Notes          []string
}

// WhatIfResult is the estimated step-time and utilization of one scenario.
type WhatIfResult struct {
	Name            string  `json:"name"`
	Mesh            string  `json:"mesh,omitempty"`
	Algorithm       string  `json:"algorithm,omitempty"`
	EstimatedStepMs float64 `json:"estimated_step_ms"`
	MFU             float64 `json:"mfu"`
	HFU             float64 `json:"hfu"`
	ExposedCommMs   float64 `json:"exposed_comm_ms"`
	BubblePct       float64 `json:"bubble_pct"`
	DeltaStepMs     float64 `json:"delta_step_ms"`
	DeltaMFU        float64 `json:"delta_mfu"`
}

// WhatIfSweepReport compares a baseline against all candidate scenarios.
type WhatIfSweepReport struct {
	Baseline  WhatIfResult   `json:"baseline"`
	Scenarios []WhatIfResult `json:"scenarios"`
	Best      WhatIfResult   `json:"best"`
}

func meshString(m ir.DeviceMesh) string {
	parts := make([]string, 0, len(m.Axes))
	for _, a := range m.Axes {
		parts = append(parts, a.Name+"="+itoaSch(a.Size))
	}
	return strings.Join(parts, "x")
}

func itoaSch(v int) string {
	if v == 0 {
		return "0"
	}
	s := ""
	for v > 0 {
		s = string(rune('0'+v%10)) + s
		v /= 10
	}
	return s
}

func axisSize(m ir.DeviceMesh, names ...string) int {
	for _, name := range names {
		if a, ok := m.Axis(name); ok {
			return a.Size
		}
	}
	return 0
}

func algoCommRatio(algo, baseAlgo string, ranks int, bytes float64, linkBWGBs float64) float64 {
	if algo == "" || algo == baseAlgo || ranks <= 1 || bytes <= 0 {
		return 1
	}
	if linkBWGBs <= 0 {
		linkBWGBs = 100
	}
	base := collectives.AnalyticalTimeNs(baseAlgo, collectives.OpAllReduce, ranks, bytes, linkBWGBs, 1000)
	alt := collectives.AnalyticalTimeNs(algo, collectives.OpAllReduce, ranks, bytes, linkBWGBs, 1000)
	if base <= 0 {
		return 1
	}
	return alt / base
}

// RunWhatIfSweep evaluates alternative sharding axes and collective algorithm
// choices against a baseline dual-stream schedule.
func RunWhatIfSweep(g *ir.ComputationGraph, hw HardwareSpec, baseDAG *DAGSchedule, baseMetrics StepMetrics, scenarios []WhatIfScenario) *WhatIfSweepReport {
	rep := &WhatIfSweepReport{Scenarios: make([]WhatIfResult, 0, len(scenarios))}
	if baseDAG == nil {
		return rep
	}
	rep.Baseline = WhatIfResult{
		Name: "baseline", Mesh: meshString(g.Mesh),
		EstimatedStepMs: baseMetrics.TotalMs, MFU: baseMetrics.MFU, HFU: baseMetrics.HFU,
		ExposedCommMs: baseMetrics.ExposedCommMs, BubblePct: baseMetrics.PipelineBubblePct,
	}
	rep.Best = rep.Baseline
	baseRanks := max(g.Mesh.NumDevices(), 1)
	baseTP := max(axisSize(g.Mesh, "tensor", "model", "tp"), 1)
	for _, sc := range scenarios {
		est := baseDAG.clone()
		commRatio := algoCommRatio(sc.Algorithm, "ring-allreduce", baseRanks, 1<<20, hw.LinkBandwidthGBs)
		if sc.CollCommFactor > 0 {
			commRatio *= sc.CollCommFactor
		}
		altTP := baseTP
		if sc.Mesh.NumDevices() > 0 {
			if tp := axisSize(sc.Mesh, "tensor", "model", "tp"); tp > 0 {
				altTP = tp
			}
		}
		computeScale := float64(baseTP) / float64(max(altTP, 1))
		if computeScale > 4 {
			computeScale = 4
		}
		computeCursor := 0.0
		commCursor := 0.0
		for i := range est.Events {
			ev := &est.Events[i]
			if ev.Stream == StreamCompute {
				ev.DurationMs *= computeScale
				ev.StartMs = computeCursor
				ev.EndMs = ev.StartMs + ev.DurationMs
				computeCursor = ev.EndMs
			} else {
				ev.DurationMs *= commRatio
				if ev.DurationMs < 0 {
					ev.DurationMs = 0
				}
				ev.StartMs = math.Max(commCursor, ev.StartMs)
				ev.EndMs = ev.StartMs + ev.DurationMs
				commCursor = ev.EndMs
			}
		}
		ApplyAsyncOverlap(est, g, OverlapOptions{})
		metrics := ComputeStepMetrics(hw, g, est, nil)
		res := WhatIfResult{
			Name: sc.Name, Mesh: meshString(sc.Mesh), Algorithm: sc.Algorithm,
			EstimatedStepMs: metrics.TotalMs, MFU: metrics.MFU, HFU: metrics.HFU,
			ExposedCommMs: metrics.ExposedCommMs, BubblePct: metrics.PipelineBubblePct,
			DeltaStepMs: metrics.TotalMs - rep.Baseline.EstimatedStepMs,
			DeltaMFU:    metrics.MFU - rep.Baseline.MFU,
		}
		rep.Scenarios = append(rep.Scenarios, res)
		if res.EstimatedStepMs < rep.Best.EstimatedStepMs || (res.EstimatedStepMs == rep.Best.EstimatedStepMs && res.MFU > rep.Best.MFU) {
			rep.Best = res
		}
	}
	return rep
}

func (d *DAGSchedule) clone() *DAGSchedule {
	if d == nil {
		return nil
	}
	out := *d
	out.Events = append([]ScheduleEvent(nil), d.Events...)
	out.Streams = append([]Stream(nil), d.Streams...)
	return &out
}

// RankWhatIfScenarios returns scenarios sorted by ascending estimated step
// time (best first).
func RankWhatIfScenarios(rep *WhatIfSweepReport) []WhatIfResult {
	if rep == nil {
		return nil
	}
	out := append([]WhatIfResult(nil), rep.Scenarios...)
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].EstimatedStepMs != out[j].EstimatedStepMs {
			return out[i].EstimatedStepMs < out[j].EstimatedStepMs
		}
		return out[i].Name < out[j].Name
	})
	return out
}
