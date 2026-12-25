package scheduler

import (
	"math"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// OverlapMode names an async communication overlap pattern.
type OverlapMode string

const (
	OverlapNone              OverlapMode = ""
	OverlapAllGatherPrefetch OverlapMode = "allgather-prefetch"
	OverlapReduceScatterBwd  OverlapMode = "reducescatter-backward-overlap"
)

// OverlapOptions tunes the prefetch and backward overlap heuristics.
type OverlapOptions struct {
	PrefetchFactor        float64 // fraction of preceding compute duration used as prefetch lead
	BackwardOverlapFactor float64 // fraction of following compute duration overlapped with RS
}

// OverlapReport summarizes the overlap pass.
type OverlapReport struct {
	Prefetched         int     `json:"prefetched"`
	BackwardOverlapped int     `json:"backward_overlapped"`
	BaselineExposedMs  float64 `json:"baseline_exposed_ms"`
	ExposedCommMs      float64 `json:"exposed_comm_ms"`
	SavedMs            float64 `json:"saved_ms"`
	OverlapMs          float64 `json:"overlap_ms"`
	MakespanMs         float64 `json:"makespan_ms"`
}

func defaultOverlapOptions(opts OverlapOptions) OverlapOptions {
	if opts.PrefetchFactor <= 0 {
		opts.PrefetchFactor = 0.5
	}
	if opts.BackwardOverlapFactor <= 0 {
		opts.BackwardOverlapFactor = 0.5
	}
	if opts.PrefetchFactor > 1 {
		opts.PrefetchFactor = 1
	}
	if opts.BackwardOverlapFactor > 1 {
		opts.BackwardOverlapFactor = 1
	}
	return opts
}

func isBackwardOp(id string) bool {
	l := strings.ToLower(id)
	return strings.Contains(l, "backward") || strings.Contains(l, "grad") || strings.Contains(l, "dgrad") || strings.Contains(l, "wgrad")
}

// ApplyAsyncOverlap re-times collective events on the async stream to
// prefetch AllGather and overlap ReduceScatter with backward compute, then
// recomputes exposed communication and makespan.
func ApplyAsyncOverlap(sched *DAGSchedule, g *ir.ComputationGraph, opts OverlapOptions) *OverlapReport {
	report := &OverlapReport{BaselineExposedMs: sched.ExposedCommMs}
	if sched == nil || len(sched.Events) == 0 {
		return report
	}
	opts = defaultOverlapOptions(opts)
	opFinish := map[string]float64{}
	computeEvents := make([]ScheduleEvent, 0)
	for _, ev := range sched.Events {
		if ev.Stream == StreamCompute {
			computeEvents = append(computeEvents, ev)
			if ev.EndMs > opFinish[ev.OpID] {
				opFinish[ev.OpID] = ev.EndMs
			}
		}
	}
	sort.Slice(computeEvents, func(i, j int) bool { return computeEvents[i].StartMs < computeEvents[j].StartMs })
	deps := map[string][]string{}
	if g != nil {
		deps = g.Dependencies()
	}
	commEvents := make([]*ScheduleEvent, 0)
	for i := range sched.Events {
		if sched.Events[i].Stream == StreamCollective {
			commEvents = append(commEvents, &sched.Events[i])
		}
	}
	sort.SliceStable(commEvents, func(i, j int) bool {
		if commEvents[i].StartMs != commEvents[j].StartMs {
			return commEvents[i].StartMs < commEvents[j].StartMs
		}
		return commEvents[i].ID < commEvents[j].ID
	})
	streamFree := 0.0
	for _, ev := range commEvents {
		release := 0.0
		after := ""
		if len(ev.Dependencies) > 0 {
			after = ev.Dependencies[0]
		}
		if f, ok := opFinish[after]; ok {
			release = f
		} else {
			for _, ce := range computeEvents {
				release = math.Max(release, ce.EndMs)
			}
		}
		lead := 0.0
		switch {
		case ev.Kind == string(collectives.OpAllGather) || strings.Contains(strings.ToLower(ev.Name), "allgather") || strings.Contains(strings.ToLower(ev.Name), "prefetch"):
			pred := deps[after]
			if len(pred) > 0 {
				lead = opts.PrefetchFactor * opFinish[pred[0]]
			} else {
				lead = opts.PrefetchFactor * ev.DurationMs
			}
			// Record the selected overlap mode on the event metadata.
			ev.OverlapMode = OverlapAllGatherPrefetch
			report.Prefetched++
		case ev.Kind == string(collectives.OpReduceScatter) && (isBackwardOp(after) || isBackwardOp(ev.Name)):
			lead = opts.BackwardOverlapFactor * ev.DurationMs
			ev.OverlapMode = OverlapReduceScatterBwd
			report.BackwardOverlapped++
		}
		start := math.Max(streamFree, release-lead)
		if start < 0 {
			start = 0
		}
		ev.StartMs = start
		ev.EndMs = start + ev.DurationMs
		streamFree = ev.EndMs
	}
	RecomputeDAGScheduleMetrics(sched)
	report.ExposedCommMs = sched.ExposedCommMs
	report.OverlapMs = sched.OverlapMs
	report.MakespanMs = sched.MakespanMs
	report.SavedMs = report.BaselineExposedMs - report.ExposedCommMs
	if report.SavedMs < 0 {
		report.SavedMs = 0
	}
	return report
}

func appendOverlapTag(algo, tag string) string {
	if algo == "" {
		return tag
	}
	if strings.Contains(algo, tag) {
		return algo
	}
	return algo + "+" + tag
}

// RecomputeDAGScheduleMetrics refreshes makespan, communication, overlap, and
// exposed communication from the current event timestamps.
func RecomputeDAGScheduleMetrics(sched *DAGSchedule) {
	if sched == nil {
		return
	}
	sched.ComputeMs, sched.CommMs, sched.MakespanMs = 0, 0, 0
	windows := make([][2]float64, 0)
	for _, ev := range sched.Events {
		if ev.EndMs > sched.MakespanMs {
			sched.MakespanMs = ev.EndMs
		}
		switch ev.Stream {
		case StreamCompute:
			if ev.DurationMs > sched.ComputeMs {
				sched.ComputeMs = ev.DurationMs
			}
			if ev.DurationMs > 0 {
				windows = append(windows, [2]float64{ev.StartMs, ev.EndMs})
			}
		case StreamCollective:
			sched.CommMs += ev.DurationMs
		}
	}
	sort.Slice(windows, func(i, j int) bool { return windows[i][0] < windows[j][0] })
	merged := make([][2]float64, 0, len(windows))
	for _, w := range windows {
		if len(merged) > 0 && w[0] <= merged[len(merged)-1][1]+1e-12 {
			if w[1] > merged[len(merged)-1][1] {
				merged[len(merged)-1][1] = w[1]
			}
		} else {
			merged = append(merged, w)
		}
	}
	sched.OverlapMs, sched.ExposedCommMs = 0, 0
	for _, ev := range sched.Events {
		if ev.Stream != StreamCollective || ev.DurationMs <= 0 {
			continue
		}
		overlap := 0.0
		for _, w := range merged {
			lo, hi := math.Max(ev.StartMs, w[0]), math.Min(ev.EndMs, w[1])
			if hi > lo {
				overlap += hi - lo
			}
		}
		if overlap > ev.DurationMs {
			overlap = ev.DurationMs
		}
		sched.OverlapMs += overlap
		sched.ExposedCommMs += ev.DurationMs - overlap
	}
}
