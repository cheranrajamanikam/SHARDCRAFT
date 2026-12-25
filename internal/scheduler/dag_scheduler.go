package scheduler

import (
	"fmt"
	"math"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// Stream identifies a hardware execution lane in the schedule.
type Stream string

const (
	StreamCompute    Stream = "compute"
	StreamCollective Stream = "collective"
)

// CommActivity is one collective operation to be placed on the async stream.
type CommActivity struct {
	ID         string
	Name       string
	Kind       collectives.OpKind
	AfterOp    string
	Bytes      float64
	DurationMs float64
	Rank       int
	Algorithm  string
}

// ScheduleEvent is one timed compute or collective interval.
type ScheduleEvent struct {
	ID           string      `json:"id"`
	OpID         string      `json:"op_id"`
	Name         string      `json:"name"`
	Stream       Stream      `json:"stream"`
	Category     string      `json:"category"`
	Kind         string      `json:"kind,omitempty"`
	Rank         int         `json:"rank"`
	StartMs      float64     `json:"start_ms"`
	EndMs        float64     `json:"end_ms"`
	DurationMs   float64     `json:"duration_ms"`
	Bytes        float64     `json:"bytes,omitempty"`
	Algorithm    string      `json:"algorithm,omitempty"`
	OverlapMode  OverlapMode `json:"overlap_mode,omitempty"`
	Dependencies []string    `json:"dependencies,omitempty"`
}

// DAGSchedule is the two-stream schedule of a computation graph.
type DAGSchedule struct {
	Events        []ScheduleEvent `json:"events"`
	MakespanMs    float64         `json:"makespan_ms"`
	ComputeMs     float64         `json:"compute_ms"`
	CommMs        float64         `json:"comm_ms"`
	ExposedCommMs float64         `json:"exposed_comm_ms"`
	OverlapMs     float64         `json:"overlap_ms"`
	Streams       []Stream        `json:"streams"`
}

// DAGSchedulerOptions controls async collective overlap.
type DAGSchedulerOptions struct {
	AllowAsyncOverlap bool
	CollectiveGapMs   float64
}

// EstimateCommDurationMs converts collective bytes to a link-bandwidth-bound
// duration in milliseconds (bytes / (GB/s) = ns, /1e6 = ms).
func EstimateCommDurationMs(bytes, linkBandwidthGBs float64) float64 {
	if bytes <= 0 {
		return 0
	}
	if linkBandwidthGBs <= 0 {
		linkBandwidthGBs = 100
	}
	return bytes / linkBandwidthGBs / 1e6
}

// ScheduleDAG schedules compute ops on the compute stream and collectives on
// an async collective stream, measuring overlapped vs exposed communication.
func ScheduleDAG(g *ir.ComputationGraph, hw HardwareSpec, comm []CommActivity, opts DAGSchedulerOptions) (*DAGSchedule, error) {
	if g == nil {
		return nil, fmt.Errorf("nil computation graph")
	}
	ops, err := g.TopologicalSort()
	if err != nil {
		return nil, fmt.Errorf("topological sort: %w", err)
	}
	sched := &DAGSchedule{Streams: []Stream{StreamCompute, StreamCollective}, Events: []ScheduleEvent{}}
	opFinish := map[string]float64{}
	opIndex := map[string]int{}
	computeFree := 0.0
	for i, op := range ops {
		id := op.IDOrName()
		opIndex[id] = i
		r := RooflineOpDuration(op, g, hw)
		start := computeFree
		end := start + r.DurationMs
		computeFree = end
		opFinish[id] = end
		if r.DurationMs > sched.ComputeMs {
			sched.ComputeMs = r.DurationMs
		}
		sched.Events = append(sched.Events, ScheduleEvent{
			ID: "compute-" + id, OpID: id, Name: id,
			Stream: StreamCompute, Category: "compute", Kind: string(op.Kind),
			StartMs: start, EndMs: end, DurationMs: r.DurationMs,
		})
	}
	ordered := append([]CommActivity(nil), comm...)
	sort.SliceStable(ordered, func(i, j int) bool {
		ai, aj := opIndex[ordered[i].AfterOp], opIndex[ordered[j].AfterOp]
		if ordered[i].AfterOp != "" && ordered[j].AfterOp != "" && ai != aj {
			return ai < aj
		}
		if ordered[i].ID != ordered[j].ID {
			return ordered[i].ID < ordered[j].ID
		}
		return ordered[i].Name < ordered[j].Name
	})
	collectiveFree := 0.0
	for _, ca := range ordered {
		dur := ca.DurationMs
		if dur <= 0 {
			dur = EstimateCommDurationMs(ca.Bytes, hw.LinkBandwidthGBs)
		}
		release := 0.0
		if !opts.AllowAsyncOverlap || ca.AfterOp == "" {
			release = computeFree
		} else if fin, ok := opFinish[ca.AfterOp]; ok {
			release = fin
		} else {
			release = computeFree
		}
		start := math.Max(release, collectiveFree)
		end := start + dur
		collectiveFree = end
		sched.CommMs += dur
		name := ca.Name
		if name == "" {
			name = ca.ID
		}
		kind := ""
		if ca.Kind != "" {
			kind = string(ca.Kind)
		}
		sched.Events = append(sched.Events, ScheduleEvent{
			ID: "comm-" + ca.ID, OpID: ca.ID, Name: name,
			Stream: StreamCollective, Category: "collective", Kind: kind,
			Rank: ca.Rank, StartMs: start, EndMs: end, DurationMs: dur,
			Bytes: ca.Bytes, Algorithm: ca.Algorithm, Dependencies: []string{ca.AfterOp},
		})
	}
	sort.SliceStable(sched.Events, func(i, j int) bool {
		a, b := sched.Events[i], sched.Events[j]
		if a.StartMs != b.StartMs {
			return a.StartMs < b.StartMs
		}
		if a.Stream != b.Stream {
			return a.Stream < b.Stream
		}
		return a.ID < b.ID
	})
	sched.MakespanMs = math.Max(computeFree, collectiveFree)
	var computeWindows [][2]float64
	for _, ev := range sched.Events {
		if ev.Stream == StreamCompute && ev.DurationMs > 0 {
			computeWindows = append(computeWindows, [2]float64{ev.StartMs, ev.EndMs})
		}
	}
	sort.Slice(computeWindows, func(i, j int) bool { return computeWindows[i][0] < computeWindows[j][0] })
	// Merge overlapping compute intervals to avoid double-counting overlap.
	merged := make([][2]float64, 0, len(computeWindows))
	for _, w := range computeWindows {
		if len(merged) > 0 && w[0] <= merged[len(merged)-1][1]+1e-12 {
			if w[1] > merged[len(merged)-1][1] {
				merged[len(merged)-1][1] = w[1]
			}
		} else {
			merged = append(merged, w)
		}
	}
	for _, ev := range sched.Events {
		if ev.Stream != StreamCollective || ev.DurationMs <= 0 {
			continue
		}
		overlap := 0.0
		for _, w := range merged {
			lo := math.Max(ev.StartMs, w[0])
			hi := math.Min(ev.EndMs, w[1])
			if hi > lo {
				overlap += hi - lo
			}
		}
		sched.OverlapMs += overlap
		evOverlap := overlap
		if evOverlap > ev.DurationMs {
			evOverlap = ev.DurationMs
		}
		sched.ExposedCommMs += ev.DurationMs - evOverlap
	}
	return sched, nil
}

// DAGScheduleSummary returns a compact human-readable schedule line.
func DAGScheduleSummary(s *DAGSchedule) string {
	if s == nil {
		return "<nil schedule>"
	}
	return fmt.Sprintf("makespan=%.4fms compute=%.4fms comm=%.4fms exposed=%.4fms overlap=%.4fms",
		s.MakespanMs, s.ComputeMs, s.CommMs, s.ExposedCommMs, s.OverlapMs)
}
