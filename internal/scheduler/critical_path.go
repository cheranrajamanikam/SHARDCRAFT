package scheduler

import (
	"fmt"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// Bottleneck describes one high-impact operation on a step's critical path.
type Bottleneck struct {
	OpID       string  `json:"op_id"`
	Name       string  `json:"name"`
	Stream     Stream  `json:"stream"`
	StartMs    float64 `json:"start_ms"`
	EndMs      float64 `json:"end_ms"`
	DurationMs float64 `json:"duration_ms"`
	SlackMs    float64 `json:"slack_ms"`
	Critical   bool    `json:"critical"`
	Reason     string  `json:"reason"`
}

// CriticalPathReport contains the longest dependency chain and top
// bottlenecks for one schedule.
type CriticalPathReport struct {
	Path        []string     `json:"path"`
	TotalMs     float64      `json:"total_ms"`
	Bottlenecks []Bottleneck `json:"bottlenecks"`
	Events      int          `json:"events"`
}

// AnalyzeCriticalPath finds the longest ordered event chain and flags the top
// five step-time bottlenecks with slack estimates.
func AnalyzeCriticalPath(sched *DAGSchedule, g *ir.ComputationGraph) *CriticalPathReport {
	rep := &CriticalPathReport{Path: []string{}, Bottlenecks: []Bottleneck{}}
	if sched == nil || len(sched.Events) == 0 {
		return rep
	}
	events := sched.Events
	n := len(events)
	rep.Events = n
	dist := make([]float64, n)
	prev := make([]int, n)
	for i := range prev {
		prev[i] = -1
	}
	for i, ev := range events {
		best, bestPrev := 0.0, -1
		for j := 0; j < i; j++ {
			if events[j].EndMs <= ev.StartMs+1e-9 && dist[j] > best {
				best = dist[j]
				bestPrev = j
			}
		}
		dist[i] = best + ev.DurationMs
		prev[i] = bestPrev
	}
	last, total := 0, 0.0
	for i, d := range dist {
		if d > total {
			total = d
			last = i
		}
	}
	rep.TotalMs = total
	for cur := last; cur >= 0; cur = prev[cur] {
		rep.Path = append(rep.Path, events[cur].ID)
	}
	for i, j := 0, len(rep.Path)-1; i < j; i, j = i+1, j-1 {
		rep.Path[i], rep.Path[j] = rep.Path[j], rep.Path[i]
	}
	tail := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		for j := i + 1; j < n; j++ {
			if events[i].EndMs <= events[j].StartMs+1e-9 && dist[j] > tail[i] {
				tail[i] = dist[j]
			}
		}
	}
	criticalSet := map[string]bool{}
	for _, id := range rep.Path {
		criticalSet[id] = true
	}
	for i, ev := range events {
		slack := total - (ev.DurationMs + tail[i])
		if slack < 0 {
			slack = 0
		}
		reason := "compute Roofline bound"
		if ev.Stream == StreamCollective {
			reason = "exposed collective communication"
			if ev.OverlapMode != "" {
				reason = "async collective (" + string(ev.OverlapMode) + ")"
			}
		}
		rep.Bottlenecks = append(rep.Bottlenecks, Bottleneck{
			OpID: ev.OpID, Name: ev.Name, Stream: ev.Stream,
			StartMs: ev.StartMs, EndMs: ev.EndMs, DurationMs: ev.DurationMs,
			SlackMs: slack, Critical: criticalSet[ev.ID], Reason: reason,
		})
	}
	sort.SliceStable(rep.Bottlenecks, func(i, j int) bool {
		a, b := rep.Bottlenecks[i], rep.Bottlenecks[j]
		if a.Critical != b.Critical {
			return a.Critical
		}
		if a.DurationMs != b.DurationMs {
			return a.DurationMs > b.DurationMs
		}
		return a.OpID < b.OpID
	})
	if len(rep.Bottlenecks) > 5 {
		rep.Bottlenecks = rep.Bottlenecks[:5]
	}
	return rep
}

// FormatCriticalPath returns a concise summary of the top bottlenecks.
func FormatCriticalPath(rep *CriticalPathReport) string {
	if rep == nil || len(rep.Bottlenecks) == 0 {
		return "<no critical path>"
	}
	return fmt.Sprintf("critical=%.4fms ops=%d top=%s", rep.TotalMs, rep.Events, rep.Bottlenecks[0].OpID)
}
