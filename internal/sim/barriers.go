package sim

import (
	"fmt"
	"sort"
)

// BarrierBubble is one rank's exposed stall at a collective barrier.
type BarrierBubble struct {
	Round        int     `json:"round"`
	Rank         int     `json:"rank"`
	StallNs      float64 `json:"stall_ns"`
	CauseRank    int     `json:"cause_rank,omitempty"`
	Cause        string  `json:"cause,omitempty"`
	Cascaded     bool    `json:"cascaded"`
	CumulativeNs float64 `json:"cumulative_ns"`
}

// BarrierReport summarizes propagated barrier bubbles and downstream stalls.
type BarrierReport struct {
	Bubbles             []BarrierBubble `json:"bubbles"`
	TotalBubbleNs       float64         `json:"total_bubble_ns"`
	TotalRankTimeLostNs float64         `json:"total_rank_time_lost_ns"`
	PerRankBubbleNs     map[int]float64 `json:"per_rank_bubble_ns"`
	CriticalRank        int             `json:"critical_rank"`
	MaxStallNs          float64         `json:"max_stall_ns"`
}

// PropagateBarrierBubbles derives per-rank barrier stalls from a simulation
// result and propagates cause attribution across rounds. A rank that caused
// or absorbed a bubble in round r marks downstream rank stalls in r+1 as
// cascaded.
func PropagateBarrierBubbles(result *SimulationResult, chaos *ChaosInjector) *BarrierReport {
	rep := &BarrierReport{Bubbles: []BarrierBubble{}, PerRankBubbleNs: map[int]float64{}}
	if result == nil {
		return rep
	}
	for _, r := range result.Ranks {
		rep.PerRankBubbleNs[r] = 0
	}
	cumulative := map[int]float64{}
	prevStalled := map[int]bool{}
	for _, rt := range result.Rounds {
		// The slowest rank (minimum barrier stall) sets the barrier time.
		cause := -1
		minStall := 1e300
		for rank, stall := range rt.StallByRank {
			if stall < minStall-1e-6 {
				minStall = stall
				cause = rank
			}
		}
		causeLabel := "straggler"
		if chaos != nil {
			for _, f := range chaos.Faults {
				if (f.Rank == cause || f.Target == fmt.Sprint("rank:", cause)) && f.IsActive(rt.StartNs) {
					causeLabel = string(f.Kind)
					break
				}
			}
		}
		roundMax := 0.0
		for _, stall := range rt.StallByRank {
			if stall > roundMax {
				roundMax = stall
			}
		}
		if roundMax > rep.MaxStallNs {
			rep.MaxStallNs = roundMax
		}
		rep.TotalBubbleNs += roundMax
		ranks := make([]int, 0, len(rt.StallByRank))
		for rank := range rt.StallByRank {
			ranks = append(ranks, rank)
		}
		sort.Ints(ranks)
		for _, rank := range ranks {
			stall := rt.StallByRank[rank]
			if stall <= 1e-9 {
				continue
			}
			cumulative[rank] += stall
			rep.PerRankBubbleNs[rank] += stall
			rep.TotalRankTimeLostNs += stall
			rep.Bubbles = append(rep.Bubbles, BarrierBubble{
				Round:        rt.Index,
				Rank:         rank,
				StallNs:      stall,
				CauseRank:    cause,
				Cause:        causeLabel,
				Cascaded:     prevStalled[rank] || prevStalled[cause],
				CumulativeNs: cumulative[rank],
			})
		}
		nextStalled := map[int]bool{}
		for rank, stall := range rt.StallByRank {
			if stall > 1e-9 {
				nextStalled[rank] = true
			}
		}
		prevStalled = nextStalled
	}
	maxBubble := -1.0
	for rank, total := range rep.PerRankBubbleNs {
		if total > maxBubble {
			maxBubble = total
			rep.CriticalRank = rank
		}
	}
	result.Barrier = rep
	return rep
}

// FormatBarrierReport returns a compact barrier-bubble summary.
func FormatBarrierReport(rep *BarrierReport) string {
	if rep == nil {
		return "<nil barrier report>"
	}
	return fmt.Sprintf("bubbles=%d exposed=%.0fns rank_time_lost=%.0fns max=%.0fns critical_rank=%d",
		len(rep.Bubbles), rep.TotalBubbleNs, rep.TotalRankTimeLostNs, rep.MaxStallNs, rep.CriticalRank)
}
