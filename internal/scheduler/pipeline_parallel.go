package scheduler

import (
	"fmt"
	"math"
	"sort"
)

// PipelineConfig defines the stage/microbatch geometry and per-stage timing.
type PipelineConfig struct {
	Stages       int
	Microbatches int
	Schedule     string // "1f1b" or "dualpipe"
	FwdMs        float64
	BwdMs        float64
	CommMs       float64
}

// PipelineOp is one timed stage action in a pipeline schedule.
type PipelineOp struct {
	Stage      int     `json:"stage"`
	Microbatch int     `json:"microbatch"`
	Phase      string  `json:"phase"`
	StartMs    float64 `json:"start_ms"`
	EndMs      float64 `json:"end_ms"`
	DurationMs float64 `json:"duration_ms"`
	Bubble     bool    `json:"bubble,omitempty"`
	Rank       int     `json:"rank"`
}

// PipelineSchedule is the complete stage-by-stage microbatch timeline.
type PipelineSchedule struct {
	Config           PipelineConfig `json:"config"`
	Ops              []PipelineOp   `json:"ops"`
	MakespanMs       float64        `json:"makespan_ms"`
	BubbleMs         float64        `json:"bubble_ms"`
	BubblePct        float64        `json:"bubble_pct"`
	PeakActiveStages int            `json:"peak_active_stages"`
}

func canonicalPipelineSchedule(s string) (string, error) {
	switch s {
	case "", "1f1b", "1F1B":
		return "1f1b", nil
	case "dualpipe", "dual-pipe", "dual_pipe":
		return "dualpipe", nil
	default:
		return "", fmt.Errorf("unknown pipeline schedule %q (use 1f1b or dualpipe)", s)
	}
}

// BuildPipelineSchedule constructs a deterministic 1F1B or DualPipe schedule.
func BuildPipelineSchedule(cfg PipelineConfig) (*PipelineSchedule, error) {
	if cfg.Stages <= 0 || cfg.Microbatches <= 0 {
		return nil, fmt.Errorf("pipeline requires positive stages and microbatches, got %dx%d", cfg.Stages, cfg.Microbatches)
	}
	if cfg.FwdMs < 0 || cfg.BwdMs < 0 || cfg.CommMs < 0 {
		return nil, fmt.Errorf("pipeline durations must be non-negative")
	}
	mode, err := canonicalPipelineSchedule(cfg.Schedule)
	if err != nil {
		return nil, err
	}
	cfg.Schedule = mode
	S, M := cfg.Stages, cfg.Microbatches
	fwdDone := make([][]float64, S)
	bwdDone := make([][]float64, S)
	for s := 0; s < S; s++ {
		fwdDone[s] = make([]float64, M)
		bwdDone[s] = make([]float64, M)
		for m := 0; m < M; m++ {
			fwdDone[s][m] = -1
			bwdDone[s][m] = -1
		}
	}
	stageTime := make([]float64, S)
	nextFwd := make([]int, S)
	fwdCount := make([]int, S)
	pendingBwd := make([][]int, S)
	for s := 0; s < S; s++ {
		pendingBwd[s] = []int{}
	}
	sched := &PipelineSchedule{Config: cfg, Ops: []PipelineOp{}}
	totalOps := 2 * S * M
	doneOps := 0
	overlap := 0.0
	if mode == "dualpipe" {
		overlap = math.Min(cfg.CommMs, cfg.FwdMs*0.5)
	}
	for doneOps < totalOps {
		best := pipelineCandidate{readyAt: math.Inf(1), prefer: 1 << 30}
		found := false
		for s := 0; s < S; s++ {
			// Forward candidate for the next unconsumed microbatch.
			if nextFwd[s] < M {
				m := nextFwd[s]
				if s > 0 && fwdDone[s-1][m] < 0 {
					continue
				}
				ready := stageTime[s]
				if s > 0 {
					depsReady := fwdDone[s-1][m] - overlap
					if depsReady > ready {
						ready = depsReady
					}
				}
				warmup := fwdCount[s] < S-s
				prefer := 1
				if mode == "1f1b" && warmup {
					prefer = 0
				}
				if mode == "dualpipe" && warmup {
					prefer = 0
				}
				if betterCandidate(best, pipelineCandidate{stage: s, mb: m, phase: "forward", readyAt: ready, duration: cfg.FwdMs, prefer: prefer}) {
					best = pipelineCandidate{stage: s, mb: m, phase: "forward", readyAt: ready, duration: cfg.FwdMs, prefer: prefer}
					found = true
				}
			}
			// Backward candidate for any completed forward awaiting backward.
			for _, m := range pendingBwd[s] {
				if bwdDone[s][m] >= 0 || (s+1 < S && bwdDone[s+1][m] < 0) {
					continue
				}
				ready := stageTime[s]
				if fwdDone[s][m] > ready {
					ready = fwdDone[s][m]
				}
				if s+1 < S {
					depsReady := bwdDone[s+1][m] - overlap
					if depsReady > ready {
						ready = depsReady
					}
				}
				prefer := 0
				if mode == "1f1b" && fwdCount[s] < S-s {
					prefer = 1
				}
				if betterCandidate(best, pipelineCandidate{stage: s, mb: m, phase: "backward", readyAt: ready, duration: cfg.BwdMs, prefer: prefer}) {
					best = pipelineCandidate{stage: s, mb: m, phase: "backward", readyAt: ready, duration: cfg.BwdMs, prefer: prefer}
					found = true
				}
			}
		}
		if !found {
			return nil, fmt.Errorf("pipeline schedule stalled with %d/%d ops complete", doneOps, totalOps)
		}
		s := best.stage
		if best.readyAt > stageTime[s]+1e-12 {
			sched.Ops = append(sched.Ops, PipelineOp{
				Stage: s, Microbatch: -1, Phase: "bubble",
				StartMs: stageTime[s], EndMs: best.readyAt,
				DurationMs: best.readyAt - stageTime[s], Bubble: true, Rank: s,
			})
			sched.BubbleMs += best.readyAt - stageTime[s]
		}
		start := best.readyAt
		end := start + best.duration
		stageTime[s] = end
		sched.Ops = append(sched.Ops, PipelineOp{
			Stage: s, Microbatch: best.mb, Phase: best.phase,
			StartMs: start, EndMs: end, DurationMs: best.duration, Rank: s,
		})
		if best.phase == "forward" {
			fwdDone[s][best.mb] = end
			nextFwd[s]++
			fwdCount[s]++
			pendingBwd[s] = append(pendingBwd[s], best.mb)
		} else {
			bwdDone[s][best.mb] = end
		}
		doneOps++
		if cfg.CommMs > 0 && best.phase == "forward" && s+1 < S {
			cs := start
			ce := cs + cfg.CommMs
			sched.Ops = append(sched.Ops, PipelineOp{
				Stage: s, Microbatch: best.mb, Phase: "comm_forward",
				StartMs: cs, EndMs: ce, DurationMs: cfg.CommMs, Rank: s,
			})
		}
	}
	for _, ev := range sched.Ops {
		if ev.EndMs > sched.MakespanMs {
			sched.MakespanMs = ev.EndMs
		}
	}
	// Peak active stages at any instant (ignoring bubbles and comm lanes).
	points := make([]float64, 0, len(sched.Ops)*2)
	for _, ev := range sched.Ops {
		if ev.Bubble || ev.Phase == "comm_forward" {
			continue
		}
		points = append(points, ev.StartMs, ev.EndMs)
	}
	sort.Float64s(points)
	for i := 0; i+1 < len(points); i++ {
		t := (points[i] + points[i+1]) / 2
		active := 0
		for _, ev := range sched.Ops {
			if ev.Bubble || ev.Phase == "comm_forward" {
				continue
			}
			if ev.StartMs <= t && t < ev.EndMs {
				active++
			}
		}
		if active > sched.PeakActiveStages {
			sched.PeakActiveStages = active
		}
	}
	if sched.MakespanMs > 0 {
		sched.BubblePct = 100 * sched.BubbleMs / (sched.MakespanMs * float64(S))
	}
	return sched, nil
}

type pipelineCandidate struct {
	stage    int
	mb       int
	phase    string
	readyAt  float64
	duration float64
	prefer   int
}

func betterCandidate(best, cur pipelineCandidate) bool {
	if cur.readyAt < best.readyAt-1e-9 {
		return true
	}
	if math.Abs(cur.readyAt-best.readyAt) <= 1e-9 {
		if cur.prefer != best.prefer {
			return cur.prefer < best.prefer
		}
		if cur.phase != best.phase {
			return cur.phase < best.phase
		}
		if cur.stage != best.stage {
			return cur.stage < best.stage
		}
		return cur.mb < best.mb
	}
	return false
}

// PipelineBubblePct computes idle stage-time percentage from a schedule.
func PipelineBubblePct(s *PipelineSchedule) float64 {
	if s == nil || s.MakespanMs <= 0 || s.Config.Stages <= 0 {
		return 0
	}
	return 100 * s.BubbleMs / (s.MakespanMs * float64(s.Config.Stages))
}
