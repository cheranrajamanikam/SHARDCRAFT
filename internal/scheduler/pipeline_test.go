package scheduler

import "testing"

func TestPipelineSchedule1F1BAndDualPipe(t *testing.T) {
	base := PipelineConfig{Stages: 4, Microbatches: 8, Schedule: "1f1b", FwdMs: 2, BwdMs: 2, CommMs: 0.5}
	oneF1B, err := BuildPipelineSchedule(base)
	if err != nil {
		t.Fatalf("1F1B: %v", err)
	}
	dualCfg := base
	dualCfg.Schedule = "dualpipe"
	dual, err := BuildPipelineSchedule(dualCfg)
	if err != nil {
		t.Fatalf("DualPipe: %v", err)
	}
	for _, pipe := range []*PipelineSchedule{oneF1B, dual} {
		fwdCount, bwdCount := map[int]int{}, map[int]int{}
		fwdEnd := map[string]float64{}
		bwdEnd := map[string]float64{}
		for _, op := range pipe.Ops {
			if op.Bubble || op.Phase == "comm_forward" || op.Phase == "comm_backward" {
				continue
			}
			key := itoaSch(op.Stage) + ":" + itoaSch(op.Microbatch)
			switch op.Phase {
			case "forward":
				fwdCount[op.Stage]++
				fwdEnd[key] = op.EndMs
			case "backward":
				bwdCount[op.Stage]++
				bwdEnd[key] = op.EndMs
			}
		}
		for s := 0; s < pipe.Config.Stages; s++ {
			if fwdCount[s] != pipe.Config.Microbatches || bwdCount[s] != pipe.Config.Microbatches {
				t.Fatalf("stage %d counts fwd=%d bwd=%d", s, fwdCount[s], bwdCount[s])
			}
		}
		for s := 0; s+1 < pipe.Config.Stages; s++ {
			for m := 0; m < pipe.Config.Microbatches; m++ {
				key := itoaSch(s) + ":" + itoaSch(m)
				next := itoaSch(s+1) + ":" + itoaSch(m)
				if fwdEnd[next] < fwdEnd[key]-1e-9 {
					t.Fatalf("forward dependency violated stage %d->%d mb %d", s, s+1, m)
				}
				if bwdEnd[key] < bwdEnd[next]-1e-9 {
					t.Fatalf("backward dependency violated stage %d->%d mb %d", s, s+1, m)
				}
			}
		}
		if pipe.BubblePct < 0 || pipe.BubblePct >= 50 {
			t.Fatalf("unexpected bubble percentage %.2f%%", pipe.BubblePct)
		}
		if pipe.PeakActiveStages < 2 {
			t.Fatalf("pipeline did not overlap stages: peak=%d", pipe.PeakActiveStages)
		}
	}
	if dual.BubblePct > oneF1B.BubblePct+1e-9 {
		t.Fatalf("DualPipe bubble %.2f%% should not exceed 1F1B %.2f%%", dual.BubblePct, oneF1B.BubblePct)
	}
	if dual.MakespanMs > oneF1B.MakespanMs+1e-9 {
		t.Fatalf("DualPipe makespan %.4f should not exceed 1F1B %.4f", dual.MakespanMs, oneF1B.MakespanMs)
	}
}

func TestMFUCalculationAccuracyAndOverlap(t *testing.T) {
	g := testIRGraph()
	hw := DefaultHardware()
	roof := RooflineGraph(g, hw)
	comm := []CommActivity{
		{ID: "ag", Name: "allgather-1", Kind: "all_gather", AfterOp: "matmul", Bytes: 1 << 20, Rank: 0},
		{ID: "rs", Name: "reducescatter-backward", Kind: "reduce_scatter", AfterOp: "act", Bytes: 1 << 20, Rank: 0},
	}
	seq, err := ScheduleDAG(g, hw, comm, DAGSchedulerOptions{AllowAsyncOverlap: false})
	if err != nil {
		t.Fatalf("sequential DAG: %v", err)
	}
	async, err := ScheduleDAG(g, hw, comm, DAGSchedulerOptions{AllowAsyncOverlap: true})
	if err != nil {
		t.Fatalf("async DAG: %v", err)
	}
	rep := ApplyAsyncOverlap(async, g, OverlapOptions{})
	if rep.SavedMs <= 0 || async.ExposedCommMs >= seq.ExposedCommMs {
		t.Fatalf("async overlap did not reduce exposed comm: seq=%.6f async=%.6f saved=%.6f",
			seq.ExposedCommMs, async.ExposedCommMs, rep.SavedMs)
	}
	if rep.Prefetched < 1 || rep.BackwardOverlapped < 1 {
		t.Fatalf("expected prefetch and backward overlap: %+v", rep)
	}
	metrics := ComputeStepMetrics(hw, g, async, nil)
	assertNearSch(t, "total flops", metrics.TotalFlops, roof.TotalFlops, 1e-9)
	assertNearSch(t, "effective TFLOPS", metrics.EffectiveTFLOPS, roof.TotalFlops/(metrics.TotalMs*1e9), 1e-9)
	assertNearSch(t, "MFU", metrics.MFU, metrics.EffectiveTFLOPS/hw.BF16TFLOPS, 1e-9)
	if metrics.MFU < 0 || metrics.MFU > 1 || metrics.HFU < 0 || metrics.HFU > 1 {
		t.Fatalf("invalid MFU/HFU: %+v", metrics)
	}
	if metrics.ExposedCommMs < 0 || metrics.OverlapMs < 0 || metrics.TotalMs < async.MakespanMs-1e-9 {
		t.Fatalf("invalid step metrics: %s", MetricsSummary(metrics))
	}
	pipe, err := BuildPipelineSchedule(PipelineConfig{Stages: 2, Microbatches: 4, FwdMs: 1, BwdMs: 1, CommMs: 0.2})
	if err != nil {
		t.Fatalf("pipeline: %v", err)
	}
	piped := ComputeStepMetrics(hw, g, async, pipe)
	assertNearSch(t, "pipelined flops", piped.TotalFlops, roof.TotalFlops*4, 1e-9)
	assertNearSch(t, "pipeline bubble pct", piped.PipelineBubblePct, pipe.BubblePct, 1e-9)
	if piped.TotalMs < pipe.MakespanMs-1e-9 {
		t.Fatal("step time shorter than pipeline makespan")
	}
	if _, err := BuildPipelineSchedule(PipelineConfig{Stages: 0, Microbatches: 2}); err == nil {
		t.Fatal("expected zero-stage error")
	}
	if _, err := BuildPipelineSchedule(PipelineConfig{Stages: 2, Microbatches: 2, Schedule: "unknown"}); err == nil {
		t.Fatal("expected unknown schedule error")
	}
}
