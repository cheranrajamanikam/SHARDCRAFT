package scheduler

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func TestCriticalPathTopFiveBottlenecks(t *testing.T) {
	g := testIRGraph()
	hw := DefaultHardware()
	comm := make([]CommActivity, 0, 8)
	for i := 0; i < 8; i++ {
		comm = append(comm, CommActivity{
			ID: "c" + itoaSch(i), Name: "allgather-" + itoaSch(i),
			Kind: collectives.OpAllGather, AfterOp: "matmul",
			Bytes: float64(1<<20) * float64(i+1),
		})
	}
	dag, err := ScheduleDAG(g, hw, comm, DAGSchedulerOptions{AllowAsyncOverlap: true})
	if err != nil {
		t.Fatalf("ScheduleDAG: %v", err)
	}
	rep := AnalyzeCriticalPath(dag, g)
	if rep.Events != len(dag.Events) || len(rep.Path) == 0 || rep.TotalMs <= 0 {
		t.Fatalf("invalid critical path: %+v", rep)
	}
	if len(rep.Bottlenecks) != 5 {
		t.Fatalf("expected top 5 bottlenecks, got %d", len(rep.Bottlenecks))
	}
	anyCritical := false
	for i, b := range rep.Bottlenecks {
		if b.SlackMs < 0 || b.DurationMs < 0 {
			t.Fatalf("invalid bottleneck %+v", b)
		}
		if b.Critical {
			anyCritical = true
		}
		if i > 0 && rep.Bottlenecks[i-1].Critical && !b.Critical {
			t.Fatal("bottlenecks not sorted with critical first")
		}
	}
	if !anyCritical || FormatCriticalPath(rep) == "" {
		t.Fatal("critical path has no critical bottleneck")
	}
}

func TestWhatIfSweepAxesAndAlgorithms(t *testing.T) {
	g := testIRGraph()
	hw := DefaultHardware()
	comm := []CommActivity{
		{ID: "ag", Name: "allgather", Kind: collectives.OpAllGather, AfterOp: "matmul", Bytes: 1 << 22},
	}
	baseDAG, err := ScheduleDAG(g, hw, comm, DAGSchedulerOptions{AllowAsyncOverlap: true})
	if err != nil {
		t.Fatalf("base DAG: %v", err)
	}
	baseMetrics := ComputeStepMetrics(hw, g, baseDAG, nil)
	scenarios := []WhatIfScenario{
		{Name: "nvls", Mesh: g.Mesh, Algorithm: "nvls"},
		{Name: "pat", Mesh: g.Mesh, Algorithm: "pat-allreduce"},
		{Name: "more-tensor-parallel", Mesh: ir.DeviceMesh{
			Name: "tp8", Axes: []ir.MeshAxis{{Name: "data", Size: 2}, {Name: "tensor", Size: 8}},
		}, CollCommFactor: 0.8},
	}
	rep := RunWhatIfSweep(g, hw, baseDAG, baseMetrics, scenarios)
	if len(rep.Scenarios) != len(scenarios) {
		t.Fatalf("scenarios = %d, want %d", len(rep.Scenarios), len(scenarios))
	}
	if rep.Baseline.EstimatedStepMs != baseMetrics.TotalMs || rep.Best.EstimatedStepMs > rep.Baseline.EstimatedStepMs+1e-9 {
		t.Fatalf("unexpected sweep baseline/best: %+v", rep)
	}
	ranked := RankWhatIfScenarios(rep)
	if len(ranked) != len(scenarios) {
		t.Fatal("RankWhatIfScenarios length mismatch")
	}
	for i := 1; i < len(ranked); i++ {
		if ranked[i].EstimatedStepMs < ranked[i-1].EstimatedStepMs-1e-9 {
			t.Fatal("RankWhatIfScenarios not sorted ascending")
		}
	}
	for _, sc := range rep.Scenarios {
		if absSch(sc.DeltaStepMs) > 1e9 {
			t.Fatalf("unexpected delta for %s: %v", sc.Name, sc.DeltaStepMs)
		}
	}
}
