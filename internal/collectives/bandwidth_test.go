package collectives

import (
	"testing"
)

func TestAlgBWAndBusBWFormulas(t *testing.T) {
	bytes := float64(1 << 20)
	timeNs := 512.0
	factor := 1.75
	requireNear(t, "AlgBW", AlgBWGBs(bytes, timeNs), bytes/timeNs, 1e-9)
	requireNear(t, "BusBW", BusBWGBs(bytes, timeNs, factor), bytes/timeNs*factor, 1e-9)
	if AlgBWGBs(bytes, 0) != 0 || BusBWGBs(bytes, -1, factor) != 0 {
		t.Fatal("non-positive time should yield zero bandwidth")
	}
	if RingBusFactor(OpAllReduce, 8) != 1.75 || RingBusFactor(OpAllGather, 8) != 0.875 {
		t.Fatal("unexpected ring bus factors")
	}
	if PATBusFactor(OpAllReduce, 8) != RingBusFactor(OpAllReduce, 8) {
		t.Fatal("PAT traffic factor should equal ring traffic factor")
	}
	if TreeBusFactor(OpAllReduce, 8) != 3 || NVLSBusFactor(OpAllReduce, 8) != 1 {
		t.Fatal("unexpected tree/NVLS bus factors")
	}
	if HierarchicalNVLSBusFactor(OpAllReduce, 2) != 3 {
		t.Fatal("unexpected hierarchical NVLS bus factor")
	}
}

func TestAnalyticalRingTreePATCurves(t *testing.T) {
	bytes := float64(1 << 16)
	linkBW := 400.0
	alpha := 1000.0
	ringFactor := 2.0 * 7 / 8
	ringRounds := 14
	ringTime := float64(ringRounds)*alpha + bytes*ringFactor/linkBW
	ring := ComputeAnalyticalBandwidth("ring-allreduce", OpAllReduce, 8, bytes, ringTime, linkBW, alpha)
	requireNear(t, "ring theoretical time", ring.TheoreticalTimeNs, ringTime, 1e-9)
	requireNear(t, "ring analytical AlgBW", ring.AlgBWGBs, bytes/ringTime, 1e-9)
	requireNear(t, "ring analytical BusBW", ring.BusBWGBs, bytes/ringTime*ringFactor, 1e-9)
	requireNear(t, "ring utilization", ring.Utilization, ring.BusBWGBs/linkBW, 1e-9)

	patRounds := 6
	patTime := float64(patRounds)*alpha + bytes*ringFactor/linkBW
	pat := ComputeAnalyticalBandwidth("pat-allreduce", OpAllReduce, 8, bytes, patTime, linkBW, alpha)
	if pat.TheoreticalTimeNs >= ring.TheoreticalTimeNs {
		t.Fatalf("PAT did not reduce logarithmic latency: pat=%v ring=%v", pat.TheoreticalTimeNs, ring.TheoreticalTimeNs)
	}
	requireNear(t, "PAT bus factor", pat.BusFactor, ringFactor, 1e-9)
	requireNear(t, "PAT theoretical BusBW", pat.TheoreticalBusBWGBs, bytes/patTime*ringFactor, 1e-9)

	treeFactor := 3.0
	treeTime := 6*alpha + bytes*treeFactor/linkBW
	tree := ComputeAnalyticalBandwidth("double-binary-tree", OpAllReduce, 8, bytes, treeTime, linkBW, alpha)
	requireNear(t, "tree bus factor", tree.BusFactor, treeFactor, 1e-9)
	requireNear(t, "tree theoretical time", tree.TheoreticalTimeNs, treeTime, 1e-9)

	ag := ComputeAnalyticalBandwidth("ring-allgather", OpAllGather, 8, bytes, 7000+bytes*(7.0/8)/linkBW, linkBW, alpha)
	requireNear(t, "AllGather bus factor", ag.BusFactor, 7.0/8, 1e-9)
	if AnalyticalRounds("nvls", OpAllReduce, 8) != 2 {
		t.Fatal("NVLS should complete in two switch stages")
	}
}

func TestPlanBandwidthVsAnalyticalCurves(t *testing.T) {
	topo := smallTestTopology(8)
	bytes := float64(1 << 16)
	op := collectiveOp(OpAllReduce, 8, bytes)
	makePlan := func(p *AlgoPlan, err error) *AlgoPlan {
		t.Helper()
		if err != nil {
			t.Fatalf("plan construction: %v", err)
		}
		requireValidPlan(t, p)
		return p
	}
	linkBW := 400.0
	cases := []struct {
		name       string
		plan       *AlgoPlan
		wantEff    float64
		wantTheory float64
	}{
		{"ring", makePlan(PlanRingAllReduce(op, topo)), 1.75, 1.75},
		{"pat", makePlan(PlanPATAllReduce(op, topo)), 1.75, 1.75},
		{"nvls", makePlan(PlanNVLSAllReduce(op, topo)), 1.0, 1.0},
	}
	for _, tc := range cases {
		analyticalTime := AnalyticalTimeNs(tc.plan.Algorithm, OpAllReduce, 8, bytes, linkBW, 1000)
		rep := ComputeBandwidth(tc.plan, analyticalTime, linkBW)
		requireNear(t, tc.name+" effective bus factor", rep.EffectiveBusFactor, tc.wantEff, 1e-9)
		requireNear(t, tc.name+" theoretical bus factor", rep.BusFactor, tc.wantTheory, 1e-9)
		requireNear(t, tc.name+" theoretical time", rep.TheoreticalTimeNs, analyticalTime, 1e-9)
		requireNear(t, tc.name+" BusBW", rep.BusBWGBs, rep.AlgBWGBs*tc.wantTheory, 1e-9)
		if BandwidthSummary(rep) == "" {
			t.Fatalf("%s empty summary", tc.name)
		}
	}
	treePlan := makePlan(PlanDoubleBinaryTreeAllReduce(op, topo))
	treeTime := AnalyticalTimeNs("double-binary-tree", OpAllReduce, 8, bytes, linkBW, 1000)
	treeRep := ComputeBandwidth(treePlan, treeTime, linkBW)
	if treeRep.EffectiveBusFactor > treeRep.BusFactor+1e-9 {
		t.Fatalf("DBT effective factor %v exceeds analytical tree bound %v", treeRep.EffectiveBusFactor, treeRep.BusFactor)
	}
	hier := makePlan(PlanHierarchicalNVLSAllReduce(collectiveOp(OpAllReduce, 8, bytes), smallMultiRackTopology(2, 4)))
	hierRep := ComputeBandwidth(hier, 20000, linkBW)
	requireNear(t, "hierarchical NVLS theoretical factor", hierRep.BusFactor, 3.0, 1e-9)
	requireNear(t, "hierarchical NVLS effective factor", hierRep.EffectiveBusFactor, 3.0, 1e-9)
}

func mustPlan(t *testing.T, plan *AlgoPlan, err error) *AlgoPlan {
	t.Helper()
	if err != nil {
		t.Fatalf("plan construction: %v", err)
	}
	requireValidPlan(t, plan)
	return plan
}
