package collectives

import (
	"testing"
)

func TestPairwiseAllToAll(t *testing.T) {
	topo := smallTestTopology(6)
	bytes := 6000.0
	plan, err := PlanPairwiseAllToAll(collectiveOp(OpAllToAll, 6, bytes), topo)
	if err != nil {
		t.Fatalf("PlanPairwiseAllToAll: %v", err)
	}
	requireValidPlan(t, plan)
	if plan.TotalRounds() != 5 || plan.TransferCount() != 30 {
		t.Fatalf("rounds=%d transfers=%d, want 5 and 30", plan.TotalRounds(), plan.TransferCount())
	}
	seen := map[[2]int]int{}
	for _, round := range plan.Rounds {
		for _, f := range round.Transfers {
			seen[[2]int{f.SrcRank, f.DstRank}]++
			requireNear(t, "pairwise chunk", f.Bytes, bytes/6, 1e-9)
		}
	}
	if len(seen) != 30 {
		t.Fatalf("covered %d ordered pairs, want 30", len(seen))
	}
	for pair, count := range seen {
		if count != 1 || pair[0] == pair[1] {
			t.Fatalf("unexpected pair %v count=%d", pair, count)
		}
	}
	want := 5.0 / 6 * bytes
	for r := 0; r < 6; r++ {
		requireNear(t, "pairwise sent", plan.SentBy(r), want, 1e-9)
		requireNear(t, "pairwise recv", plan.RecvBy(r), want, 1e-9)
	}
}

func TestHierarchicalAllToAll(t *testing.T) {
	topo := smallMultiRackTopology(2, 4)
	bytes := 8000.0
	op := collectiveOp(OpAllToAll, 8, bytes)
	flat, err := PlanPairwiseAllToAll(op, topo)
	if err != nil {
		t.Fatalf("flat AllToAll: %v", err)
	}
	hier, err := PlanHierarchicalAllToAll(op, topo)
	if err != nil {
		t.Fatalf("PlanHierarchicalAllToAll: %v", err)
	}
	requireValidPlan(t, flat)
	requireValidPlan(t, hier)
	if hier.Metadata["groups"] != "2" {
		t.Fatalf("unexpected group metadata: %v", hier.Metadata)
	}
	wantPhases := []string{PhaseIntraGather, PhaseInterExchange, PhaseIntraScatter}
	if len(hier.Phases) != len(wantPhases) {
		t.Fatalf("hierarchical phases = %v, want %v", hier.Phases, wantPhases)
	}
	for i, want := range wantPhases {
		if hier.Phases[i] != want {
			t.Fatalf("phase %d = %q, want %q", i, hier.Phases[i], want)
		}
	}
	interFlows := 0
	for _, f := range hier.Rounds[1].Transfers {
		if f.SrcRank != 0 && f.SrcRank != 4 {
			t.Fatalf("inter exchange sourced from non-leader %d", f.SrcRank)
		}
		if f.DstRank != 0 && f.DstRank != 4 {
			t.Fatalf("inter exchange targeted non-leader %d", f.DstRank)
		}
		requireNear(t, "inter bundle", f.Bytes, 4*4*bytes/8, 1e-9)
		interFlows++
	}
	if interFlows != 2 {
		t.Fatalf("inter flows = %d, want 2", interFlows)
	}
	if flat.TransferCount() <= hier.TransferCount() {
		t.Fatalf("hierarchical AllToAll did not reduce transfer count: flat=%d hier=%d", flat.TransferCount(), hier.TransferCount())
	}
	for _, round := range hier.Rounds {
		for _, f := range round.Transfers {
			if round.Phase == PhaseIntraGather || round.Phase == PhaseIntraScatter {
				requireNear(t, "local non-self volume", f.Bytes, 7.0/8*bytes, 1e-9)
			}
		}
	}
}

func TestZipfAndDirichletMoEDemand(t *testing.T) {
	zipf, err := ZipfDemandMatrix(8, 80000, 1.2)
	if err != nil {
		t.Fatalf("ZipfDemandMatrix: %v", err)
	}
	if err := zipf.Validate(); err != nil {
		t.Fatalf("Zipf invalid: %v", err)
	}
	requireNear(t, "zipf total", zipf.Total(), 80000, 1e-9)
	if zipf.ColumnSkew() < 2 || zipf.HotDestinations()[0] != 0 {
		t.Fatalf("zipf did not create hot rank 0: skew=%v hot=%v", zipf.ColumnSkew(), zipf.HotDestinations())
	}
	rows := zipf.RowSums()
	for _, r := range rows {
		requireNear(t, "zipf uniform row", r, 10000, 1e-9)
	}
	dirA, err := DirichletDemandMatrix(8, 80000, 0.25, 42)
	if err != nil {
		t.Fatalf("DirichletDemandMatrix: %v", err)
	}
	dirB, err := DirichletDemandMatrix(8, 80000, 0.25, 42)
	if err != nil {
		t.Fatalf("DirichletDemandMatrix repeat: %v", err)
	}
	dirC, err := DirichletDemandMatrix(8, 80000, 0.25, 43)
	if err != nil {
		t.Fatalf("DirichletDemandMatrix other seed: %v", err)
	}
	if err := dirA.Validate(); err != nil {
		t.Fatalf("Dirichlet invalid: %v", err)
	}
	requireNear(t, "dirichlet total", dirA.Total(), 80000, 1e-9)
	for i := range dirA.Values {
		for j := range dirA.Values[i] {
			if dirA.At(i, j) != dirB.At(i, j) {
				t.Fatalf("dirichlet RNG not deterministic at (%d,%d)", i, j)
			}
		}
	}
	if dirA.At(0, 0) == dirC.At(0, 0) && dirA.At(0, 1) == dirC.At(0, 1) {
		t.Fatal("different Dirichlet seeds produced identical rows")
	}
	clone := dirA.Clone()
	clone.ScaleInPlace(2)
	requireNear(t, "scaled total", clone.Total(), 160000, 1e-9)
	requireNear(t, "original total", dirA.Total(), 80000, 1e-9)
}

func TestSkewedMoEDemandAllToAllPlan(t *testing.T) {
	topo := smallTestTopology(8)
	demand, err := ZipfDemandMatrix(8, 80000, 1.5)
	if err != nil {
		t.Fatalf("Zipf: %v", err)
	}
	opts := PlanOptions{Demand: demand, DemandScale: 8}
	plan, err := PlanPairwiseAllToAll(collectiveOp(OpAllToAll, 8, 1), topo, opts)
	if err != nil {
		t.Fatalf("AllToAll with demand: %v", err)
	}
	requireValidPlan(t, plan)
	offDiag := 0.0
	for i := 0; i < 8; i++ {
		for j := 0; j < 8; j++ {
			if i != j {
				offDiag += demand.At(i, j) * 8
			}
		}
	}
	requireNear(t, "demand plan total", plan.TotalBytes, offDiag, 1e-9)
	requireNear(t, "demand op bytes", plan.Op.Bytes, offDiag, 1e-9)
	hotRecv, coldRecv := 0.0, 0.0
	for _, round := range plan.Rounds {
		for _, f := range round.Transfers {
			want := demand.At(f.SrcRank, f.DstRank) * 8
			requireNear(t, "scaled pair demand", f.Bytes, want, 1e-9)
			if f.DstRank == 0 {
				hotRecv += f.Bytes
			}
			if f.DstRank == 7 {
				coldRecv += f.Bytes
			}
		}
	}
	if hotRecv <= coldRecv*2 {
		t.Fatalf("hot expert did not dominate: hot=%v cold=%v", hotRecv, coldRecv)
	}
	bad := demand.Clone()
	bad.Cols = 7
	if _, err := PlanPairwiseAllToAll(collectiveOp(OpAllToAll, 8, 1), topo, PlanOptions{Demand: bad}); err == nil {
		t.Fatal("expected invalid demand shape error")
	}
	if _, err := ZipfDemandMatrix(4, 100, -1); err == nil {
		t.Fatal("expected negative zipf exponent error")
	}
	if _, err := DirichletDemandMatrix(4, 100, 0, 1); err == nil {
		t.Fatal("expected zero alpha error")
	}
}
