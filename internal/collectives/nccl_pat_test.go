package collectives

import (
	"testing"
)

func TestPATLogarithmicStepCount(t *testing.T) {
	bytes := float64(1 << 16)
	for _, ranks := range []int{4, 8, 16} {
		topo := smallTestTopology(ranks)
		L := 0
		for (1 << L) < ranks {
			L++
		}
		ag, err := PlanPATAllGather(collectiveOp(OpAllGather, ranks, bytes), topo)
		if err != nil {
			t.Fatalf("PAT AllGather ranks=%d: %v", ranks, err)
		}
		requireValidPlan(t, ag)
		if ag.TotalRounds() != L || ag.TransferCount() != L*ranks {
			t.Fatalf("PAT AllGather ranks=%d rounds=%d transfers=%d, want %d/%d", ranks, ag.TotalRounds(), ag.TransferCount(), L, L*ranks)
		}
		rs, err := PlanPATReduceScatter(collectiveOp(OpReduceScatter, ranks, bytes), topo)
		if err != nil {
			t.Fatalf("PAT ReduceScatter ranks=%d: %v", ranks, err)
		}
		requireValidPlan(t, rs)
		if rs.TotalRounds() != L || rs.TransferCount() != L*ranks {
			t.Fatalf("PAT ReduceScatter ranks=%d rounds=%d transfers=%d, want %d/%d", ranks, rs.TotalRounds(), rs.TransferCount(), L, L*ranks)
		}
		ar, err := PlanPATAllReduce(collectiveOp(OpAllReduce, ranks, bytes), topo)
		if err != nil {
			t.Fatalf("PAT AllReduce ranks=%d: %v", ranks, err)
		}
		requireValidPlan(t, ar)
		if ar.TotalRounds() != 2*L || ar.TransferCount() != 2*L*ranks {
			t.Fatalf("PAT AllReduce ranks=%d rounds=%d transfers=%d, want %d/%d", ranks, ar.TotalRounds(), ar.TransferCount(), 2*L, 2*L*ranks)
		}
		wantPass := float64(ranks-1) / float64(ranks) * bytes
		for r := 0; r < ranks; r++ {
			requireNear(t, "PAT AG sent", ag.SentBy(r), wantPass, 1e-9)
			requireNear(t, "PAT RS sent", rs.SentBy(r), wantPass, 1e-9)
			requireNear(t, "PAT AR sent", ar.SentBy(r), 2*wantPass, 1e-9)
		}
		steps, err := GeneratePATSteps(ranks, bytes, OpAllReduce)
		if err != nil {
			t.Fatalf("GeneratePATSteps: %v", err)
		}
		if len(steps) != 2*L*ranks {
			t.Fatalf("PAT steps=%d, want %d", len(steps), 2*L*ranks)
		}
	}
}

func TestPATReduceScatterDuality(t *testing.T) {
	topo := smallTestTopology(8)
	bytes := 8192.0
	chunk := bytes / 8
	ag, err := PlanPATAllGather(collectiveOp(OpAllGather, 8, bytes), topo)
	if err != nil {
		t.Fatalf("PAT AG: %v", err)
	}
	rs, err := PlanPATReduceScatter(collectiveOp(OpReduceScatter, 8, bytes), topo)
	if err != nil {
		t.Fatalf("PAT RS: %v", err)
	}
	requireValidPlan(t, ag)
	requireValidPlan(t, rs)
	for r := 0; r < 8; r++ {
		agChunks := map[int]int{}
		for _, round := range ag.Rounds {
			for _, f := range round.Transfers {
				if f.DstRank == r {
					for c := f.SliceStart; c < f.SliceStart+f.SliceCount; c++ {
						agChunks[c]++
					}
				}
			}
		}
		rsChunks := map[int]int{}
		for _, round := range rs.Rounds {
			for _, f := range round.Transfers {
				if f.SrcRank == r {
					for c := f.SliceStart; c < f.SliceStart+f.SliceCount; c++ {
						rsChunks[c]++
					}
				}
			}
		}
		for c := 0; c < 8; c++ {
			want := 1
			if c == r {
				want = 0
			}
			if agChunks[c] != want || rsChunks[c] != want {
				t.Fatalf("rank %d chunk %d: AG count=%d RS count=%d, want %d", r, c, agChunks[c], rsChunks[c], want)
			}
		}
	}
	// Mirror geometric block sizes: AG 1,2,4 chunks; RS 4,2,1.
	for k, want := range []float64{1, 2, 4} {
		requireNear(t, "PAT AG geometric bytes", ag.Rounds[k].Transfers[0].Bytes, want*chunk, 1e-9)
		requireNear(t, "PAT RS geometric bytes", rs.Rounds[2-k].Transfers[0].Bytes, want*chunk, 1e-9)
	}
}

func TestPATAllReducePhasesAndErrors(t *testing.T) {
	topo := smallTestTopology(8)
	bytes := 16384.0
	plan, err := PlanPATAllReduce(collectiveOp(OpAllReduce, 8, bytes), topo)
	if err != nil {
		t.Fatalf("PAT AR: %v", err)
	}
	requireValidPlan(t, plan)
	if len(plan.Phases) != 2 || plan.Phases[0] != PhaseReduceScatter || plan.Phases[1] != PhaseAllGather {
		t.Fatalf("PAT AR phases = %v", plan.Phases)
	}
	if PATRankRounds(8, OpAllReduce) != 6 || PATRankRounds(6, OpAllReduce) != 0 {
		t.Fatal("unexpected PAT round formula")
	}
	if PATDoubleBuffer() {
		t.Fatal("PAT should not require an extra staging buffer")
	}
	if _, err := PlanPATAllGather(collectiveOp(OpAllGather, 6, bytes), topo); err == nil {
		t.Fatal("expected PAT power-of-two error")
	}
	if _, err := GeneratePATSteps(4, bytes, OpBroadcast); err == nil {
		t.Fatal("expected unsupported PAT kind error")
	}
	if _, err := GeneratePATSteps(4, -1, OpAllGather); err == nil {
		t.Fatal("expected negative bytes error")
	}
	single, err := PlanPATAllReduce(collectiveOp(OpAllReduce, 1, bytes), smallTestTopology(1))
	if err != nil {
		t.Fatalf("single-rank PAT: %v", err)
	}
	requireValidPlan(t, single)
	if single.TotalRounds() != 0 {
		t.Fatalf("single-rank PAT rounds = %d", single.TotalRounds())
	}
}
