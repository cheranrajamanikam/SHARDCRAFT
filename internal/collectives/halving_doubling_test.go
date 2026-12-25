package collectives

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

func TestHalvingDoublingAllReducePow2(t *testing.T) {
	topo := smallTestTopology(8)
	bytes := float64(1 << 16)
	for _, ranks := range []int{2, 4, 8} {
		plan, err := PlanHalvingDoublingAllReduce(collectiveOp(OpAllReduce, ranks, bytes), topo)
		if err != nil {
			t.Fatalf("HD AllReduce ranks=%d: %v", ranks, err)
		}
		requireValidPlan(t, plan)
		logP := 0
		for (1 << logP) < ranks {
			logP++
		}
		if plan.TotalRounds() != 2*logP {
			t.Fatalf("ranks=%d rounds=%d, want %d", ranks, plan.TotalRounds(), 2*logP)
		}
		if len(plan.Phases) != 2 || plan.Phases[0] != PhaseReduceScatter || plan.Phases[1] != PhaseAllGather {
			t.Fatalf("ranks=%d phases=%v", ranks, plan.Phases)
		}
		want := 2 * float64(ranks-1) / float64(ranks) * bytes
		for r := 0; r < ranks; r++ {
			requireNear(t, "HD sent", plan.SentBy(r), want, 1e-9)
			requireNear(t, "HD recv", plan.RecvBy(r), want, 1e-9)
		}
		if plan.Metadata["folded"] != "false" {
			t.Fatalf("ranks=%d expected folded=false, got %q", ranks, plan.Metadata["folded"])
		}
	}
	plan, err := PlanHalvingDoublingAllReduce(collectiveOp(OpAllReduce, 4, bytes), topo)
	if err != nil {
		t.Fatalf("HD shape check: %v", err)
	}
	rs0 := plan.Rounds[0].Transfers[0].Bytes
	rs1 := plan.Rounds[1].Transfers[0].Bytes
	requireNear(t, "RS round 0 chunk", rs0, bytes/2, 1e-9)
	requireNear(t, "RS round 1 chunk", rs1, bytes/4, 1e-9)
}

func TestHalvingDoublingFoldingHelpers(t *testing.T) {
	for p, wantQ := range map[int]int{1: 1, 2: 2, 3: 4, 5: 8, 6: 8, 7: 8, 8: 8, 9: 16} {
		if q := HDVirtualRankCount(p); q != wantQ {
			t.Fatalf("HDVirtualRankCount(%d) = %d, want %d", p, q, wantQ)
		}
		fold := FoldedRankMap(p)
		if len(fold) != wantQ {
			t.Fatalf("FoldedRankMap(%d) length = %d, want %d", p, len(fold), wantQ)
		}
		for v, pos := range fold {
			if pos != FoldVirtualRank(v, p) || pos < 0 || pos >= p {
				t.Fatalf("FoldedRankMap(%d)[%d] = %d", p, v, pos)
			}
		}
	}
}

func TestHalvingDoublingNonPowerOfTwoFolding(t *testing.T) {
	bytes := 32768.0
	for _, ranks := range []int{3, 5, 6, 7} {
		topo := smallTestTopology(ranks)
		plan, err := PlanHalvingDoublingAllReduce(collectiveOp(OpAllReduce, ranks, bytes), topo)
		if err != nil {
			t.Fatalf("folded HD AllReduce ranks=%d: %v", ranks, err)
		}
		requireValidPlan(t, plan)
		wantRounds := 2 * HDVirtualIterations(ranks)
		if plan.TotalRounds() != wantRounds {
			t.Fatalf("ranks=%d rounds=%d, want %d", ranks, plan.TotalRounds(), wantRounds)
		}
		if plan.Metadata["folded"] != "true" {
			t.Fatalf("ranks=%d expected folded=true", ranks)
		}
		if plan.Metadata["virtual_ranks"] != itoa(HDVirtualRankCount(ranks)) {
			t.Fatalf("ranks=%d virtual_ranks=%q", ranks, plan.Metadata["virtual_ranks"])
		}
		for r := 0; r < ranks; r++ {
			if plan.SentBy(r) <= 0 || plan.RecvBy(r) <= 0 {
				t.Fatalf("ranks=%d rank %d did not participate", ranks, r)
			}
		}
		for _, round := range plan.Rounds {
			for _, f := range round.Transfers {
				if f.SrcRank == f.DstRank {
					t.Fatalf("folded plan contains self-transfer on rank %d", f.SrcRank)
				}
			}
		}
	}
}

func TestHalvingDoublingAllGatherAndReduceScatter(t *testing.T) {
	bytes := 65536.0
	for _, ranks := range []int{4, 8, 6} {
		topo := smallTestTopology(ranks)
		L := HDVirtualIterations(ranks)
		ag, err := PlanHalvingDoublingAllGather(collectiveOp(OpAllGather, ranks, bytes), topo)
		if err != nil {
			t.Fatalf("HD AllGather ranks=%d: %v", ranks, err)
		}
		requireValidPlan(t, ag)
		if ag.TotalRounds() != L {
			t.Fatalf("HD AllGather ranks=%d rounds=%d, want %d", ranks, ag.TotalRounds(), L)
		}
		rs, err := PlanHalvingDoublingReduceScatter(collectiveOp(OpReduceScatter, ranks, bytes), topo)
		if err != nil {
			t.Fatalf("HD ReduceScatter ranks=%d: %v", ranks, err)
		}
		requireValidPlan(t, rs)
		if rs.TotalRounds() != L {
			t.Fatalf("HD ReduceScatter ranks=%d rounds=%d, want %d", ranks, rs.TotalRounds(), L)
		}
		if ranks == 8 {
			unit := bytes / 8
			requireNear(t, "AG round 0 bytes", ag.Rounds[0].Transfers[0].Bytes, unit, 1e-9)
			requireNear(t, "AG round 2 bytes", ag.Rounds[2].Transfers[0].Bytes, 4*unit, 1e-9)
			requireNear(t, "RS round 0 bytes", rs.Rounds[0].Transfers[0].Bytes, 4*unit, 1e-9)
			requireNear(t, "RS round 2 bytes", rs.Rounds[2].Transfers[0].Bytes, unit, 1e-9)
		}
	}
}

func TestHalvingDoublingErrors(t *testing.T) {
	topo := smallTestTopology(4)
	op := collectiveOp(OpAllReduce, 4, 1024)
	op.Kind = OpAllGather
	if _, err := NewHalvingDoublingPlanner().Plan(op, topo, PlanOptions{}); err == nil {
		t.Fatal("expected HD AllReduce wrong-kind error")
	}
	short := smallTestTopology(2)
	if _, err := PlanHalvingDoublingAllGather(collectiveOp(OpAllGather, 4, 1024), short); err == nil {
		t.Fatal("expected insufficient devices error")
	}
	if _, err := PlanHalvingDoublingReduceScatter(collectiveOp(OpReduceScatter, 4, 1024), &topology.TopologyGraph{Name: "dead"}); err == nil {
		t.Fatal("expected disconnected topology error")
	}
}

func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	s := ""
	for v > 0 {
		s = string(rune('0'+v%10)) + s
		v /= 10
	}
	return s
}
