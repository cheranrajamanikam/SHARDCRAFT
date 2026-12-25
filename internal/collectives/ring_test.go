package collectives

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

func TestRingOrderTopologyAware(t *testing.T) {
	topo := smallTestTopology(6)
	ranks := []int{0, 1, 2, 3, 4, 5}
	order, err := OrderRing(topo, ranks, nil)
	if err != nil {
		t.Fatalf("OrderRing: %v", err)
	}
	if order.NumRanks() != len(ranks) {
		t.Fatalf("ring length = %d, want %d", order.NumRanks(), len(ranks))
	}
	seen := map[int]bool{}
	for _, r := range order.Ranks {
		if seen[r] {
			t.Fatalf("duplicate rank %d in ring order", r)
		}
		seen[r] = true
	}
	if order.Source != "nearest-neighbor+2opt" {
		t.Fatalf("unexpected ring order source %q", order.Source)
	}
	if order.TotalHops != len(ranks)*2 {
		t.Fatalf("total hops = %d, want %d (two-hop switch paths)", order.TotalHops, len(ranks)*2)
	}
	given, err := OrderRing(topo, ranks, nil, RingOrderOptions{KeepGiven: true})
	if err != nil {
		t.Fatalf("OrderRing keep-given: %v", err)
	}
	for i, r := range given.Ranks {
		if r != i {
			t.Fatalf("keep-given order[%d] = %d, want %d", i, r, i)
		}
	}
	if _, err := NewRingOrderer(nil, nil, nil, DefaultRingOrderOptions()); err == nil {
		t.Fatal("expected error for empty rank list")
	}
}

func TestRingAllReduceStepsAndVolume(t *testing.T) {
	topo := smallTestTopology(4)
	bytes := float64(1 << 16)
	plan, err := PlanRingAllReduce(collectiveOp(OpAllReduce, 4, bytes), topo)
	if err != nil {
		t.Fatalf("PlanRingAllReduce: %v", err)
	}
	requireValidPlan(t, plan)
	wantRounds := 2 * (4 - 1)
	if plan.TotalRounds() != wantRounds {
		t.Fatalf("rounds = %d, want %d", plan.TotalRounds(), wantRounds)
	}
	if plan.TransferCount() != wantRounds*4 {
		t.Fatalf("transfers = %d, want %d", plan.TransferCount(), wantRounds*4)
	}
	if len(plan.Phases) != 2 || plan.Phases[0] != PhaseReduceScatter || plan.Phases[1] != PhaseAllGather {
		t.Fatalf("unexpected phases %v", plan.Phases)
	}
	wantPerRank := 2 * float64(4-1) / 4 * float64(bytes)
	for r := 0; r < 4; r++ {
		requireNear(t, "sent", plan.SentBy(r), wantPerRank, 1e-9)
		requireNear(t, "recv", plan.RecvBy(r), wantPerRank, 1e-9)
	}
	requireNear(t, "total", plan.TotalBytes, wantPerRank*4, 1e-9)
	if plan.Slices != 4 {
		t.Fatalf("slices = %d, want 4", plan.Slices)
	}
	for _, round := range plan.Rounds {
		for _, f := range round.Transfers {
			requireNear(t, "slice bytes", f.Bytes, float64(bytes)/4, 1e-9)
			if f.SliceCount != 1 {
				t.Fatalf("slice count = %d, want 1", f.SliceCount)
			}
			if len(f.Links) != 2 {
				t.Fatalf("links = %v, want two physical links over the NVSwitch", f.Links)
			}
		}
	}
}

func TestRingAllGatherAndReduceScatter(t *testing.T) {
	topo := smallTestTopology(6)
	bytes := 32768.0
	want := float64(5) / 6 * bytes
	for _, kind := range []OpKind{OpAllGather, OpReduceScatter} {
		var plan *AlgoPlan
		var err error
		if kind == OpAllGather {
			plan, err = PlanRingAllGather(collectiveOp(kind, 6, bytes), topo)
		} else {
			plan, err = PlanRingReduceScatter(collectiveOp(kind, 6, bytes), topo)
		}
		if err != nil {
			t.Fatalf("plan %s: %v", kind, err)
		}
		requireValidPlan(t, plan)
		if plan.TotalRounds() != 5 || plan.TransferCount() != 5*6 {
			t.Fatalf("%s: rounds=%d transfers=%d, want 5 and 30", kind, plan.TotalRounds(), plan.TransferCount())
		}
		if len(plan.Phases) != 1 {
			t.Fatalf("%s: phases=%v", kind, plan.Phases)
		}
		for r := 0; r < 6; r++ {
			requireNear(t, string(kind)+" sent", plan.SentBy(r), want, 1e-9)
			requireNear(t, string(kind)+" recv", plan.RecvBy(r), want, 1e-9)
		}
	}
}

func TestDualRingPipelining(t *testing.T) {
	topo := smallTestTopology(4)
	bytes := float64(1 << 18)
	opts := PlanOptions{Channels: 4}
	plan, err := PlanDualRingAllReduce(collectiveOp(OpAllReduce, 4, bytes), topo, opts)
	if err != nil {
		t.Fatalf("PlanDualRingAllReduce: %v", err)
	}
	requireValidPlan(t, plan)
	if plan.Channels != 4 || plan.Slices != 16 {
		t.Fatalf("channels=%d slices=%d, want 4 and 16", plan.Channels, plan.Slices)
	}
	if plan.TotalRounds() != 6 {
		t.Fatalf("rounds = %d, want 6", plan.TotalRounds())
	}
	for _, round := range plan.Rounds {
		if len(round.Transfers) != 4*4 {
			t.Fatalf("round %d transfers = %d, want 16 concurrent channel flows", round.Index, len(round.Transfers))
		}
		cw, ccw := 0, 0
		for _, f := range round.Transfers {
			if f.Direction == 1 {
				cw++
			} else if f.Direction == -1 {
				ccw++
			}
		}
		if cw != 8 || ccw != 8 {
			t.Fatalf("round %d direction split cw=%d ccw=%d, want 8/8", round.Index, cw, ccw)
		}
	}
	want := 2 * float64(3) / 4 * float64(bytes)
	for r := 0; r < 4; r++ {
		requireNear(t, "dual-ring sent", plan.SentBy(r), want, 1e-9)
	}
}

func TestRingPlannerErrorsAndValidation(t *testing.T) {
	topo := smallTestTopology(4)
	op := collectiveOp(OpAllReduce, 4, 1024)
	op.Kind = OpAllGather
	if _, err := NewRingAllReducePlanner().Plan(op, topo, PlanOptions{}); err == nil {
		t.Fatal("expected wrong-kind error")
	}
	broken := smallTestTopology(4)
	for _, l := range broken.Links {
		l.Down = true
	}
	if _, err := PlanRingAllReduce(collectiveOp(OpAllReduce, 4, 1024), broken); err == nil {
		t.Fatal("expected disconnected topology error")
	}
	plan, err := PlanRingAllReduce(collectiveOp(OpAllReduce, 4, 1024), topo)
	if err != nil {
		t.Fatalf("valid plan: %v", err)
	}
	plan.Rounds[0].Transfers[0].Bytes = -1
	if err := ValidatePlan(plan); err == nil {
		t.Fatal("expected validation to reject negative bytes")
	}
	if _, err := OrderRing(&topology.TopologyGraph{Name: "empty"}, []int{0, 1}, nil); err == nil {
		t.Fatal("expected error when topology has no devices")
	}
}
