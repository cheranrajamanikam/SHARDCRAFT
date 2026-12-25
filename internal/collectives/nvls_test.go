package collectives

import (
	"strings"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

func TestNVLSAllReduceTrafficHalving(t *testing.T) {
	topo := smallTestTopology(8)
	bytes := float64(1 << 16)
	op := collectiveOp(OpAllReduce, 8, bytes)
	nvls, err := PlanNVLSAllReduce(op, topo)
	if err != nil {
		t.Fatalf("PlanNVLSAllReduce: %v", err)
	}
	requireValidPlan(t, nvls)
	ring, err := PlanRingAllReduce(op, topo)
	if err != nil {
		t.Fatalf("PlanRingAllReduce: %v", err)
	}
	requireValidPlan(t, ring)
	if nvls.TotalRounds() != 2 || len(nvls.Phases) != 2 {
		t.Fatalf("nvls rounds=%d phases=%v, want 2", nvls.TotalRounds(), nvls.Phases)
	}
	reduceRound := nvls.Rounds[0]
	if len(reduceRound.Transfers) != 8 {
		t.Fatalf("nvls reduce transfers=%d, want 8", len(reduceRound.Transfers))
	}
	bcastRound := nvls.Rounds[1]
	if len(bcastRound.Transfers) != 1 || !bcastRound.Transfers[0].Multicast || len(bcastRound.Transfers[0].DstRanks) != 8 {
		t.Fatalf("nvls broadcast round is not a single 8-way multicast: %+v", bcastRound.Transfers)
	}
	if nvls.Metadata["traffic_halving"] != "true" || nvls.Metadata["nvls_switch"] == "" {
		t.Fatalf("nvls metadata missing switch or traffic halving flag: %v", nvls.Metadata)
	}
	for r := 0; r < 8; r++ {
		requireNear(t, "nvls sent", nvls.SentBy(r), bytes, 1e-9)
		requireNear(t, "nvls recv", nvls.RecvBy(r), bytes, 1e-9)
		if nvls.SentBy(r) > ring.SentBy(r)*0.6 {
			t.Fatalf("NVLS traffic not halved: nvls=%v ring=%v", nvls.SentBy(r), ring.SentBy(r))
		}
	}
	requireNear(t, "nvls wire bytes", nvls.WireBytes, 2*8*bytes, 1e-9)
}

func TestNVLSOnNVL72Preset(t *testing.T) {
	topo := topology.BuildNVL72()
	op := collectiveOp(OpAllReduce, 8, 1<<18)
	plan, err := PlanNVLSAllReduce(op, topo)
	if err != nil {
		t.Fatalf("NVLS on NVL72: %v", err)
	}
	requireValidPlan(t, plan)
	if !strings.HasPrefix(plan.Metadata["nvls_switch"], "nvswitch-") {
		t.Fatalf("unexpected nvswitch %q", plan.Metadata["nvls_switch"])
	}
	if len(plan.Rounds[0].Transfers[0].Links) != 1 {
		t.Fatalf("expected one NVLink hop to switch, got %v", plan.Rounds[0].Transfers[0].Links)
	}
	requireNear(t, "nvls preset sent", plan.SentBy(0), float64(1<<18), 1e-9)
}

func TestHierarchicalNVLSRingAndTreeInter(t *testing.T) {
	topo := smallMultiRackTopology(2, 4)
	bytes := float64(1 << 16)
	op := collectiveOp(OpAllReduce, 8, bytes)
	ctx, err := ResolveContext(op, topo, PlanOptions{})
	if err != nil {
		t.Fatalf("ResolveContext: %v", err)
	}
	groups := GroupRanksByRack(ctx)
	if len(groups) != 2 || groups[0].LeaderRank != 0 || groups[1].LeaderRank != 4 {
		t.Fatalf("unexpected rack groups: %+v", groups)
	}
	for _, inter := range []string{"ring", "tree"} {
		plan, err := PlanHierarchicalNVLSAllReduce(op, topo, PlanOptions{InterAlgorithm: inter})
		if err != nil {
			t.Fatalf("hierarchical NVLS inter=%s: %v", inter, err)
		}
		requireValidPlan(t, plan)
		if plan.Metadata["racks"] != "2" || plan.Metadata["inter_algorithm"] != inter {
			t.Fatalf("inter=%s unexpected metadata: %v", inter, plan.Metadata)
		}
		joined := plan.Metadata["rack_groups"]
		if !strings.Contains(joined, "r0-nvswitch-00") || !strings.Contains(joined, "r1-nvswitch-00") {
			t.Fatalf("expected local NVSwitches for each rack, got %q", joined)
		}
		phases := strings.Join(plan.Phases, " ")
		for _, want := range []string{"hier-local-reduce", "hier-switch-to-leader", "inter-", "hier-leader-to-switch", "hier-local-multicast"} {
			if !strings.Contains(phases, want) {
				t.Fatalf("inter=%s phases %q missing %q", inter, phases, want)
			}
		}
		for _, round := range plan.Rounds {
			for _, f := range round.Transfers {
				if !strings.HasPrefix(f.Phase, "inter-") {
					continue
				}
				if f.SrcRank != 0 && f.SrcRank != 4 && !f.Multicast {
					t.Fatalf("inter round flow sourced from non-leader rank %d", f.SrcRank)
				}
			}
		}
		for r := 0; r < 8; r++ {
			requireNear(t, "hier sent", plan.SentBy(r), plan.RecvBy(r), 1e-9)
			if plan.SentBy(r) < bytes {
				t.Fatalf("inter=%s rank %d sent %v below one copy %v", inter, r, plan.SentBy(r), bytes)
			}
		}
	}
}

func TestNVLSErrors(t *testing.T) {
	line := lineTestTopology(4)
	if _, err := PlanNVLSAllReduce(collectiveOp(OpAllReduce, 4, 1024), line); err == nil {
		t.Fatal("expected NVLS error on topology without NVSwitch")
	}
	if _, err := PlanHierarchicalNVLSAllReduce(collectiveOp(OpAllReduce, 4, 1024), line); err == nil {
		t.Fatal("expected hierarchical NVLS error without NVSwitch")
	}
	topo := smallTestTopology(4)
	op := collectiveOp(OpAllGather, 4, 1024)
	if _, err := NewNVLSAllReducePlanner().Plan(op, topo, PlanOptions{}); err == nil {
		t.Fatal("expected wrong-kind NVLS error")
	}
	if _, err := SelectNVLSwitch(topo, []string{"gpu-00", "gpu-00"}); err == nil {
		t.Fatal("expected duplicate device error from SelectNVLSwitch")
	}
	if _, err := PlanHierarchicalNVLSAllReduce(collectiveOp(OpAllReduce, 4, 1024), topo, PlanOptions{InterAlgorithm: "bogus"}); err == nil {
		t.Fatal("expected invalid inter-algorithm error")
	}
}
