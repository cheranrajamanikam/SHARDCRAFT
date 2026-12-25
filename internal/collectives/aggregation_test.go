package collectives

import (
	"testing"
)

func TestLinkAggregationBalancedRing(t *testing.T) {
	topo := smallTestTopology(4)
	bytes := 4096.0
	plan, err := PlanRingAllReduce(collectiveOp(OpAllReduce, 4, bytes), topo)
	if err != nil {
		t.Fatalf("PlanRingAllReduce: %v", err)
	}
	rep := AggregatePlanLinks(plan, topo)
	requireNear(t, "flow bytes", rep.TotalFlowBytes, plan.TotalBytes, 1e-9)
	requireNear(t, "link bytes", rep.TotalLinkBytes, plan.TotalBytes*2, 1e-9)
	if len(rep.OrderedLinks) != 4 {
		t.Fatalf("aggregated links = %d, want 4 (one NVLink per GPU)", len(rep.OrderedLinks))
	}
	if len(rep.HopHistogram) != 1 || rep.HopHistogram[0].Hops != 2 || rep.HopHistogram[0].Transfers != plan.TransferCount() {
		t.Fatalf("unexpected hop histogram: %+v", rep.HopHistogram)
	}
	if rep.UnroutedFlows != 0 {
		t.Fatalf("unrouted flows = %d, want 0", rep.UnroutedFlows)
	}
	if rep.CongestedLinks != 0 {
		t.Fatalf("balanced ring should have no hot spots, got %d", rep.CongestedLinks)
	}
	for _, l := range rep.OrderedLinks {
		requireNear(t, "balanced link mean ratio", l.MeanRatio, 1.0, 1e-9)
		requireNear(t, "link load ns", l.LoadNs, l.Bytes/l.BandwidthGBs, 1e-9)
		if l.ActiveRounds > plan.TotalRounds() || l.PeakRoundBytes > l.Bytes {
			t.Fatalf("invalid round stats on %s: %+v", l.LinkID, l)
		}
	}
	if rep.HottestLink == "" || LinkCongestionSummary(rep) == "" {
		t.Fatal("missing hottest link or summary")
	}
	top := HotSpotLinks(rep, 3)
	if len(top) != 3 || top[0].Bytes < top[1].Bytes || top[1].Bytes < top[2].Bytes {
		t.Fatalf("HotSpotLinks not sorted descending: %+v", top)
	}
}

func TestLinkAggregationHotSpotCongestion(t *testing.T) {
	topo := lineTestTopology(6)
	op := collectiveOp(OpCollectivePermute, 6, 1000)
	for i := 0; i < 6; i++ {
		if i != 3 {
			op.SourceTargets = append(op.SourceTargets, [2]int{i, 3})
		}
	}
	op.SourceTargets = append(op.SourceTargets, [2]int{3, 0})
	plan, err := PlanCollectivePermute(op, topo, PlanOptions{})
	if err != nil {
		t.Fatalf("line ring: %v", err)
	}
	rep := AggregatePlanLinks(plan, topo)
	if rep.CongestedLinks == 0 {
		t.Fatalf("expected congestion on line center links: %s", LinkCongestionSummary(rep))
	}
	hottest := rep.OrderedLinks[0]
	if hottest.LinkID != "line-2--line-3" || hottest.MeanRatio < DefaultHotSpotRatio || !hottest.Congested {
		t.Fatalf("hottest link %s not flagged: %+v", hottest.LinkID, hottest)
	}
	if len(rep.HopHistogram) < 2 {
		t.Fatalf("expected wide hop distribution on line topology: %+v", rep.HopHistogram)
	}
	sumTransfers := 0
	for _, e := range rep.HopHistogram {
		sumTransfers += e.Transfers
	}
	if sumTransfers != plan.TransferCount() {
		t.Fatalf("histogram transfers=%d, want %d", sumTransfers, plan.TransferCount())
	}
	for _, l := range HotSpotLinks(rep, 0) {
		if l.LinkID == "" {
			t.Fatal("empty link ID in hot spot list")
		}
	}
}

func TestLinkAggregationMulticastAndNil(t *testing.T) {
	topo := smallTestTopology(8)
	plan, err := PlanNVLSAllReduce(collectiveOp(OpAllReduce, 8, 1024), topo)
	if err != nil {
		t.Fatalf("NVLS: %v", err)
	}
	rep := AggregatePlanLinks(plan, topo)
	if rep.UnroutedFlows != 1 {
		t.Fatalf("NVLS multicast should be counted as one unrouted fan-out flow, got %d", rep.UnroutedFlows)
	}
	if len(rep.HopHistogram) != 2 || rep.HopHistogram[0].Hops != 0 || rep.HopHistogram[1].Hops != 1 {
		t.Fatalf("unexpected NVLS hop histogram: %+v", rep.HopHistogram)
	}
	if len(HopCountHistogram(plan)) != 2 {
		t.Fatal("HopCountHistogram helper mismatch")
	}
	empty := AggregatePlanLinks(nil, nil)
	if len(empty.Links) != 0 || len(HotSpotLinks(empty, 5)) != 0 {
		t.Fatal("nil plan should produce empty aggregation")
	}
}
