package sim

import (
	"testing"
)

func TestClockPriorityQueueOrdering(t *testing.T) {
	c := NewClock()
	var order []string
	c.On(EventFlowDone, func(ev Event) error {
		order = append(order, ev.Label)
		return nil
	})
	if _, err := c.Schedule(300, 1, EventFlowDone, "late", nil); err != nil {
		t.Fatalf("schedule late: %v", err)
	}
	if _, err := c.Schedule(100, 2, EventFlowDone, "t100-p2", nil); err != nil {
		t.Fatalf("schedule t100-p2: %v", err)
	}
	if _, err := c.Schedule(100, 0, EventFlowDone, "t100-p0", nil); err != nil {
		t.Fatalf("schedule t100-p0: %v", err)
	}
	if _, err := c.Schedule(100, 0, EventFlowDone, "t100-p0-b", nil); err != nil {
		t.Fatalf("schedule t100-p0-b: %v", err)
	}
	if c.Pending() != 4 {
		t.Fatalf("pending = %d, want 4", c.Pending())
	}
	n, err := c.Run(0)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if n != 4 || c.NowNs != 300 {
		t.Fatalf("processed=%d now=%v", n, c.NowNs)
	}
	want := []string{"t100-p0", "t100-p0-b", "t100-p2", "late"}
	for i, w := range want {
		if order[i] != w {
			t.Fatalf("order[%d]=%q, want %q (%v)", i, order[i], w, order)
		}
	}
	if _, err := c.Schedule(200, 0, EventBarrier, "past", nil); err == nil {
		t.Fatal("expected past-event error")
	}
	c.Reset()
	if c.Pending() != 0 || c.NowNs != 0 {
		t.Fatal("Reset did not clear clock")
	}
}

func TestLinkEngineFiniteBandwidthFairShare(t *testing.T) {
	e := NewLinkEngine(nil)
	e.RegisterLink("A", 100, 100)
	e.RegisterLink("B", 100, 100)
	single, err := e.Reserve(FlowRequest{ID: "f1", Path: []string{"A"}, Bytes: 10000})
	if err != nil {
		t.Fatalf("Reserve single: %v", err)
	}
	assertNearSim(t, "single flow serialization ns", single.EndNs, 100, 1e-9)
	assertNearSim(t, "single share GB/s", single.Hops[0].ShareGBs, 100, 1e-9)

	batch, err := e.ReserveRound([]FlowRequest{
		{ID: "b1", Path: []string{"B"}, Bytes: 10000},
		{ID: "b2", Path: []string{"B"}, Bytes: 10000},
	})
	if err != nil {
		t.Fatalf("ReserveRound: %v", err)
	}
	for _, ft := range batch {
		assertNearSim(t, "two-flow fair share ns", ft.EndNs, 200, 1e-9)
		assertNearSim(t, "two-flow share GB/s", ft.Hops[0].ShareGBs, 50, 1e-9)
		assertNearSim(t, "two-flow wait ns", ft.TotalWaitNs, 100, 1e-9)
	}
	stats := e.LinkStats()
	if len(stats) != 2 || stats[0].ID != "A" || stats[1].Flows != 2 || stats[1].PeakActive != 2 {
		t.Fatalf("unexpected link stats: %+v", stats)
	}
}

func TestLinkEngineMultiHopPropagationAndThrottle(t *testing.T) {
	e := NewLinkEngine(nil)
	e.RegisterLink("A", 100, 100)
	e.RegisterLink("B", 100, 100)
	ft, err := e.Reserve(FlowRequest{ID: "multi", Path: []string{"A", "B"}, Bytes: 10000})
	if err != nil {
		t.Fatalf("Reserve multi-hop: %v", err)
	}
	if len(ft.Hops) != 2 {
		t.Fatalf("hops = %d, want 2", len(ft.Hops))
	}
	assertNearSim(t, "first hop end", ft.Hops[0].EndNs, 100, 1e-9)
	assertNearSim(t, "second hop start (after propagation)", ft.Hops[1].StartNs, 200, 1e-9)
	assertNearSim(t, "flow end", ft.EndNs, 300, 1e-9)
	assertNearSim(t, "total propagation", ft.TotalPropagationNs, 200, 1e-9)

	e.RegisterLink("C", 100, 100)
	e.SetThrottle("C", 0.5)
	throttled, err := e.Reserve(FlowRequest{ID: "slow", Path: []string{"C"}, Bytes: 10000})
	if err != nil {
		t.Fatalf("Reserve throttled: %v", err)
	}
	assertNearSim(t, "throttled duration", throttled.EndNs, 200, 1e-9)
	e.SetLinkDown("A", true)
	if _, err := e.Reserve(FlowRequest{ID: "down", Path: []string{"A"}, Bytes: 1000}); err == nil {
		t.Fatal("expected down-link error")
	}
}

func TestSimulatorRingEventLoop(t *testing.T) {
	topo := simTestTopology(4)
	plan, err := collectivesRingPlan(simAllReduceOp(4, 4096), topo)
	if err != nil {
		t.Fatalf("ring plan: %v", err)
	}
	s := NewSimulator(topo, DefaultSimConfig())
	res, err := s.RunPlan(plan)
	if err != nil {
		t.Fatalf("RunPlan: %v", err)
	}
	if len(res.Rounds) != plan.TotalRounds() || len(res.Flows) != plan.TransferCount() {
		t.Fatalf("rounds=%d/%d flows=%d/%d", len(res.Rounds), plan.TotalRounds(), len(res.Flows), plan.TransferCount())
	}
	if res.DurationNs <= 0 || res.AlgBWGBs <= 0 || res.BusBWGBs <= res.AlgBWGBs {
		t.Fatalf("invalid duration/bandwidth: %+v", res)
	}
	for i := 1; i < len(res.Rounds); i++ {
		if res.Rounds[i].StartNs < res.Rounds[i-1].EndNs-1e-6 {
			t.Fatalf("round %d started before round %d barrier", i, i-1)
		}
	}
	if s.Clock.Processed != len(res.Rounds)*2+len(res.Flows) {
		t.Fatalf("clock processed=%d, want %d", s.Clock.Processed, len(res.Rounds)*2+len(res.Flows))
	}
}
