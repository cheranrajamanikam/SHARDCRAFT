package sim

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
)

func TestStragglerFaultAndBarrierBubbles(t *testing.T) {
	topo := simTestTopology(6)
	plan, err := collectivesRingPlan(simAllReduceOp(6, float64(1<<16)), topo)
	if err != nil {
		t.Fatalf("ring plan: %v", err)
	}
	cfg := DefaultSimConfig()
	baseSim := NewSimulator(topo, cfg)
	base, err := baseSim.RunPlan(plan)
	if err != nil {
		t.Fatalf("baseline: %v", err)
	}
	baseReport := PropagateBarrierBubbles(base, nil)
	chaos := NewChaosInjector(99)
	chaos.Add(FaultSpec{
		ID: "slow-rank-2", Kind: FaultSlowRank, Rank: 2,
		Factor: 3.0, JitterNs: 200, Seed: 7,
	})
	chaosSim := NewSimulator(topo, cfg)
	chaos.ApplyTo(chaosSim)
	slow, err := chaosSim.RunPlan(plan)
	if err != nil {
		t.Fatalf("chaos run: %v", err)
	}
	if slow.DurationNs <= base.DurationNs {
		t.Fatalf("slow rank did not increase makespan: base=%v chaos=%v", base.DurationNs, slow.DurationNs)
	}
	report := PropagateBarrierBubbles(slow, chaos)
	if report.TotalBubbleNs <= baseReport.TotalBubbleNs || len(report.Bubbles) == 0 {
		t.Fatalf("expected larger barrier bubbles: base=%v chaos=%v", FormatBarrierReport(baseReport), FormatBarrierReport(report))
	}
	if report.MaxStallNs <= 0 || report.CriticalRank < 0 {
		t.Fatalf("invalid barrier report: %+v", report)
	}
	cascaded := 0
	for _, b := range report.Bubbles {
		if b.Cascaded {
			cascaded++
		}
	}
	if cascaded == 0 {
		t.Fatal("expected cascading downstream stalls")
	}
}

func TestLinkThrottleSwitchKillAndPresets(t *testing.T) {
	topo := simTestTopology(6)
	plan, err := collectivesRingPlan(simAllReduceOp(6, 8192), topo)
	if err != nil {
		t.Fatalf("ring plan: %v", err)
	}
	cfg := DefaultSimConfig()
	base, err := NewSimulator(topo, cfg).RunPlan(plan)
	if err != nil {
		t.Fatalf("baseline: %v", err)
	}
	throttle := NewChaosInjector(1)
	throttle.Add(FaultSpec{ID: "throttle", Kind: FaultLinkThrottle, Target: topo.Links[0].ID, Factor: 0.25})
	ts := NewSimulator(topo, cfg)
	throttle.ApplyTo(ts)
	throttled, err := ts.RunPlan(plan)
	if err != nil {
		t.Fatalf("throttled run: %v", err)
	}
	if throttled.DurationNs <= base.DurationNs {
		t.Fatalf("link throttle did not slow simulation: base=%v throttled=%v", base.DurationNs, throttled.DurationNs)
	}
	kill := NewChaosInjector(2)
	kill.Add(FaultSpec{ID: "kill-sw0", Kind: FaultSwitchKill, Target: "nvswitch-00"})
	ks := NewSimulator(topo, cfg)
	kill.ApplyTo(ks)
	killed, err := ks.RunPlan(plan)
	if err != nil {
		t.Fatalf("switch kill run: %v", err)
	}
	if killed.DurationNs <= 0 || len(killed.Flows) != plan.TransferCount() {
		t.Fatal("switch kill did not reroute flows cleanly")
	}
	if len(ChaosPresets()) != 4 || len(ChaosPresetNames()) != 4 {
		t.Fatalf("unexpected chaos presets: %v", ChaosPresetNames())
	}
	for _, name := range ChaosPresetNames() {
		c, err := ApplyChaosPreset(name, topo, 6, 42)
		if err != nil {
			t.Fatalf("preset %s: %v", name, err)
		}
		if len(c.Faults) == 0 {
			t.Fatalf("preset %s has no faults", name)
		}
		s := NewSimulator(topo, cfg)
		c.ApplyTo(s)
		res, err := s.RunPlan(plan)
		if err != nil && name != "link-failure" {
			t.Fatalf("preset %s simulation: %v", name, err)
		}
		if err == nil && res.DurationNs <= 0 {
			t.Fatalf("preset %s produced non-positive duration", name)
		}
	}
	if _, err := ApplyChaosPreset("nonexistent", topo, 6, 1); err == nil {
		t.Fatal("expected unknown preset error")
	}
}

func TestChaosFaultCountsAndActiveWindow(t *testing.T) {
	f := FaultSpec{StartNs: 1000, EndNs: 5000}
	if f.IsActive(500) || !f.IsActive(2000) || f.IsActive(6000) {
		t.Fatal("fault active-window check failed")
	}
	c := NewChaosInjector(7)
	c.Add(FaultSpec{Kind: FaultSlowRank, Rank: 0, Factor: 2})
	c.Add(FaultSpec{Kind: FaultLinkThrottle, Target: "L", Factor: 0.5})
	counts := c.Counts()
	if counts[FaultSlowRank] != 1 || counts[FaultLinkThrottle] != 1 {
		t.Fatalf("unexpected fault counts: %v", counts)
	}
	if _, err := collectives.PlanRingAllReduce(collectives.CollectiveOp{Kind: collectives.OpAllGather, Bytes: 1}, nil); err == nil {
		t.Fatal("expected collectives wrong-kind error")
	}
}
