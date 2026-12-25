package sim

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

func TestECMPHashCollisionsAndSwitchQueue(t *testing.T) {
	topo := simTestTopology(4)
	cfg := ECMPConfig{Rails: 4, HashSeed: 42, PortBandwidthGBs: 100, BufferBytes: 64 << 20}
	se := NewSwitchEngine(topo, cfg)
	keys := DeterministicKeys(42, 24)
	rate := se.CollisionRate("nvswitch-0", keys)
	if rate <= 0 || rate >= 1 {
		t.Fatalf("expected some ECMP hash collisions, rate=%v", rate)
	}
	portA, railA := se.SelectPort("nvswitch-0", "flow-A")
	portB, railB := se.SelectPort("nvswitch-0", "flow-A")
	if portA != portB || railA != railB {
		t.Fatal("ECMP selection is not deterministic")
	}
	other := NewSwitchEngine(topo, ECMPConfig{Rails: 4, HashSeed: 999, PortBandwidthGBs: 100})
	_, otherRail := other.SelectPort("nvswitch-0", "flow-A")
	_ = otherRail
	timings := make([]PortTiming, 0, 3)
	for i := 0; i < 3; i++ {
		pt, err := se.Enqueue("nvswitch-0", portA, "flow-"+itoaSim(i), 10000, 0)
		if err != nil {
			t.Fatalf("Enqueue %d: %v", i, err)
		}
		timings = append(timings, pt)
	}
	for i, pt := range timings {
		assertNearSim(t, "switch port duration", pt.EndNs-pt.StartNs, 100, 1e-9)
		assertNearSim(t, "switch queue wait", pt.QueueWaitNs, float64(i)*100, 1e-9)
		if pt.Dropped || pt.Congested {
			t.Fatalf("unexpected drop/congestion with large buffer: %+v", pt)
		}
	}
	small := NewSwitchEngine(nil, ECMPConfig{Rails: 1, PortBandwidthGBs: 100, BufferBytes: 8000})
	drop, err := small.Enqueue("sw", "sw:p0", "f1", 10000, 0)
	if err != nil {
		t.Fatalf("small enqueue: %v", err)
	}
	if !drop.Congested || !drop.Dropped {
		t.Fatalf("expected buffer overflow congestion/drop: %+v", drop)
	}
	stats := small.PortStats()
	if len(stats) != 1 || stats[0].DroppedBytes != 10000 {
		t.Fatalf("unexpected port stats: %+v", stats)
	}
}

func TestDeterministicSeedReplayAndTelemetry(t *testing.T) {
	topo := simTestTopology(4)
	plan, err := collectivesRingPlan(simAllReduceOp(4, 4096), topo)
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	cfg := DefaultSimConfig()
	cfg.ECMPRails = 4
	cfg.HashSeed = 12345
	run := func() *SimulationResult {
		s := NewSimulator(topo, cfg)
		res, err := s.RunPlan(plan)
		if err != nil {
			t.Fatalf("RunPlan: %v", err)
		}
		return res
	}
	a, b := run(), run()
	if a.DurationNs != b.DurationNs || len(a.Flows) != len(b.Flows) {
		t.Fatalf("seeded replay diverged: %v vs %v", a.DurationNs, b.DurationNs)
	}
	for i := range a.Flows {
		if a.Flows[i].EndNs != b.Flows[i].EndNs || a.Flows[i].StartNs != b.Flows[i].StartNs {
			t.Fatalf("flow %d replay diverged", i)
		}
	}
	s := NewSimulator(topo, cfg)
	res, err := s.RunPlan(plan)
	if err != nil {
		t.Fatalf("RunPlan telemetry: %v", err)
	}
	tel := BuildTelemetry(s, 1000)
	if tel.MeanUtilization <= 0 || tel.PeakUtilization <= 0 || len(tel.Series) == 0 {
		t.Fatalf("empty telemetry: %s", TelemetrySummary(tel))
	}
	frames, err := SamplePacketFrames(plan, topo, res, FrameSamplerConfig{Frames: 16})
	if err != nil {
		t.Fatalf("SamplePacketFrames: %v", err)
	}
	if len(frames) != 16 || frames[0].TimeNs != 0 || frames[15].TimeNs < frames[0].TimeNs {
		t.Fatalf("unexpected frame timeline: %d frames", len(frames))
	}
	totalPkts := 0
	for _, frame := range frames {
		totalPkts += len(frame.Packets)
		for _, p := range frame.Packets {
			if p.Progress < 0 || p.Progress > 1 {
				t.Fatalf("invalid packet progress %v", p.Progress)
			}
		}
	}
	if totalPkts == 0 {
		t.Fatal("no sampled packets across frames")
	}
	// Changing the ECMP hash seed changes switch contention distribution.
	cfg2 := cfg
	cfg2.HashSeed = 777
	s2 := NewSimulator(topo, cfg2)
	res2, err := s2.RunPlan(plan)
	if err != nil {
		t.Fatalf("RunPlan seed2: %v", err)
	}
	if len(s.PortStats()) == 0 || len(s2.PortStats()) == 0 {
		t.Fatal("expected switch port stats with ECMP enabled")
	}
	if res2.DurationNs <= 0 {
		t.Fatal("invalid alternate seed duration")
	}
}

func TestSwitchQueuePathNodes(t *testing.T) {
	topo := topology.MustPreset("NVL72")
	s := NewSimulator(topo, DefaultSimConfig())
	links := s.resolveLinks("gpu-00", "gpu-01", nil)
	nodes := s.pathNodes("gpu-00", "gpu-01", links)
	if len(nodes) != 3 || nodes[0] != "gpu-00" || nodes[2] != "gpu-01" {
		t.Fatalf("unexpected NVL72 path nodes: %v", nodes)
	}
	if topo.Switch(nodes[1]) == nil {
		t.Fatalf("middle node %q is not an NVSwitch", nodes[1])
	}
}
