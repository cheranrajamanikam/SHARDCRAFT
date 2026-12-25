package sim

import (
	"sync"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

func TestEndToEndRaceAcrossTopologiesAndAlgorithms(t *testing.T) {
	presets := []string{"NVL72", "Ironwood-64", "Torus-64", "Dragonfly-64", "FatTree-64"}
	if len(presets) != 5 {
		t.Fatal("expected 5 topology presets")
	}
	type algoCase struct {
		name      string
		kind      collectives.OpKind
		build     func(collectives.CollectiveOp, *topology.TopologyGraph, ...collectives.PlanOptions) (*collectives.AlgoPlan, error)
		needsNVLS bool
	}
	algos := []algoCase{
		{"ring-allreduce", collectives.OpAllReduce, collectives.PlanRingAllReduce, false},
		{"halving-doubling", collectives.OpAllReduce, collectives.PlanHalvingDoublingAllReduce, false},
		{"double-binary-tree", collectives.OpAllReduce, collectives.PlanDoubleBinaryTreeAllReduce, false},
		{"pat-allreduce", collectives.OpAllReduce, collectives.PlanPATAllReduce, false},
		{"pairwise-alltoall", collectives.OpAllToAll, collectives.PlanPairwiseAllToAll, false},
		{"nvls", collectives.OpAllReduce, collectives.PlanNVLSAllReduce, true},
	}
	if len(algos) != 6 {
		t.Fatal("expected 6 algorithms")
	}
	cfg := DefaultSimConfig()
	cfg.ECMPRails = 2
	for _, preset := range presets {
		topo := topology.MustPreset(preset)
		for _, algo := range algos {
			if algo.needsNVLS {
				devs := []string{topo.Devices[0].ID, topo.Devices[1].ID, topo.Devices[2].ID, topo.Devices[3].ID}
				if _, err := collectives.SelectNVLSwitch(topo, devs); err != nil {
					continue
				}
			}
			op := collectives.CollectiveOp{Kind: algo.kind, Bytes: 4096, Ranks: []int{0, 1, 2, 3}}
			plan, err := algo.build(op, topo)
			if err != nil {
				t.Fatalf("%s/%s plan: %v", preset, algo.name, err)
			}
			if err := collectives.ValidatePlan(plan); err != nil {
				t.Fatalf("%s/%s invalid plan: %v", preset, algo.name, err)
			}
			expected, err := NewSimulator(topo, cfg).RunPlan(plan)
			if err != nil {
				t.Fatalf("%s/%s baseline sim: %v", preset, algo.name, err)
			}
			// Concurrent independent simulators reading the same topology/plan
			// exercise race safety of the link, switch, and clock engines.
			var wg sync.WaitGroup
			errs := make([]error, 4)
			durations := make([]float64, 4)
			for i := 0; i < 4; i++ {
				wg.Add(1)
				go func(idx int) {
					defer wg.Done()
					s := NewSimulator(topo, cfg)
					res, err := s.RunPlan(plan)
					if err != nil {
						errs[idx] = err
						return
					}
					durations[idx] = res.DurationNs
					_ = BuildTelemetry(s, 1000)
					_, err = SamplePacketFrames(plan, topo, res, FrameSamplerConfig{Frames: 4})
					if err != nil {
						errs[idx] = err
					}
				}(i)
			}
			wg.Wait()
			for i := range errs {
				if errs[i] != nil {
					t.Fatalf("%s/%s goroutine %d: %v", preset, algo.name, i, errs[i])
				}
				if durations[i] != expected.DurationNs {
					t.Fatalf("%s/%s nondeterministic duration %v vs %v", preset, algo.name, durations[i], expected.DurationNs)
				}
			}
		}
	}
}
