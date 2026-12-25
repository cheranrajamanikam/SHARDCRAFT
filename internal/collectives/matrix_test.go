package collectives

import (
	"strings"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

func permuteOp(ranks int, bytes float64) CollectiveOp {
	op := collectiveOp(OpCollectivePermute, ranks, bytes)
	for i := 0; i < ranks; i++ {
		op.SourceTargets = append(op.SourceTargets, [2]int{i, (i + 1) % ranks})
	}
	return op
}

// TestCrossTopologyPlannerCompatibilityMatrix verifies every production
// planner against every hardware topology preset on a four-rank subgroup.
func TestCrossTopologyPlannerCompatibilityMatrix(t *testing.T) {
	presets := append(topology.PresetNames(), "custom-multirack", "custom-line")
	for _, name := range presets {
		t.Run(name, func(t *testing.T) {
			var topo *topology.TopologyGraph
			switch name {
			case "custom-multirack":
				topo = smallMultiRackTopology(2, 4)
			case "custom-line":
				topo = lineTestTopology(6)
			default:
				var err error
				topo, err = topology.BuildPreset(name)
				if err != nil {
					t.Fatalf("BuildPreset(%s): %v", name, err)
				}
			}
			if len(topo.Devices) < 4 {
				t.Fatalf("topology %s has only %d devices", name, len(topo.Devices))
			}
			devs := []string{topo.Devices[0].ID, topo.Devices[1].ID, topo.Devices[2].ID, topo.Devices[3].ID}
			for _, planner := range AllPlanners() {
				for _, kind := range planner.SupportedKinds() {
					op := collectiveOp(kind, 4, 8192)
					if kind == OpCollectivePermute {
						op = permuteOp(4, 8192)
					}
					plan, err := planner.Plan(op, topo, PlanOptions{})
					nvlsPlanner := planner.Name() == AlgoNVLS || planner.Name() == AlgoHierarchicalNVLS
					if err != nil {
						if _, swErr := SelectNVLSwitch(topo, devs); nvlsPlanner && swErr != nil {
							continue
						}
						t.Fatalf("%s/%s on %s: %v", planner.Name(), kind, name, err)
					}
					requireValidPlan(t, plan)
					wantAlgo := planner.Name()
					switch planner.Name() {
					case "ring-allreduce", "ring-allgather", "ring-reducescatter":
						wantAlgo = AlgoRing
					case "dual-ring":
						wantAlgo = AlgoRingDual
					case "halving-doubling-allgather", "halving-doubling-reducescatter":
						wantAlgo = AlgoHalvingDoubling
					}
					if plan.Algorithm != wantAlgo {
						t.Fatalf("planner %s produced algorithm %q, want %q", planner.Name(), plan.Algorithm, wantAlgo)
					}
				}
			}
		})
	}
}

// TestCrossTopologyHeuristicCompatibility exercises selector-driven plans on
// realistic fabrics and checks NVLS availability decisions.
func TestCrossTopologyHeuristicCompatibility(t *testing.T) {
	kinds := []OpKind{OpAllReduce, OpAllGather, OpReduceScatter, OpAllToAll, OpCollectivePermute}
	topos := []struct {
		name    string
		topo    *topology.TopologyGraph
		hasNVLS bool
	}{
		{"NVL72", topology.MustPreset("NVL72"), true},
		{"Ironwood-64", topology.MustPreset("Ironwood-64"), false},
		{"Torus-64", topology.MustPreset("Torus-64"), false},
		{"Dragonfly-64", topology.MustPreset("Dragonfly-64"), false},
		{"FatTree-64", topology.MustPreset("FatTree-64"), false},
		{"custom-multirack", smallMultiRackTopology(2, 4), true},
		{"custom-line", lineTestTopology(6), false},
	}
	s := NewHeuristicSelector()
	for _, tc := range topos {
		t.Run(tc.name, func(t *testing.T) {
			for _, kind := range kinds {
				op := collectiveOp(kind, 4, float64(1<<16))
				if kind == OpCollectivePermute {
					op = permuteOp(4, float64(1<<16))
				}
				plan, err := s.Plan(op, tc.topo, PlanOptions{})
				if err != nil {
					t.Fatalf("heuristic %s on %s: %v", kind, tc.name, err)
				}
				requireValidPlan(t, plan)
				isNVLS := plan.Algorithm == AlgoNVLS || plan.Algorithm == AlgoHierarchicalNVLS
				if tc.hasNVLS && kind == OpAllReduce && !isNVLS {
					t.Fatalf("expected NVLS family on %s, got %q", tc.name, plan.Algorithm)
				}
				if !tc.hasNVLS && isNVLS {
					t.Fatalf("unexpected NVLS family on %s", tc.name)
				}
			}
		})
	}
}

func TestCrossTopologyPathConnectivity(t *testing.T) {
	for _, name := range topology.PresetNames() {
		topo := topology.MustPreset(name)
		pf := topology.NewPathFinder(topo, topology.MetricLatency)
		src := topo.Devices[0].ID
		for i := 1; i < 4 && i < len(topo.Devices); i++ {
			dst := topo.Devices[i].ID
			if !pf.HasNode(src) || !pf.HasNode(dst) {
				t.Fatalf("%s: missing active nodes %s/%s", name, src, dst)
			}
			p, err := pf.ShortestPathMetric(src, dst, topology.MetricLatency)
			if err != nil {
				t.Fatalf("%s: %s -> %s unreachable: %v", name, src, dst, err)
			}
			if p.Hops <= 0 {
				t.Fatalf("%s: zero-hop path %s -> %s", name, src, dst)
			}
		}
	}
	invalid := collectiveOp(OpAllReduce, 4, 1024)
	invalid.Kind = "unknown"
	if _, err := NewHeuristicSelector().Select(invalid, smallTestTopology(4), PlanOptions{}); err == nil || !strings.Contains(err.Error(), "unsupported") {
		t.Fatalf("expected unsupported collective error, got %v", err)
	}
}
