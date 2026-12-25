package collectives

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

func TestCollectivePermutePipeline(t *testing.T) {
	topo := smallTestTopology(6)
	op := collectiveOp(OpCollectivePermute, 6, 4096)
	op.SourceTargets = [][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 0}, {2, 2}}
	plan, err := PlanCollectivePermute(op, topo, PlanOptions{PipelineChunks: 4})
	if err != nil {
		t.Fatalf("PlanCollectivePermute: %v", err)
	}
	requireValidPlan(t, plan)
	if plan.TotalRounds() != 4 || plan.TransferCount() != 24 {
		t.Fatalf("rounds=%d transfers=%d, want 4 and 24", plan.TotalRounds(), plan.TransferCount())
	}
	if plan.Metadata["identity_pairs"] != "1" || plan.Metadata["transport_pairs"] != "6" {
		t.Fatalf("unexpected permute metadata: %v", plan.Metadata)
	}
	pairTotals := map[[2]int]float64{}
	for _, round := range plan.Rounds {
		for _, f := range round.Transfers {
			requireNear(t, "permute chunk", f.Bytes, 1024, 1e-9)
			pairTotals[[2]int{f.SrcRank, f.DstRank}] += f.Bytes
		}
	}
	for _, st := range op.SourceTargets {
		if st[0] == st[1] {
			continue
		}
		requireNear(t, "permute pair total", pairTotals[st], 4096, 1e-9)
	}
	op.SourceTargets = append(op.SourceTargets, [2]int{0, 1})
	if _, err := PlanCollectivePermute(op, topo, PlanOptions{}); err == nil {
		t.Fatal("expected duplicate pair error")
	}
	op.SourceTargets = [][2]int{{0, 99}}
	if _, err := PlanCollectivePermute(op, topo, PlanOptions{}); err == nil {
		t.Fatal("expected unknown rank error")
	}
	op.SourceTargets = [][2]int{{1, 2}}
	if _, err := PlanCollectivePermute(op, topo, PlanOptions{PipelineChunks: -1}); err == nil {
		t.Fatal("expected negative chunk error")
	}
}

func TestPlannerRegistry(t *testing.T) {
	seen := map[string]bool{}
	for _, p := range AllPlanners() {
		if seen[p.Name()] {
			t.Fatalf("duplicate planner name %q", p.Name())
		}
		seen[p.Name()] = true
		if len(p.SupportedKinds()) == 0 || !SupportsKinds(p, p.SupportedKinds()...) {
			t.Fatalf("planner %q has inconsistent SupportedKinds", p.Name())
		}
		got, ok := PlannerByName(p.Name())
		if !ok || got.Name() != p.Name() {
			t.Fatalf("PlannerByName(%q) failed", p.Name())
		}
	}
	if len(seen) < 15 {
		t.Fatalf("expected full production planner registry, got %d", len(seen))
	}
	if SupportsKinds(nil, OpAllReduce) {
		t.Fatal("nil planner should not support anything")
	}
}

func TestHeuristicSelectorDecisions(t *testing.T) {
	s := NewHeuristicSelector()
	nvlsTopo := smallTestTopology(8)
	plainTopo := smallTestTopology(8)
	for _, sw := range plainTopo.Switches {
		sw.Kind = "tor"
	}
	plain6 := smallTestTopology(6)
	for _, sw := range plain6.Switches {
		sw.Kind = "tor"
	}
	multiTopo := smallMultiRackTopology(2, 4)
	cases := []struct {
		name string
		op   CollectiveOp
		topo *topology.TopologyGraph
		opts PlanOptions
		want string
	}{
		{"nvls single domain", collectiveOp(OpAllReduce, 8, 1<<24), nvlsTopo, PlanOptions{}, AlgoNVLS},
		{"small latency-bound", collectiveOp(OpAllReduce, 8, 1<<15), plainTopo, PlanOptions{}, AlgoDoubleTree},
		{"large pow2", collectiveOp(OpAllReduce, 8, 1<<24), plainTopo, PlanOptions{}, AlgoPATAllReduce},
		{"explicit dual ring", collectiveOp(OpAllReduce, 8, 1<<24), plainTopo, PlanOptions{Channels: 4}, "dual-ring"},
		{"non-pow2 large", collectiveOp(OpAllReduce, 6, 1<<24), plain6, PlanOptions{}, "ring-allreduce"},
		{"allgather pow2", collectiveOp(OpAllGather, 8, 1<<15), plainTopo, PlanOptions{}, AlgoPATAllGather},
		{"allgather non-pow2", collectiveOp(OpAllGather, 6, 1<<15), smallTestTopology(6), PlanOptions{}, "ring-allgather"},
		{"reducescatter pow2", collectiveOp(OpReduceScatter, 8, 1<<15), plainTopo, PlanOptions{}, AlgoPATReduceScatter},
		{"reducescatter non-pow2", collectiveOp(OpReduceScatter, 6, 1<<15), smallTestTopology(6), PlanOptions{}, "ring-reducescatter"},
		{"alltoall single rack", collectiveOp(OpAllToAll, 6, 1<<15), smallTestTopology(6), PlanOptions{}, AlgoPairwiseAllToAll},
		{"alltoall multi rack", collectiveOp(OpAllToAll, 8, 1<<15), multiTopo, PlanOptions{}, AlgoHierarchicalAllToAll},
		{"hier nvls", collectiveOp(OpAllReduce, 8, 1<<24), multiTopo, PlanOptions{}, AlgoHierarchicalNVLS},
		{"permute", collectiveOp(OpCollectivePermute, 6, 4096), smallTestTopology(6), PlanOptions{}, AlgoCollectivePermute},
	}
	for _, tc := range cases {
		got, err := s.Select(tc.op, tc.topo, tc.opts)
		if err != nil {
			t.Fatalf("%s: Select: %v", tc.name, err)
		}
		if got != tc.want {
			t.Fatalf("%s: selected %q, want %q", tc.name, got, tc.want)
		}
		plan, err := s.Plan(tc.op, tc.topo, tc.opts)
		if err != nil {
			t.Fatalf("%s: Plan(%s): %v", tc.name, got, err)
		}
		requireValidPlan(t, plan)
		if plan.Metadata["selected_by"] != "heuristic" || plan.Metadata["selection_reason"] == "" {
			t.Fatalf("%s: heuristic metadata missing: %v", tc.name, plan.Metadata)
		}
		autoName, err := SelectCollectiveAlgorithm(tc.op, tc.topo, tc.opts)
		if err != nil || autoName != tc.want {
			t.Fatalf("%s: SelectCollectiveAlgorithm = %q, %v", tc.name, autoName, err)
		}
	}
	bcast := collectiveOp(OpBroadcast, 4, 1024)
	if _, err := s.Select(bcast, smallTestTopology(4), PlanOptions{}); err == nil {
		t.Fatal("expected unsupported heuristic kind error")
	}
	if _, err := PlanCollectiveHeuristic(bcast, smallTestTopology(4)); err == nil {
		t.Fatal("expected unsupported heuristic plan error")
	}
}
