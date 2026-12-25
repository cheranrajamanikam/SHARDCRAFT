package collectives

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

func TestBalancedBinaryTreeBuilder(t *testing.T) {
	topo := smallTestTopology(8)
	tree, err := BuildBalancedBinaryTree(topo, []int{0, 1, 2, 3, 4, 5, 6, 7}, nil, TreeOptions{ID: "tree-a", OrderMode: "given"})
	if err != nil {
		t.Fatalf("BuildBalancedBinaryTree: %v", err)
	}
	if tree.NumNodes() != 8 || len(tree.Edges) != 7 {
		t.Fatalf("nodes=%d edges=%d, want 8 and 7", tree.NumNodes(), len(tree.Edges))
	}
	for pos := 0; pos < 8; pos++ {
		if len(tree.Children[pos]) > 2 {
			t.Fatalf("node %d has %d children, binary tree max is 2", pos, len(tree.Children[pos]))
		}
		if pos != tree.RootPos && tree.Parent[pos] < 0 {
			t.Fatalf("non-root node %d has no parent", pos)
		}
	}
	sum := 0
	for _, level := range tree.Levels {
		sum += len(level)
	}
	if sum != 8 {
		t.Fatalf("levels cover %d nodes, want 8", sum)
	}
	if tree.Height != 3 {
		t.Fatalf("height = %d, want 3", tree.Height)
	}
	if tree.MaxHops != 2 {
		t.Fatalf("max hops = %d, want 2", tree.MaxHops)
	}
}

func TestDoubleBinaryTreeConcurrencyAndLinkDisjointness(t *testing.T) {
	topo := smallTestTopology(8)
	bytes := float64(1 << 16)
	op := collectiveOp(OpAllReduce, 8, bytes)
	plan, err := PlanDoubleBinaryTreeAllReduce(op, topo)
	if err != nil {
		t.Fatalf("PlanDoubleBinaryTreeAllReduce: %v", err)
	}
	rep := requireValidPlan(t, plan)
	if plan.TotalRounds() != 6 {
		t.Fatalf("rounds = %d, want 6", plan.TotalRounds())
	}
	if len(plan.Phases) != 2 || plan.Phases[0] != PhaseTreeReduce || plan.Phases[1] != PhaseTreeBroadcast {
		t.Fatalf("phases = %v", plan.Phases)
	}
	if plan.Metadata["link_disjoint"] != "true" || plan.Metadata["tree_link_overlap"] != "0" {
		t.Fatalf("expected link-disjoint double tree, got overlap=%s disjoint=%s",
			plan.Metadata["tree_link_overlap"], plan.Metadata["link_disjoint"])
	}
	treeA, treeB, err := BuildDoubleBinaryTrees(topo, op.Ranks, nil, topology.MetricLatency)
	if err != nil {
		t.Fatalf("BuildDoubleBinaryTrees: %v", err)
	}
	if overlap := LinkOverlap(treeA, treeB); overlap != 0 {
		t.Fatalf("tree link overlap = %d, want 0", overlap)
	}
	if treeA.RootRank == treeB.RootRank {
		t.Fatalf("double tree roots should differ, both are %d", treeA.RootRank)
	}
	for _, round := range plan.Rounds {
		treeALinks := map[string]bool{}
		treeBLinks := map[string]bool{}
		channels := map[int]int{}
		for _, f := range round.Transfers {
			channels[f.Channel]++
			requireNear(t, "tree half payload", f.Bytes, bytes/2, 1e-9)
			target := treeALinks
			if f.Channel == 1 {
				target = treeBLinks
			}
			for _, l := range f.Links {
				target[l] = true
			}
		}
		if channels[0] == 0 || channels[1] == 0 {
			t.Fatalf("round %d is not concurrent across both trees: %v", round.Index, channels)
		}
		for l := range treeALinks {
			if treeBLinks[l] {
				t.Fatalf("round %d shares physical link %s across trees", round.Index, l)
			}
		}
	}
	if len(rep.Warnings) != 0 {
		t.Fatalf("unexpected validation warnings: %v", rep.Warnings)
	}
}

func lineTestTopology(n int) *topology.TopologyGraph {
	g := &topology.TopologyGraph{Name: "test-line", Kind: topology.TopologyKindCustom}
	for i := 0; i < n; i++ {
		id := "line-" + itoa(i)
		g.Devices = append(g.Devices, &topology.ChipNode{ID: id, Name: id, Index: i})
		if i > 0 {
			prev := "line-" + itoa(i-1)
			g.Links = append(g.Links, &topology.PhysicalLink{
				ID:           prev + "--" + id,
				Src:          prev,
				Dst:          id,
				Kind:         topology.LinkKindICI,
				BandwidthGBs: 200,
				LatencyNs:    150,
			})
		}
	}
	return g
}

func TestDoubleBinaryTreeFallbackAndErrors(t *testing.T) {
	topo := lineTestTopology(6)
	plan, err := PlanDoubleBinaryTreeAllReduce(collectiveOp(OpAllReduce, 6, 8192), topo)
	if err != nil {
		t.Fatalf("line topology double tree: %v", err)
	}
	requireValidPlan(t, plan)
	if plan.Metadata["link_disjoint"] != "false" {
		t.Fatalf("line topology should report link overlap, got %q", plan.Metadata["link_disjoint"])
	}
	op := collectiveOp(OpAllGather, 6, 8192)
	if _, err := NewDoubleBinaryTreePlanner().Plan(op, topo, PlanOptions{}); err == nil {
		t.Fatal("expected wrong-kind error")
	}
}
