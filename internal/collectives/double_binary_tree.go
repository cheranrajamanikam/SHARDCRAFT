package collectives

import (
	"fmt"
	"strconv"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// Phase names used by tree collectives.
const (
	PhaseTreeReduce    = "tree-reduce"
	PhaseTreeBroadcast = "tree-broadcast"
	AlgoDoubleTree     = "double-binary-tree"
)

// DoubleBinaryTreePlanner plans full-bandwidth AllReduce over two balanced
// binary trees. The tensor is split into two halves; one half flows up and
// down each tree concurrently, with the second tree attempting to route around
// the first tree's physical links.
type DoubleBinaryTreePlanner struct{}

// NewDoubleBinaryTreePlanner returns a double binary tree AllReduce planner.
func NewDoubleBinaryTreePlanner() *DoubleBinaryTreePlanner { return &DoubleBinaryTreePlanner{} }

func (p *DoubleBinaryTreePlanner) Name() string { return "double-binary-tree" }

func (p *DoubleBinaryTreePlanner) SupportedKinds() []OpKind { return []OpKind{OpAllReduce} }

func (p *DoubleBinaryTreePlanner) Supports(kind OpKind) bool { return kind == OpAllReduce }

func (p *DoubleBinaryTreePlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpAllReduce {
		return nil, fmt.Errorf("double-binary-tree AllReduce planner only supports %s, got %s", OpAllReduce, op.Kind)
	}
	ctx, err := ResolveContext(op, topo, opts)
	if err != nil {
		return nil, err
	}
	ctx.Op.Reduction = NormalizeReduction(ctx.Op.Reduction)
	if ctx.P <= 1 {
		plan := ctx.NewPlan(AlgoDoubleTree)
		plan.Channels = 2
		plan.Slices = 2
		FinalizePlan(plan)
		plan.Metadata["depth"] = "0"
		plan.Metadata["link_disjoint"] = "true"
		plan.Notes = append(plan.Notes, "single-rank double binary tree is a no-op")
		return plan, nil
	}
	treeA, treeB, err := BuildDoubleBinaryTrees(topo, ctx.Ranks, ctx.Devices, ctx.Options.Metric)
	if err != nil {
		return nil, err
	}
	return BuildDoubleBinaryTreePlan(ctx, treeA, treeB), nil
}

// BuildDoubleBinaryTrees builds the complementary pair of balanced binary
// trees over the physical fabric. Tree B reverses the rank order and routes
// around the link set claimed by tree A where the topology allows it.
func BuildDoubleBinaryTrees(topo *topology.TopologyGraph, ranks []int, devices []string, metric topology.RoutingMetric) (*BinaryTree, *BinaryTree, error) {
	if metric == "" {
		metric = topology.MetricLatency
	}
	treeA, err := BuildBalancedBinaryTree(topo, ranks, devices, TreeOptions{
		ID:        "tree-a",
		Metric:    metric,
		OrderMode: "locality",
	})
	if err != nil {
		return nil, nil, fmt.Errorf("build tree A: %w", err)
	}
	blocked := make(map[string]bool, len(treeA.LinkSet))
	for _, l := range treeA.LinkSet {
		blocked[l] = true
	}
	// Tree B reverses participant order so roots and parent/child pairings
	// differ from tree A, then avoids tree A's physical link set.
	revDevices := append([]string(nil), devices...)
	for i, j := 0, len(revDevices)-1; i < j; i, j = i+1, j-1 {
		revDevices[i], revDevices[j] = revDevices[j], revDevices[i]
	}
	// Build over the same participant order (passing reversed devices would
	// break the rank/device binding), so use the reverse order mode instead.
	treeB, err := BuildBalancedBinaryTree(topo, ranks, devices, TreeOptions{
		ID:         "tree-b",
		Metric:     metric,
		OrderMode:  "reverse",
		AvoidLinks: blocked,
	})
	if err != nil {
		return nil, nil, fmt.Errorf("build tree B: %w", err)
	}
	return treeA, treeB, nil
}

// BuildDoubleBinaryTreePlan emits the coupled up/down tree schedule.
func BuildDoubleBinaryTreePlan(ctx *PlanContext, treeA, treeB *BinaryTree) *AlgoPlan {
	plan := ctx.NewPlan(AlgoDoubleTree)
	P := ctx.P
	plan.Channels = 2
	plan.Slices = 2
	if P <= 1 {
		FinalizePlan(plan)
		return plan
	}
	half := ctx.Bytes / 2.0
	maxHeight := treeA.Height
	if treeB.Height > maxHeight {
		maxHeight = treeB.Height
	}
	appendRound := func(phase string, depth int, up bool) {
		transfers := make([]FlowTransfer, 0, 2*P)
		appendTree := func(tree *BinaryTree, channel int) {
			if depth > tree.Height {
				return
			}
			for _, pos := range tree.Levels[depth] {
				edge := tree.EdgeForChild(pos)
				if edge == nil {
					continue
				}
				var srcPos, dstPos int
				kind := "tree-up"
				dir := -1
				if up {
					srcPos, dstPos = edge.ChildPos, edge.ParentPos
				} else {
					srcPos, dstPos = edge.ParentPos, edge.ChildPos
					kind = "tree-down"
					dir = 1
				}
				t := ctx.Flow(phase, kind, srcPos, dstPos, half, channel)
				t.Links = append([]string(nil), edge.Links...)
				if up {
					for i, j := 0, len(t.Links)-1; i < j; i, j = i+1, j-1 {
						t.Links[i], t.Links[j] = t.Links[j], t.Links[i]
					}
				}
				t.Hops = edge.Hops
				t.LatencyNs = edge.LatencyNs
				t.SliceStart = channel
				t.SliceCount = 1
				t.Direction = dir
				t.Tag = fmt.Sprintf("%s-%s-d%d", tree.ID, kind, depth)
				transfers = append(transfers, t)
			}
		}
		appendTree(treeA, 0)
		appendTree(treeB, 1)
		if len(transfers) > 0 {
			plan.AddRound(phase, transfers)
		}
	}
	// Bottom-up reduction: leaves at the deepest level send first.
	for d := maxHeight; d >= 1; d-- {
		appendRound(PhaseTreeReduce, d, true)
	}
	// Top-down broadcast: root fans out one level per round.
	for d := 1; d <= maxHeight; d++ {
		appendRound(PhaseTreeBroadcast, d, false)
	}
	FinalizePlan(plan)
	overlap := LinkOverlap(treeA, treeB)
	plan.Metadata["tree_a_root_rank"] = strconv.Itoa(treeA.RootRank)
	plan.Metadata["tree_b_root_rank"] = strconv.Itoa(treeB.RootRank)
	plan.Metadata["depth"] = strconv.Itoa(maxHeight)
	plan.Metadata["tree_a_links"] = strconv.Itoa(len(treeA.LinkSet))
	plan.Metadata["tree_b_links"] = strconv.Itoa(len(treeB.LinkSet))
	plan.Metadata["tree_link_overlap"] = strconv.Itoa(overlap)
	plan.Metadata["link_disjoint"] = strconv.FormatBool(overlap == 0)
	plan.Metadata["payload_half_bytes"] = fmt.Sprintf("%g", half)
	plan.Metadata["traffic_model"] = "two concurrent balanced trees, half payload each, 2*height rounds"
	plan.Notes = append(plan.Notes, fmt.Sprintf("double binary tree: height %d, %d up + %d down rounds, link overlap %d", maxHeight, maxHeight, maxHeight, overlap))
	return plan
}

// PlanDoubleBinaryTreeAllReduce is a convenience wrapper for the double tree
// AllReduce planner.
func PlanDoubleBinaryTreeAllReduce(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewDoubleBinaryTreePlanner().Plan(op, topo, o)
}
