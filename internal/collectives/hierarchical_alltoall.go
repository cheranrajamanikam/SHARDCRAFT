package collectives

import (
	"fmt"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// AlgoHierarchicalAllToAll is the hierarchical rack-aware All-to-All planner.
const AlgoHierarchicalAllToAll = "hierarchical-alltoall"

// Phases emitted by the hierarchical All-to-All planner.
const (
	PhaseIntraGather   = "intra-gather"
	PhaseInterExchange = "inter-exchange"
	PhaseIntraScatter  = "intra-scatter"
)

// HierarchicalAllToAllPlanner gathers each rank's non-self chunks at its rack
// leader, exchanges aggregated bundles between rack leaders, then scatters
// received chunks back locally.
type HierarchicalAllToAllPlanner struct{}

// NewHierarchicalAllToAllPlanner returns a hierarchical All-to-All planner.
func NewHierarchicalAllToAllPlanner() *HierarchicalAllToAllPlanner {
	return &HierarchicalAllToAllPlanner{}
}

func (p *HierarchicalAllToAllPlanner) Name() string { return AlgoHierarchicalAllToAll }

func (p *HierarchicalAllToAllPlanner) SupportedKinds() []OpKind { return []OpKind{OpAllToAll} }

func (p *HierarchicalAllToAllPlanner) Supports(kind OpKind) bool { return kind == OpAllToAll }

func (p *HierarchicalAllToAllPlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpAllToAll {
		return nil, fmt.Errorf("hierarchical-alltoall planner only supports %s, got %s", OpAllToAll, op.Kind)
	}
	ctx, err := ResolveContext(op, topo, opts)
	if err != nil {
		return nil, err
	}
	return BuildHierarchicalAllToAllPlan(ctx), nil
}

// BuildHierarchicalAllToAllPlan builds the three-phase schedule.
func BuildHierarchicalAllToAllPlan(ctx *PlanContext) *AlgoPlan {
	P := ctx.P
	groups := GroupRanksByRack(ctx)
	R := len(groups)
	plan := ctx.NewPlan(AlgoHierarchicalAllToAll)
	plan.Slices = P
	plan.Metadata["collective"] = "all_to_all"
	plan.Metadata["schedule"] = "hierarchical-gather-exchange-scatter"
	plan.Metadata["groups"] = fmt.Sprintf("%d", R)
	plan.Metadata["local_slices"] = fmt.Sprintf("%d", P)
	groupDesc := make([]string, len(groups))
	for i, g := range groups {
		groupDesc[i] = fmt.Sprintf("%s:%d", g.ID, len(g.Positions))
	}
	plan.Metadata["rack_groups"] = strings.Join(groupDesc, ",")
	if P <= 1 {
		FinalizePlan(plan)
		plan.Metadata["traffic_model"] = "single-rank no-op"
		plan.Notes = append(plan.Notes, "single-rank hierarchical All-to-All is a no-op")
		return plan
	}
	localChunk := ctx.Bytes / float64(P)
	localNonSelf := ctx.Bytes * float64(P-1) / float64(P)
	plan.Metadata["slice_bytes"] = fmt.Sprintf("%g", localChunk)
	plan.Metadata["intra_gather_bytes_per_rank"] = fmt.Sprintf("%g", localNonSelf)
	plan.Metadata["intra_scatter_bytes_per_rank"] = fmt.Sprintf("%g", localNonSelf)

	// Phase 1: ranks hand every non-self chunk to their local rack leader.
	gather := make([]FlowTransfer, 0, P)
	for _, g := range groups {
		for _, pos := range g.Positions {
			if pos == g.LeaderPos {
				continue
			}
			t := ctx.Flow(PhaseIntraGather, "a2a-gather-to-leader", pos, g.LeaderPos, localNonSelf, 0)
			t.SliceCount = P - 1
			t.Tag = fmt.Sprintf("a2a-gather-%s-r%d", g.ID, ctx.Ranks[pos])
			gather = append(gather, t)
		}
	}
	if len(gather) > 0 {
		plan.AddRound(PhaseIntraGather, gather)
	}

	// Phase 2: rack leaders exchange all-to-all bundles using pairwise shifts.
	interRounds := 0
	for shift := 1; shift < R; shift++ {
		transfers := make([]FlowTransfer, 0, R)
		for gi := 0; gi < R; gi++ {
			gj := (gi + shift) % R
			srcGroup := groups[gi]
			dstGroup := groups[gj]
			bundle := localChunk * float64(len(srcGroup.Positions)*len(dstGroup.Positions))
			t := ctx.Flow(PhaseInterExchange, "a2a-inter-bundle", srcGroup.LeaderPos, dstGroup.LeaderPos, bundle, 0)
			t.SliceStart = gj
			t.SliceCount = len(dstGroup.Positions)
			t.Tag = fmt.Sprintf("a2a-inter-%s-to-%s-shift%d", srcGroup.ID, dstGroup.ID, shift)
			t.Direction = 1
			transfers = append(transfers, t)
		}
		if len(transfers) > 0 {
			plan.AddRound(PhaseInterExchange, transfers)
			interRounds++
		}
	}

	// Phase 3: leaders scatter received and locally gathered chunks back to
	// their local peers. The leader already retains its own destination chunk.
	scatter := make([]FlowTransfer, 0, P)
	for _, g := range groups {
		for _, pos := range g.Positions {
			if pos == g.LeaderPos {
				continue
			}
			t := ctx.Flow(PhaseIntraScatter, "a2a-leader-to-rank", g.LeaderPos, pos, localNonSelf, 0)
			t.SliceCount = P - 1
			t.Tag = fmt.Sprintf("a2a-scatter-%s-r%d", g.ID, ctx.Ranks[pos])
			scatter = append(scatter, t)
		}
	}
	if len(scatter) > 0 {
		plan.AddRound(PhaseIntraScatter, scatter)
	}
	FinalizePlan(plan)
	plan.Metadata["inter_rounds"] = fmt.Sprintf("%d", interRounds)
	plan.Metadata["traffic_model"] = "intra-rack gather/scatter plus (R-1) inter-rack leader shift rounds"
	plan.Notes = append(plan.Notes, fmt.Sprintf("hierarchical All-to-All: %d ranks, %d rack groups, %d inter rounds", P, R, interRounds))
	return plan
}

// PlanHierarchicalAllToAll is a convenience wrapper for hierarchical
// All-to-All.
func PlanHierarchicalAllToAll(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewHierarchicalAllToAllPlanner().Plan(op, topo, o)
}
