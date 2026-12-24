package collectives

import (
	"fmt"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// HalvingDoublingAllGatherPlanner plans recursive halving-doubling AllGather.
type HalvingDoublingAllGatherPlanner struct{}

// NewHalvingDoublingAllGatherPlanner returns an HD AllGather planner.
func NewHalvingDoublingAllGatherPlanner() *HalvingDoublingAllGatherPlanner {
	return &HalvingDoublingAllGatherPlanner{}
}

func (p *HalvingDoublingAllGatherPlanner) Name() string { return "halving-doubling-allgather" }

func (p *HalvingDoublingAllGatherPlanner) SupportedKinds() []OpKind { return []OpKind{OpAllGather} }

func (p *HalvingDoublingAllGatherPlanner) Supports(kind OpKind) bool { return kind == OpAllGather }

func (p *HalvingDoublingAllGatherPlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpAllGather {
		return nil, fmt.Errorf("halving-doubling AllGather planner only supports %s, got %s", OpAllGather, op.Kind)
	}
	ctx, err := ResolveContext(op, topo, opts)
	if err != nil {
		return nil, err
	}
	order, err := ringOrderForContext(ctx)
	if err != nil {
		return nil, err
	}
	return buildHDCollectivePlan(ctx, order, OpAllGather), nil
}

// HalvingDoublingReduceScatterPlanner plans recursive halving-doubling
// ReduceScatter.
type HalvingDoublingReduceScatterPlanner struct{}

// NewHalvingDoublingReduceScatterPlanner returns an HD ReduceScatter planner.
func NewHalvingDoublingReduceScatterPlanner() *HalvingDoublingReduceScatterPlanner {
	return &HalvingDoublingReduceScatterPlanner{}
}

func (p *HalvingDoublingReduceScatterPlanner) Name() string {
	return "halving-doubling-reducescatter"
}

func (p *HalvingDoublingReduceScatterPlanner) SupportedKinds() []OpKind {
	return []OpKind{OpReduceScatter}
}

func (p *HalvingDoublingReduceScatterPlanner) Supports(kind OpKind) bool {
	return kind == OpReduceScatter
}

func (p *HalvingDoublingReduceScatterPlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpReduceScatter {
		return nil, fmt.Errorf("halving-doubling ReduceScatter planner only supports %s, got %s", OpReduceScatter, op.Kind)
	}
	ctx, err := ResolveContext(op, topo, opts)
	if err != nil {
		return nil, err
	}
	ctx.Op.Reduction = NormalizeReduction(ctx.Op.Reduction)
	order, err := ringOrderForContext(ctx)
	if err != nil {
		return nil, err
	}
	return buildHDCollectivePlan(ctx, order, OpReduceScatter), nil
}

// buildHDCollectivePlan builds a single-pass HD AllGather or ReduceScatter.
// The virtual rank space is the next power of two; extra virtual ranks fold
// onto physical ranks by modulo so non-power-of-two groups remain supported.
func buildHDCollectivePlan(ctx *PlanContext, order *RingOrder, kind OpKind) *AlgoPlan {
	phase := PhaseAllGather
	flowKind := "hd-gather-send"
	collective := "allgather"
	if kind == OpReduceScatter {
		phase = PhaseReduceScatter
		flowKind = "hd-reduce-send"
		collective = "reducescatter"
	}
	P := ctx.P
	Q := HDVirtualRankCount(P)
	L := Log2Int(Q)
	plan := ctx.NewPlan(AlgoHalvingDoubling)
	plan.RingOrder = append([]int(nil), order.Ranks...)
	plan.Slices = Q
	plan.Metadata["collective"] = collective
	plan.Metadata["folded"] = fmt.Sprintf("%t", Q != P)
	plan.Metadata["folded_ranks"] = fmt.Sprintf("%d", P)
	plan.Metadata["virtual_ranks"] = fmt.Sprintf("%d", Q)
	plan.Metadata["padding_ranks"] = fmt.Sprintf("%d", Q-P)
	plan.Metadata["physical_slices"] = fmt.Sprintf("%d", P)
	plan.Metadata["log_ranks"] = fmt.Sprintf("%d", L)
	if P <= 1 {
		FinalizePlan(plan)
		plan.Metadata["slice_unit_bytes"] = fmt.Sprintf("%g", ctx.Bytes)
		plan.Notes = append(plan.Notes, "single-rank halving-doubling pass is a no-op")
		return plan
	}
	pos := orderPositions(ctx, order)
	fold := FoldedRankMap(P)
	chunkUnit := ctx.Bytes / float64(Q)
	addRound := func(k int) {
		bit := 1 << k
		transfers := make([]FlowTransfer, 0, Q)
		for v := 0; v < Q; v++ {
			partner := v ^ bit
			srcPos := pos[fold[v]]
			dstPos := pos[fold[partner]]
			if srcPos == dstPos {
				continue
			}
			start := 0
			if kind == OpAllGather {
				start = v & ^(bit - 1)
			} else {
				start = partner & ^(bit - 1)
			}
			chunk := float64(bit) * chunkUnit
			t := ctx.Flow(phase, flowKind, srcPos, dstPos, chunk, 0)
			t.SliceStart = start
			t.SliceCount = bit
			t.SliceIndexBase = 0
			t.Tag = fmt.Sprintf("hd-%s-k%d", collective, k)
			transfers = append(transfers, t)
		}
		if len(transfers) > 0 {
			plan.AddRound(phase, transfers)
		}
	}
	if kind == OpAllGather {
		for k := 0; k < L; k++ {
			addRound(k)
		}
	} else {
		for k := L - 1; k >= 0; k-- {
			addRound(k)
		}
	}
	FinalizePlan(plan)
	plan.Metadata["slice_unit_bytes"] = fmt.Sprintf("%g", chunkUnit)
	plan.Metadata["traffic_model"] = "(Q-1)/Q*bytes per virtual rank per pass"
	plan.Notes = append(plan.Notes, fmt.Sprintf("halving-doubling %s: %d ranks on %d virtual ranks, %d rounds", collective, P, Q, len(plan.Rounds)))
	return plan
}

// PlanHalvingDoublingAllGather is a convenience wrapper for HD AllGather.
func PlanHalvingDoublingAllGather(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewHalvingDoublingAllGatherPlanner().Plan(op, topo, o)
}

// PlanHalvingDoublingReduceScatter is a convenience wrapper for HD
// ReduceScatter.
func PlanHalvingDoublingReduceScatter(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewHalvingDoublingReduceScatterPlanner().Plan(op, topo, o)
}

// HalvingDoublingPlanners returns the halving-doubling family planners.
func HalvingDoublingPlanners() []CollectivePlanner {
	return []CollectivePlanner{
		NewHalvingDoublingPlanner(),
		NewHalvingDoublingAllGatherPlanner(),
		NewHalvingDoublingReduceScatterPlanner(),
	}
}
