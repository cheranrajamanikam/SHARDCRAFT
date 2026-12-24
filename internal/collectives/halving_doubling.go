package collectives

import (
	"fmt"
	"strconv"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// AlgoHalvingDoubling is the recursive halving-doubling algorithm name.
const AlgoHalvingDoubling = "halving-doubling"

// HalvingDoublingPlanner plans recursive halving-doubling AllReduce.
type HalvingDoublingPlanner struct{}

// NewHalvingDoublingPlanner returns an HD AllReduce planner.
func NewHalvingDoublingPlanner() *HalvingDoublingPlanner { return &HalvingDoublingPlanner{} }

func (p *HalvingDoublingPlanner) Name() string { return "halving-doubling" }

func (p *HalvingDoublingPlanner) SupportedKinds() []OpKind { return []OpKind{OpAllReduce} }

func (p *HalvingDoublingPlanner) Supports(kind OpKind) bool { return kind == OpAllReduce }

// Plan plans a halving-doubling AllReduce. Power-of-two groups use the direct
// recursive schedule; other sizes fold onto the next power-of-two virtual group.
func (p *HalvingDoublingPlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpAllReduce {
		return nil, fmt.Errorf("halving-doubling AllReduce planner only supports %s, got %s", OpAllReduce, op.Kind)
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
	if !IsPowerOfTwo(ctx.P) {
		return buildFoldedHDAllReduce(ctx, order), nil
	}
	return buildHDAllReducePow2(ctx, order), nil
}

// buildHDAllReducePow2 builds the classic 2*log2(P) round schedule.
func buildHDAllReducePow2(ctx *PlanContext, order *RingOrder) *AlgoPlan {
	plan := ctx.NewPlan(AlgoHalvingDoubling)
	P := ctx.P
	plan.RingOrder = append([]int(nil), order.Ranks...)
	plan.Slices = P
	plan.Metadata["folded"] = "false"
	plan.Metadata["log_ranks"] = strconv.Itoa(Log2Int(P))
	if P <= 1 {
		FinalizePlan(plan)
		plan.Metadata["slice_unit_bytes"] = fmt.Sprintf("%g", ctx.Bytes)
		plan.Notes = append(plan.Notes, "single-rank halving-doubling is a no-op")
		return plan
	}
	L := Log2Int(P)
	pos := orderPositions(ctx, order)
	// Reduce-scatter: chunk bytes shrink geometrically.
	for k := 0; k < L; k++ {
		bit := 1 << k
		chunk := ctx.Bytes / float64(2*bit)
		slices := P / (2 * bit)
		transfers := make([]FlowTransfer, 0, P)
		for i := 0; i < P; i++ {
			partner := i ^ bit
			t := ctx.Flow(PhaseReduceScatter, "hd-reduce-send", pos[i], pos[partner], chunk, 0)
			t.SliceCount = slices
			t.SliceIndexBase = 0
			t.Tag = fmt.Sprintf("hd-rs-k%d", k)
			transfers = append(transfers, t)
		}
		plan.AddRound(PhaseReduceScatter, transfers)
	}
	// All-gather: mirror image with chunk sizes growing back.
	for k := L - 1; k >= 0; k-- {
		bit := 1 << k
		chunk := ctx.Bytes / float64(2*bit)
		slices := P / (2 * bit)
		transfers := make([]FlowTransfer, 0, P)
		for i := 0; i < P; i++ {
			partner := i ^ bit
			t := ctx.Flow(PhaseAllGather, "hd-gather-send", pos[i], pos[partner], chunk, 0)
			t.SliceCount = slices
			t.Tag = fmt.Sprintf("hd-ag-k%d", k)
			transfers = append(transfers, t)
		}
		plan.AddRound(PhaseAllGather, transfers)
	}
	FinalizePlan(plan)
	plan.Metadata["slice_unit_bytes"] = fmt.Sprintf("%g", ctx.Bytes/float64(P))
	plan.Metadata["traffic_model"] = "2*(1-1/P)*bytes per rank"
	plan.Notes = append(plan.Notes, fmt.Sprintf("halving-doubling AllReduce: %d ranks, %d rounds (%d reduce-scatter + %d all-gather)", P, len(plan.Rounds), L, L))
	return plan
}

// PlanHalvingDoublingAllReduce is a convenience wrapper for HD AllReduce.
func PlanHalvingDoublingAllReduce(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewHalvingDoublingPlanner().Plan(op, topo, o)
}
