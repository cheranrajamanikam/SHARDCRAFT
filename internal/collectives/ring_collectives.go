package collectives

import (
	"fmt"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// buildRingPassPlan builds a single-phase ring (AllGather or ReduceScatter):
// P-1 rounds where position i sends chunk (i-k mod P) to position i+1.
func buildRingPassPlan(ctx *PlanContext, order *RingOrder, kind OpKind) *AlgoPlan {
	algo := AlgoRing
	phase := PhaseAllGather
	flowKind := "gather-send"
	kindLabel := "ring-allgather"
	if kind == OpReduceScatter {
		phase = PhaseReduceScatter
		flowKind = "reduce-send"
		kindLabel = "ring-reducescatter"
	}
	plan := ctx.NewPlan(algo)
	plan.RingOrder = append([]int(nil), order.Ranks...)
	plan.Metadata["collective"] = kindLabel
	P := ctx.P
	plan.Slices = P
	if P <= 1 {
		FinalizePlan(plan)
		plan.Metadata["slice_bytes"] = fmt.Sprintf("%g", ctx.Bytes)
		plan.Notes = append(plan.Notes, "single-rank pass is a no-op")
		return plan
	}
	slice := ringSliceBytes(ctx.Bytes, P)
	pos := orderPositions(ctx, order)
	for k := 0; k < P-1; k++ {
		transfers := make([]FlowTransfer, 0, P)
		for i := 0; i < P; i++ {
			chunk := ((i-k)%P + P) % P
			t := ctx.Flow(phase, flowKind, pos[i], pos[(i+1)%P], slice, 0)
			t.SliceStart = chunk
			t.SliceCount = 1
			t.Tag = fmt.Sprintf("chunk-%d", chunk)
			t.Direction = 1
			transfers = append(transfers, t)
		}
		plan.AddRound(phase, transfers)
	}
	FinalizePlan(plan)
	plan.Metadata["slice_bytes"] = fmt.Sprintf("%g", slice)
	plan.Metadata["ring_edges"] = fmt.Sprintf("%d", P)
	plan.Metadata["traffic_model"] = "(P-1)/P*bytes per rank"
	plan.Notes = append(plan.Notes, fmt.Sprintf("%s ring over %d ranks: %d rounds", kindLabel, P, len(plan.Rounds)))
	return plan
}

// RingAllGatherPlanner plans ring AllGather.
type RingAllGatherPlanner struct{}

// NewRingAllGatherPlanner returns a ring AllGather planner.
func NewRingAllGatherPlanner() *RingAllGatherPlanner { return &RingAllGatherPlanner{} }

func (p *RingAllGatherPlanner) Name() string { return "ring-allgather" }

func (p *RingAllGatherPlanner) SupportedKinds() []OpKind { return []OpKind{OpAllGather} }

func (p *RingAllGatherPlanner) Supports(kind OpKind) bool { return kind == OpAllGather }

func (p *RingAllGatherPlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpAllGather {
		return nil, fmt.Errorf("ring-allgather planner only supports %s, got %s", OpAllGather, op.Kind)
	}
	ctx, err := ResolveContext(op, topo, opts)
	if err != nil {
		return nil, err
	}
	order, err := ringOrderForContext(ctx)
	if err != nil {
		return nil, err
	}
	return buildRingPassPlan(ctx, order, OpAllGather), nil
}

// RingReduceScatterPlanner plans ring ReduceScatter.
type RingReduceScatterPlanner struct{}

// NewRingReduceScatterPlanner returns a ring ReduceScatter planner.
func NewRingReduceScatterPlanner() *RingReduceScatterPlanner { return &RingReduceScatterPlanner{} }

func (p *RingReduceScatterPlanner) Name() string { return "ring-reducescatter" }

func (p *RingReduceScatterPlanner) SupportedKinds() []OpKind { return []OpKind{OpReduceScatter} }

func (p *RingReduceScatterPlanner) Supports(kind OpKind) bool { return kind == OpReduceScatter }

func (p *RingReduceScatterPlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpReduceScatter {
		return nil, fmt.Errorf("ring-reducescatter planner only supports %s, got %s", OpReduceScatter, op.Kind)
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
	return buildRingPassPlan(ctx, order, OpReduceScatter), nil
}

// PlanRingAllGather is a convenience wrapper around the ring AllGather planner.
func PlanRingAllGather(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewRingAllGatherPlanner().Plan(op, topo, o)
}

// PlanRingReduceScatter is a convenience wrapper around the ring RS planner.
func PlanRingReduceScatter(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewRingReduceScatterPlanner().Plan(op, topo, o)
}

// RingPlanners returns the ring family planners.
func RingPlanners() []CollectivePlanner {
	return []CollectivePlanner{
		NewRingAllReducePlanner(),
		NewRingAllGatherPlanner(),
		NewRingReduceScatterPlanner(),
	}
}
