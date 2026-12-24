package collectives

import (
	"fmt"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// DualRingPlanner plans multi-channel bidirectional dual-ring pipelined
// collectives. Even channels rotate clockwise, odd channels counter-clockwise;
// all channels advance concurrently in every round.
type DualRingPlanner struct{}

// NewDualRingPlanner returns a dual-ring planner.
func NewDualRingPlanner() *DualRingPlanner { return &DualRingPlanner{} }

func (p *DualRingPlanner) Name() string { return "dual-ring" }

func (p *DualRingPlanner) SupportedKinds() []OpKind {
	return []OpKind{OpAllReduce, OpAllGather, OpReduceScatter}
}

func (p *DualRingPlanner) Supports(kind OpKind) bool {
	switch kind {
	case OpAllReduce, OpAllGather, OpReduceScatter:
		return true
	}
	return false
}

func normalizeDualChannels(c int) int {
	if c < 2 {
		c = 2
	}
	if c%2 == 1 {
		c++
	}
	return c
}

// BuildDualRingPlan constructs a dual-ring plan for the requested kind.
func BuildDualRingPlan(ctx *PlanContext, order *RingOrder, kind OpKind, channels int) (*AlgoPlan, error) {
	channels = normalizeDualChannels(channels)
	plan := ctx.NewPlan(AlgoRingDual)
	plan.Channels = channels
	plan.RingOrder = append([]int(nil), order.Ranks...)
	P := ctx.P
	plan.Slices = P * channels
	plan.Metadata["channels"] = fmt.Sprintf("%d", channels)
	plan.Metadata["channel_parallel"] = "true"
	plan.Metadata["bidirectional"] = "true"
	plan.Metadata["collective"] = string(kind)
	if P <= 1 {
		FinalizePlan(plan)
		plan.Metadata["slice_bytes"] = fmt.Sprintf("%g", ctx.Bytes/float64(channels))
		plan.Notes = append(plan.Notes, "single-rank dual ring is a no-op")
		return plan, nil
	}
	slice := ctx.Bytes / float64(P*channels)
	plan.Metadata["slice_bytes"] = fmt.Sprintf("%g", slice)
	pos := orderPositions(ctx, order)
	dirs := make([]int, channels)
	for c := 0; c < channels; c++ {
		if c%2 == 0 {
			dirs[c] = 1
		} else {
			dirs[c] = -1
		}
	}
	appendPhase := func(phase, flowKind string) {
		for k := 0; k < P-1; k++ {
			transfers := make([]FlowTransfer, 0, P*channels)
			for c := 0; c < channels; c++ {
				dir := dirs[c]
				for i := 0; i < P; i++ {
					chunk := ((i-dir*k)%P + P) % P
					dst := (i + dir + P) % P
					t := ctx.Flow(phase, flowKind, pos[i], pos[dst], slice, c)
					t.SliceStart = chunk
					t.SliceCount = 1
					t.SliceIndexBase = c * P
					t.Tag = fmt.Sprintf("ch%d-chunk-%d", c, chunk)
					t.Direction = dir
					transfers = append(transfers, t)
				}
			}
			plan.AddRound(phase, transfers)
		}
	}
	switch kind {
	case OpAllReduce:
		appendPhase(PhaseReduceScatter, "reduce-send")
		appendPhase(PhaseAllGather, "gather-send")
	case OpAllGather:
		appendPhase(PhaseAllGather, "gather-send")
	case OpReduceScatter:
		appendPhase(PhaseReduceScatter, "reduce-send")
	default:
		return nil, fmt.Errorf("dual-ring planner does not support %s", kind)
	}
	FinalizePlan(plan)
	plan.Metadata["traffic_model"] = "2*(P-1)/P*bytes per rank across concurrent channels"
	plan.Notes = append(plan.Notes, fmt.Sprintf("dual ring: %d channels (%d cw / %d ccw), %d rounds", channels, channels/2, channels/2, len(plan.Rounds)))
	return plan, nil
}

// Plan plans a dual-ring collective.
func (p *DualRingPlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if !p.Supports(op.Kind) {
		return nil, fmt.Errorf("dual-ring planner does not support %s", op.Kind)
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
	return BuildDualRingPlan(ctx, order, op.Kind, opts.Channels)
}

// PlanDualRingAllReduce is a convenience wrapper for dual-ring AllReduce.
func PlanDualRingAllReduce(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewDualRingPlanner().Plan(op, topo, o)
}
