package collectives

import (
	"fmt"
	"math"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// Ring ordering directions and phase names shared by ring planners.
const (
	PhaseReduceScatter = "reduce-scatter"
	PhaseAllGather     = "all-gather"
	AlgoRing           = "ring"
	AlgoRingDual       = "ring-dual"
)

// RingAllReducePlanner plans classic ring AllReduce (reduce-scatter followed
// by all-gather over a Hamiltonian physical ring).
type RingAllReducePlanner struct{}

// NewRingAllReducePlanner returns a ring AllReduce planner.
func NewRingAllReducePlanner() *RingAllReducePlanner { return &RingAllReducePlanner{} }

func (p *RingAllReducePlanner) Name() string { return "ring-allreduce" }

func (p *RingAllReducePlanner) SupportedKinds() []OpKind { return []OpKind{OpAllReduce} }

func (p *RingAllReducePlanner) Supports(kind OpKind) bool { return kind == OpAllReduce }

func ringOrderForContext(ctx *PlanContext) (*RingOrder, error) {
	order, err := OrderRing(ctx.Topo, ctx.Ranks, ctx.Devices, RingOrderOptions{Metric: ctx.Options.Metric})
	if err != nil {
		return nil, err
	}
	if order.Source == "disconnected" {
		return nil, fmt.Errorf("ring cannot be formed: physical topology %q is disconnected across requested ranks", ctx.Topo.Name)
	}
	if ctx.Topo != nil {
		for i := 0; i < order.NumRanks(); i++ {
			route := ctx.Router.Route(order.Devices[i], order.Devices[(i+1)%order.NumRanks()])
			if !route.Reachable {
				return nil, fmt.Errorf("ring edge %s -> %s is unreachable", order.Devices[i], order.Devices[(i+1)%order.NumRanks()])
			}
		}
	}
	return order, nil
}

// orderPositions maps ring order positions to positions in ctx.Ranks.
func orderPositions(ctx *PlanContext, order *RingOrder) []int {
	pos := make([]int, len(order.Ranks))
	for i, r := range order.Ranks {
		pos[i] = ctx.RankPosition(r)
		if pos[i] < 0 {
			pos[i] = i
		}
	}
	return pos
}

// ringTruncate returns the truncated bytes for one slice of a P-way ring.
func ringSliceBytes(bytes float64, slices int) float64 {
	if slices <= 0 {
		return 0
	}
	return bytes / float64(slices)
}

// BuildRingAllReducePlan creates the ring AllReduce schedule on top of a
// resolved ring order.
func BuildRingAllReducePlan(ctx *PlanContext, order *RingOrder) *AlgoPlan {
	plan := ctx.NewPlan(AlgoRing)
	P := ctx.P
	plan.Slices = P
	plan.RingOrder = append([]int(nil), order.Ranks...)
	if P <= 1 {
		FinalizePlan(plan)
		plan.Metadata["slice_bytes"] = fmt.Sprintf("%g", ctx.Bytes)
		plan.Metadata["ring_edges"] = "0"
		plan.Notes = append(plan.Notes, "single-rank ring is a no-op")
		return plan
	}
	slice := ringSliceBytes(ctx.Bytes, P)
	pos := orderPositions(ctx, order)
	// Reduce-scatter: P-1 steps, each position sends chunk (i-k mod P) to i+1.
	for k := 0; k < P-1; k++ {
		transfers := make([]FlowTransfer, 0, P)
		for i := 0; i < P; i++ {
			chunk := ((i-k)%P + P) % P
			t := ctx.Flow(PhaseReduceScatter, "reduce-send", pos[i], pos[(i+1)%P], slice, 0)
			t.SliceStart = chunk
			t.SliceCount = 1
			t.Tag = fmt.Sprintf("chunk-%d", chunk)
			t.Direction = 1
			transfers = append(transfers, t)
		}
		plan.AddRound(PhaseReduceScatter, transfers)
	}
	// All-gather: P-1 steps, each position sends chunk (i-k mod P) to i+1.
	for k := 0; k < P-1; k++ {
		transfers := make([]FlowTransfer, 0, P)
		for i := 0; i < P; i++ {
			chunk := ((i-k)%P + P) % P
			t := ctx.Flow(PhaseAllGather, "gather-send", pos[i], pos[(i+1)%P], slice, 0)
			t.SliceStart = chunk
			t.SliceCount = 1
			t.Tag = fmt.Sprintf("chunk-%d", chunk)
			t.Direction = 1
			transfers = append(transfers, t)
		}
		plan.AddRound(PhaseAllGather, transfers)
	}
	FinalizePlan(plan)
	plan.Metadata["slice_bytes"] = fmt.Sprintf("%g", slice)
	plan.Metadata["ring_edges"] = fmt.Sprintf("%d", P)
	plan.Metadata["traffic_model"] = "2*(P-1)/P*bytes per rank"
	plan.Notes = append(plan.Notes, fmt.Sprintf("ring over %d ranks: %d rounds, %d transfers", P, len(plan.Rounds), plan.TransferCount()))
	return plan
}

// Plan plans a ring AllReduce.
func (p *RingAllReducePlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpAllReduce {
		return nil, fmt.Errorf("ring-allreduce planner only supports %s, got %s", OpAllReduce, op.Kind)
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
	return BuildRingAllReducePlan(ctx, order), nil
}

// PlanRingAllReduce is a convenience wrapper around the ring planner.
func PlanRingAllReduce(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewRingAllReducePlanner().Plan(op, topo, o)
}

// ExpectedRingTrafficBytes returns the ideal per-rank bytes sent (and
// received) for a ring-style collective.
func ExpectedRingTrafficBytes(kind OpKind, bytes float64, ranks int) float64 {
	if ranks <= 1 {
		return 0
	}
	frac := float64(ranks-1) / float64(ranks)
	switch kind {
	case OpAllReduce:
		return 2 * frac * bytes
	case OpAllGather, OpReduceScatter, OpAllToAll:
		return frac * bytes
	}
	return 0
}

// RoundTripBytes is a small helper returning bytes moved by one full ring pass.
func RoundTripBytes(bytes float64, ranks int) float64 {
	if ranks <= 1 || math.IsNaN(bytes) {
		return 0
	}
	return 2 * float64(ranks-1) / float64(ranks) * bytes
}
