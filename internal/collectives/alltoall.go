package collectives

import (
	"fmt"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// Algorithm and phase names for All-to-All collectives.
const (
	AlgoPairwiseAllToAll = "pairwise-alltoall"
	PhaseAllToAll        = "all-to-all"
)

// PairwiseAllToAllPlanner plans a dense uniform All-to-All as P-1 pairwise
// shift rounds. Every rank sends one bytes/P slice per peer, covering all
// destinations exactly once with perfect symmetry and no self transfers.
type PairwiseAllToAllPlanner struct{}

// NewPairwiseAllToAllPlanner returns a pairwise shift All-to-All planner.
func NewPairwiseAllToAllPlanner() *PairwiseAllToAllPlanner { return &PairwiseAllToAllPlanner{} }

func (p *PairwiseAllToAllPlanner) Name() string { return AlgoPairwiseAllToAll }

func (p *PairwiseAllToAllPlanner) SupportedKinds() []OpKind { return []OpKind{OpAllToAll} }

func (p *PairwiseAllToAllPlanner) Supports(kind OpKind) bool { return kind == OpAllToAll }

func (p *PairwiseAllToAllPlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpAllToAll {
		return nil, fmt.Errorf("pairwise-alltoall planner only supports %s, got %s", OpAllToAll, op.Kind)
	}
	ctx, err := ResolveContext(op, topo, opts)
	if err != nil {
		return nil, err
	}
	return BuildPairwiseAllToAllPlan(ctx), nil
}

// BuildPairwiseAllToAllPlan builds the shift schedule for a resolved context.
func BuildPairwiseAllToAllPlan(ctx *PlanContext) *AlgoPlan {
	P := ctx.P
	plan := ctx.NewPlan(AlgoPairwiseAllToAll)
	plan.Slices = P
	chunk := ctx.Bytes / float64(P)
	plan.Metadata["collective"] = "all_to_all"
	plan.Metadata["schedule"] = "pairwise-shift"
	plan.Metadata["shift_rounds"] = fmt.Sprintf("%d", maxInt(P-1, 0))
	plan.Metadata["slice_bytes"] = fmt.Sprintf("%g", chunk)
	if P <= 1 {
		FinalizePlan(plan)
		plan.Metadata["traffic_model"] = "single-rank no-op"
		plan.Notes = append(plan.Notes, "single-rank pairwise All-to-All is a no-op")
		return plan
	}
	for shift := 1; shift < P; shift++ {
		transfers := make([]FlowTransfer, 0, P)
		for src := 0; src < P; src++ {
			dst := (src + shift) % P
			t := ctx.Flow(PhaseAllToAll, "a2a-send", src, dst, chunk, 0)
			t.SliceStart = dst
			t.SliceCount = 1
			t.SliceIndexBase = 0
			t.Tag = fmt.Sprintf("a2a-shift-%d", shift)
			t.Direction = 1
			transfers = append(transfers, t)
		}
		plan.AddRound(PhaseAllToAll, transfers)
	}
	FinalizePlan(plan)
	plan.Metadata["traffic_model"] = "(P-1)/P*bytes sent and received per rank over P-1 shift rounds"
	plan.Notes = append(plan.Notes, fmt.Sprintf("pairwise shift All-to-All: %d ranks, %d rounds, %d transfers", P, len(plan.Rounds), plan.TransferCount()))
	return plan
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// PlanPairwiseAllToAll is a convenience wrapper for Pairwise Shift All-to-All.
func PlanPairwiseAllToAll(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewPairwiseAllToAllPlanner().Plan(op, topo, o)
}
