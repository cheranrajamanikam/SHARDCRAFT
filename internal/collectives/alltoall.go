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
// An optional PlanOptions.Demand matrix scales each source->destination slice
// for skewed MoE token dispatch.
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
	if opts.Demand != nil {
		scale, _, err := validateAllToAllDemand(ctx, opts)
		if err != nil {
			return nil, err
		}
		return buildPairwiseAllToAllPlan(ctx, opts.Demand, scale), nil
	}
	return BuildPairwiseAllToAllPlan(ctx), nil
}

func validateAllToAllDemand(ctx *PlanContext, opts PlanOptions) (float64, float64, error) {
	d := opts.Demand
	if err := d.Validate(); err != nil {
		return 0, 0, err
	}
	if d.Rows != ctx.P || d.Cols != ctx.P {
		return 0, 0, fmt.Errorf("demand matrix is %dx%d but All-to-All has %d ranks", d.Rows, d.Cols, ctx.P)
	}
	scale := opts.DemandScale
	if scale == 0 {
		scale = 1
	}
	if !finitePositive(scale) {
		return 0, 0, fmt.Errorf("demand scale must be positive and finite, got %v", scale)
	}
	total := 0.0
	for i := 0; i < ctx.P; i++ {
		for j := 0; j < ctx.P; j++ {
			if i != j {
				total += d.At(i, j) * scale
			}
		}
	}
	if !finitePositive(total) {
		return 0, 0, fmt.Errorf("demand matrix has no positive off-diagonal payload")
	}
	return scale, total, nil
}

// BuildPairwiseAllToAllPlan builds the uniform shift schedule.
func BuildPairwiseAllToAllPlan(ctx *PlanContext) *AlgoPlan {
	return buildPairwiseAllToAllPlan(ctx, nil, 1)
}

func buildPairwiseAllToAllPlan(ctx *PlanContext, demand *DemandMatrix, demandScale float64) *AlgoPlan {
	P := ctx.P
	plan := ctx.NewPlan(AlgoPairwiseAllToAll)
	plan.Slices = P
	chunk := ctx.Bytes / float64(P)
	plan.Metadata["collective"] = "all_to_all"
	plan.Metadata["schedule"] = "pairwise-shift"
	plan.Metadata["shift_rounds"] = fmt.Sprintf("%d", maxInt(P-1, 0))
	plan.Metadata["slice_bytes"] = fmt.Sprintf("%g", chunk)
	if demand != nil {
		demandFull := demand.Total() * demandScale
		networkBytes := 0.0
		for i := 0; i < P; i++ {
			for j := 0; j < P; j++ {
				if i != j {
					networkBytes += demand.At(i, j) * demandScale
				}
			}
		}
		plan.Op.Bytes = networkBytes
		chunk = networkBytes / float64(P*maxInt(P-1, 1))
		plan.Metadata["slice_bytes"] = fmt.Sprintf("%g", chunk)
		plan.Metadata["demand_matrix"] = "true"
		plan.Metadata["demand_kind"] = demand.Kind
		plan.Metadata["demand_total_bytes"] = fmt.Sprintf("%g", demandFull)
		plan.Metadata["network_bytes"] = fmt.Sprintf("%g", networkBytes)
		plan.Metadata["demand_scale"] = fmt.Sprintf("%g", demandScale)
	}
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
			payload := chunk
			if demand != nil {
				payload = demand.At(src, dst) * demandScale
			}
			if payload <= 0 {
				continue
			}
			t := ctx.Flow(PhaseAllToAll, "a2a-send", src, dst, payload, 0)
			t.SliceStart = dst
			t.SliceCount = 1
			t.SliceIndexBase = 0
			t.Tag = fmt.Sprintf("a2a-shift-%d", shift)
			t.Direction = 1
			transfers = append(transfers, t)
		}
		if len(transfers) > 0 {
			plan.AddRound(PhaseAllToAll, transfers)
		}
	}
	FinalizePlan(plan)
	if demand != nil {
		plan.Metadata["traffic_model"] = "per-pair demand matrix weighted shift rounds; sender/receiver symmetry depends on matrix"
		plan.Notes = append(plan.Notes, fmt.Sprintf("pairwise shift All-to-All with %s demand: %d ranks, %d rounds, %d transfers", demand.Kind, P, len(plan.Rounds), plan.TransferCount()))
	} else {
		plan.Metadata["traffic_model"] = "(P-1)/P*bytes sent and received per rank over P-1 shift rounds"
		plan.Notes = append(plan.Notes, fmt.Sprintf("pairwise shift All-to-All: %d ranks, %d rounds, %d transfers", P, len(plan.Rounds), plan.TransferCount()))
	}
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
