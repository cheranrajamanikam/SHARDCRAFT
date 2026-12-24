package collectives

import "github.com/cheranrajamanikam/shardcraft/internal/topology"

// PATReduceScatterPlanner plans the mirror-image PAT ReduceScatter without
// clobbering the slices a rank retains.
type PATReduceScatterPlanner struct{}

// NewPATReduceScatterPlanner returns a PAT ReduceScatter planner.
func NewPATReduceScatterPlanner() *PATReduceScatterPlanner { return &PATReduceScatterPlanner{} }

func (p *PATReduceScatterPlanner) Name() string { return AlgoPATReduceScatter }

func (p *PATReduceScatterPlanner) SupportedKinds() []OpKind {
	return []OpKind{OpReduceScatter}
}

func (p *PATReduceScatterPlanner) Supports(kind OpKind) bool { return kind == OpReduceScatter }

func (p *PATReduceScatterPlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	ctx, err := resolvePATContext(op, topo, opts, OpReduceScatter)
	if err != nil {
		return nil, err
	}
	return buildPATPlan(ctx, OpReduceScatter), nil
}

// PlanPATReduceScatter is a convenience wrapper for PAT ReduceScatter.
func PlanPATReduceScatter(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewPATReduceScatterPlanner().Plan(op, topo, o)
}

// PATPlanners returns the PAT family planners.
func PATPlanners() []CollectivePlanner {
	return []CollectivePlanner{
		NewPATAllReducePlanner(),
		NewPATAllGatherPlanner(),
		NewPATReduceScatterPlanner(),
	}
}
