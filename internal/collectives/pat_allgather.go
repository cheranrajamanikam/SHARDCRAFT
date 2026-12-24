package collectives

import "github.com/cheranrajamanikam/shardcraft/internal/topology"

// PATAllGatherPlanner plans logarithmic-step PAT AllGather for power-of-two
// rank counts.
type PATAllGatherPlanner struct{}

// NewPATAllGatherPlanner returns a PAT AllGather planner.
func NewPATAllGatherPlanner() *PATAllGatherPlanner { return &PATAllGatherPlanner{} }

func (p *PATAllGatherPlanner) Name() string { return AlgoPATAllGather }

func (p *PATAllGatherPlanner) SupportedKinds() []OpKind { return []OpKind{OpAllGather} }

func (p *PATAllGatherPlanner) Supports(kind OpKind) bool { return kind == OpAllGather }

func (p *PATAllGatherPlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	ctx, err := resolvePATContext(op, topo, opts, OpAllGather)
	if err != nil {
		return nil, err
	}
	return buildPATPlan(ctx, OpAllGather), nil
}

// PlanPATAllGather is a convenience wrapper for PAT AllGather.
func PlanPATAllGather(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewPATAllGatherPlanner().Plan(op, topo, o)
}
