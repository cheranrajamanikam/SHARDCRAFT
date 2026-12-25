package collectives

import (
	"fmt"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// HeuristicSelector chooses an NCCL-inspired collective algorithm from the
// operation size, rank count, topology domains, and user options.
type HeuristicSelector struct {
	// SmallMessageBytes marks latency-bound payloads where tree-based
	// reduction/broadcast beats bandwidth-optimal rings.
	SmallMessageBytes float64
	// LargeRanks is the minimum group size where logarithmic PAT steps are
	// preferred over linear ring steps for power-of-two groups.
	LargeRanks int
}

// NewHeuristicSelector returns the default heuristic selector.
func NewHeuristicSelector() *HeuristicSelector {
	return &HeuristicSelector{SmallMessageBytes: 1 << 20, LargeRanks: 8}
}

// HeuristicDecision records the chosen planner and why it won.
type HeuristicDecision struct {
	Name   string
	Reason string
}

// AllPlanners returns every production planner in deterministic order.
func AllPlanners() []CollectivePlanner {
	return []CollectivePlanner{
		NewRingAllReducePlanner(),
		NewRingAllGatherPlanner(),
		NewRingReduceScatterPlanner(),
		NewDualRingPlanner(),
		NewHalvingDoublingPlanner(),
		NewHalvingDoublingAllGatherPlanner(),
		NewHalvingDoublingReduceScatterPlanner(),
		NewDoubleBinaryTreePlanner(),
		NewNVLSAllReducePlanner(),
		NewHierarchicalNVLSAllReducePlanner(),
		NewPATAllReducePlanner(),
		NewPATAllGatherPlanner(),
		NewPATReduceScatterPlanner(),
		NewPairwiseAllToAllPlanner(),
		NewHierarchicalAllToAllPlanner(),
		NewCollectivePermutePlanner(),
	}
}

// PlannerByName resolves a planner from the registry.
func PlannerByName(name string) (CollectivePlanner, bool) {
	for _, p := range AllPlanners() {
		if p.Name() == name {
			return p, true
		}
	}
	return nil, false
}

// PlannersSupporting returns the registry entries that support kind.
func PlannersSupporting(kind OpKind) []CollectivePlanner {
	out := make([]CollectivePlanner, 0)
	for _, p := range AllPlanners() {
		if p.Supports(kind) {
			out = append(out, p)
		}
	}
	return out
}

func devicesForGroup(ctx *PlanContext, g RackGroup) []string {
	out := make([]string, len(g.Positions))
	for i, pos := range g.Positions {
		out[i] = ctx.Devices[pos]
	}
	return out
}

// nvlsGroupsEligible reports whether every rack group in ctx has a reachable
// NVSwitch for in-network reduction.
func nvlsGroupsEligible(ctx *PlanContext, groups []RackGroup) bool {
	if ctx == nil || ctx.Topo == nil || len(groups) == 0 {
		return false
	}
	for _, g := range groups {
		if _, err := SelectNVLSwitch(ctx.Topo, devicesForGroup(ctx, g)); err != nil {
			return false
		}
	}
	return true
}

// Decide returns the heuristic's algorithm choice and a human-readable reason.
func (s *HeuristicSelector) Decide(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (HeuristicDecision, error) {
	if !op.Kind.Valid() {
		return HeuristicDecision{}, fmt.Errorf("unsupported collective kind %q", op.Kind)
	}
	ctx, err := ResolveContext(op, topo, opts)
	if err != nil {
		return HeuristicDecision{}, err
	}
	small := s.SmallMessageBytes
	if small <= 0 {
		small = 1 << 20
	}
	largeRanks := s.LargeRanks
	if largeRanks <= 0 {
		largeRanks = 8
	}
	pow2 := IsPowerOfTwo(ctx.P)
	groups := GroupRanksByRack(ctx)
	multiRack := len(groups) > 1
	nvlsOK := nvlsGroupsEligible(ctx, groups)
	switch op.Kind {
	case OpAllReduce:
		if nvlsOK && !multiRack {
			return HeuristicDecision{Name: AlgoNVLS, Reason: "single NVSwitch domain supports in-network reduction and multicast"}, nil
		}
		if nvlsOK && multiRack {
			return HeuristicDecision{Name: AlgoHierarchicalNVLS, Reason: "multi-rack NVLS domains with inter-rack leader reduction"}, nil
		}
		if ctx.P <= 1 {
			return HeuristicDecision{Name: "ring-allreduce", Reason: "single rank requires no transport"}, nil
		}
		if opts.Channels >= 2 && ctx.P >= 4 {
			return HeuristicDecision{Name: "dual-ring", Reason: "explicit multi-channel dual-ring option"}, nil
		}
		if ctx.Bytes <= small && ctx.P >= 4 {
			return HeuristicDecision{Name: AlgoDoubleTree, Reason: "small latency-bound AllReduce favors logarithmic double tree"}, nil
		}
		if pow2 && ctx.P >= largeRanks {
			return HeuristicDecision{Name: AlgoPATAllReduce, Reason: "power-of-two group favors logarithmic PAT reduce-scatter + all-gather"}, nil
		}
		return HeuristicDecision{Name: "ring-allreduce", Reason: "bandwidth-optimal ring for general rank counts"}, nil
	case OpAllGather:
		if pow2 && ctx.P >= 4 {
			return HeuristicDecision{Name: AlgoPATAllGather, Reason: "power-of-two AllGather favors logarithmic PAT binomial steps"}, nil
		}
		return HeuristicDecision{Name: "ring-allgather", Reason: "ring AllGather for general rank counts"}, nil
	case OpReduceScatter:
		if pow2 && ctx.P >= 4 {
			return HeuristicDecision{Name: AlgoPATReduceScatter, Reason: "power-of-two ReduceScatter favors mirror PAT binomial steps"}, nil
		}
		return HeuristicDecision{Name: "ring-reducescatter", Reason: "ring ReduceScatter for general rank counts"}, nil
	case OpAllToAll:
		if multiRack {
			return HeuristicDecision{Name: AlgoHierarchicalAllToAll, Reason: "multi-rack All-to-All aggregates at rack leaders"}, nil
		}
		return HeuristicDecision{Name: AlgoPairwiseAllToAll, Reason: "single-domain All-to-All uses uniform pairwise shifts"}, nil
	case OpCollectivePermute:
		return HeuristicDecision{Name: AlgoCollectivePermute, Reason: "point-to-point source-target pairs require direct permutation"}, nil
	default:
		return HeuristicDecision{}, fmt.Errorf("no heuristic planner supports %s", op.Kind)
	}
}

// Select chooses the planner name for op.
func (s *HeuristicSelector) Select(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (string, error) {
	d, err := s.Decide(op, topo, opts)
	if err != nil {
		return "", err
	}
	return d.Name, nil
}

// Plan selects a planner and executes it, recording the heuristic decision in
// plan metadata.
func (s *HeuristicSelector) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	d, err := s.Decide(op, topo, opts)
	if err != nil {
		return nil, err
	}
	planner, ok := PlannerByName(d.Name)
	if !ok {
		return nil, fmt.Errorf("heuristic selected unknown planner %q", d.Name)
	}
	plan, err := planner.Plan(op, topo, opts)
	if err != nil {
		return nil, err
	}
	plan.Metadata["selected_by"] = "heuristic"
	plan.Metadata["selection_reason"] = d.Reason
	return plan, nil
}

// SelectCollectiveAlgorithm is a convenience wrapper around Select.
func SelectCollectiveAlgorithm(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (string, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewHeuristicSelector().Select(op, topo, o)
}

// PlanCollectiveHeuristic is a convenience wrapper around Plan.
func PlanCollectiveHeuristic(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewHeuristicSelector().Plan(op, topo, o)
}
