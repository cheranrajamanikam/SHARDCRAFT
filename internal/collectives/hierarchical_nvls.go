package collectives

import (
	"fmt"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// Algorithm identifier for the hierarchical NVLS collective family.
const AlgoHierarchicalNVLS = "hierarchical-nvls"

// RackGroup describes a set of participant positions that share one rack or
// NVLink domain and therefore one intra-rack NVSwitch reduction group.
type RackGroup struct {
	ID           string `json:"id"`
	Rack         int    `json:"rack"`
	Positions    []int  `json:"positions"`
	LeaderPos    int    `json:"leader_pos"`
	LeaderRank   int    `json:"leader_rank"`
	LeaderDevice string `json:"leader_device"`
	Switch       string `json:"switch,omitempty"`
}

// GroupRanksByRack partitions participants by ChipNode.Rack. Without a
// topology each rank becomes its own group so cross-node algorithms still
// have well-defined leaders.
func GroupRanksByRack(ctx *PlanContext) []RackGroup {
	if ctx == nil || ctx.P == 0 {
		return nil
	}
	if ctx.Topo == nil {
		out := make([]RackGroup, 0, ctx.P)
		for pos := 0; pos < ctx.P; pos++ {
			out = append(out, RackGroup{
				ID:           fmt.Sprintf("rank-%d", ctx.Ranks[pos]),
				Rack:         -1,
				Positions:    []int{pos},
				LeaderPos:    pos,
				LeaderRank:   ctx.Ranks[pos],
				LeaderDevice: ctx.Devices[pos],
			})
		}
		return out
	}
	byRack := map[int][]int{}
	for pos := 0; pos < ctx.P; pos++ {
		rack := 0
		if d := ctx.Topo.Device(ctx.Devices[pos]); d != nil {
			rack = d.Rack
		}
		byRack[rack] = append(byRack[rack], pos)
	}
	racks := make([]int, 0, len(byRack))
	for r := range byRack {
		racks = append(racks, r)
	}
	sort.Ints(racks)
	out := make([]RackGroup, 0, len(racks))
	for _, rack := range racks {
		positions := append([]int(nil), byRack[rack]...)
		sort.Ints(positions)
		leader := positions[0]
		out = append(out, RackGroup{
			ID:           fmt.Sprintf("rack-%d", rack),
			Rack:         rack,
			Positions:    positions,
			LeaderPos:    leader,
			LeaderRank:   ctx.Ranks[leader],
			LeaderDevice: ctx.Devices[leader],
		})
	}
	return out
}

// HierarchicalNVLSAllReducePlanner plans AllReduce as NVLS inside each rack
// followed by a Ring or Double Binary Tree over rack leaders on the scale-out
// network, with a final switch multicast distributing the result locally.
type HierarchicalNVLSAllReducePlanner struct{}

// NewHierarchicalNVLSAllReducePlanner returns a hierarchical NVLS planner.
func NewHierarchicalNVLSAllReducePlanner() *HierarchicalNVLSAllReducePlanner {
	return &HierarchicalNVLSAllReducePlanner{}
}

func (p *HierarchicalNVLSAllReducePlanner) Name() string { return AlgoHierarchicalNVLS }

func (p *HierarchicalNVLSAllReducePlanner) SupportedKinds() []OpKind { return []OpKind{OpAllReduce} }

func (p *HierarchicalNVLSAllReducePlanner) Supports(kind OpKind) bool { return kind == OpAllReduce }

func normalizeInterAlgorithm(s string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "ring", "ring-allreduce", "halving-doubling", "pat":
		if strings.ToLower(strings.TrimSpace(s)) == "halving-doubling" || strings.ToLower(strings.TrimSpace(s)) == "pat" {
			return "ring", nil
		}
		return "ring", nil
	case "tree", "tree-allreduce", "double-tree", "double-binary-tree":
		return "tree", nil
	default:
		return "", fmt.Errorf("unsupported inter-rack algorithm %q (use ring or tree)", s)
	}
}

func (p *HierarchicalNVLSAllReducePlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpAllReduce {
		return nil, fmt.Errorf("hierarchical-nvls planner only supports %s, got %s", OpAllReduce, op.Kind)
	}
	ctx, err := ResolveContext(op, topo, opts)
	if err != nil {
		return nil, err
	}
	ctx.Op.Reduction = NormalizeReduction(ctx.Op.Reduction)
	interAlgo, err := normalizeInterAlgorithm(opts.InterAlgorithm)
	if err != nil {
		return nil, err
	}
	if ctx.P <= 1 {
		plan := ctx.NewPlan(AlgoHierarchicalNVLS)
		plan.Slices = maxInt(len(GroupRanksByRack(ctx)), 1)
		FinalizePlan(plan)
		plan.Metadata["racks"] = "0"
		plan.Metadata["inter_algorithm"] = interAlgo
		plan.Notes = append(plan.Notes, "single-rank hierarchical-nvls AllReduce is a no-op")
		return plan, nil
	}
	if ctx.Topo == nil {
		return nil, fmt.Errorf("hierarchical-nvls requires a topology with nvswitch nodes")
	}
	groups := GroupRanksByRack(ctx)
	if len(groups) == 0 {
		return nil, fmt.Errorf("hierarchical-nvls found no rank groups")
	}
	for gi := range groups {
		devs := make([]string, len(groups[gi].Positions))
		for i, pos := range groups[gi].Positions {
			devs[i] = ctx.Devices[pos]
		}
		sw, err := SelectNVLSwitch(ctx.Topo, devs)
		if err != nil {
			return nil, fmt.Errorf("group %s: %w", groups[gi].ID, err)
		}
		groups[gi].Switch = sw
	}
	plan := ctx.NewPlan(AlgoHierarchicalNVLS)
	plan.Slices = maxInt(len(GroupRanksByRack(ctx)), 1)
	plan.Metadata["inter_algorithm"] = interAlgo
	plan.Metadata["intra_algorithm"] = "nvls"
	plan.Metadata["racks"] = fmt.Sprintf("%d", len(groups))
	groupIDs := make([]string, len(groups))
	for i, g := range groups {
		groupIDs[i] = fmt.Sprintf("%s:%s", g.ID, g.Switch)
	}
	plan.Metadata["rack_groups"] = strings.Join(groupIDs, ",")

	byPhase := func(phase string, transfers []FlowTransfer) {
		for i := range transfers {
			transfers[i].Phase = phase
		}
		if len(transfers) > 0 {
			plan.AddRound(phase, transfers)
		}
	}
	// 1. Intra-rack NVLS reduction: every GPU contributes one copy.
	localReduce := make([]FlowTransfer, 0, ctx.P)
	for _, g := range groups {
		for _, pos := range g.Positions {
			t := ctx.FlowDevices("hier-local-reduce", "local-gpu-to-nvswitch", ctx.Ranks[pos], ctx.Devices[pos], -1, g.Switch, ctx.Bytes)
			t.Tag = fmt.Sprintf("hier-up-%s-r%d", g.ID, ctx.Ranks[pos])
			localReduce = append(localReduce, t)
		}
	}
	byPhase("hier-local-reduce", localReduce)
	// 2. Switch sends reduced local contribution to the rack leader.
	toLeader := make([]FlowTransfer, 0, len(groups))
	for _, g := range groups {
		t := ctx.FlowDevices("hier-switch-to-leader", "local-switch-to-leader", -1, g.Switch, g.LeaderRank, g.LeaderDevice, ctx.Bytes)
		t.Tag = fmt.Sprintf("hier-local-sum-%s", g.ID)
		toLeader = append(toLeader, t)
	}
	byPhase("hier-switch-to-leader", toLeader)
	// 3. Inter-rack AllReduce over the rack leaders only.
	leaderRanks := make([]int, len(groups))
	leaderDevices := make([]string, len(groups))
	for i, g := range groups {
		leaderRanks[i] = g.LeaderRank
		leaderDevices[i] = g.LeaderDevice
	}
	interOp := CollectiveOp{
		ID:        op.ID + "-inter",
		Kind:      OpAllReduce,
		Ranks:     leaderRanks,
		Devices:   leaderDevices,
		Bytes:     ctx.Bytes,
		DType:     op.DType,
		Reduction: ctx.Op.Reduction,
	}
	interOpts := PlanOptions{Metric: opts.Metric}
	var interPlan *AlgoPlan
	if interAlgo == "tree" {
		interPlan, err = NewDoubleBinaryTreePlanner().Plan(interOp, ctx.Topo, interOpts)
	} else {
		interPlan, err = NewRingAllReducePlanner().Plan(interOp, ctx.Topo, interOpts)
	}
	if err != nil {
		return nil, fmt.Errorf("inter-rack %s plan: %w", interAlgo, err)
	}
	plan.Metadata["inter_plan_algorithm"] = interPlan.Algorithm
	plan.Metadata["inter_rounds"] = fmt.Sprintf("%d", len(interPlan.Rounds))
	for _, r := range interPlan.Rounds {
		phase := "inter-" + r.Phase
		transfers := make([]FlowTransfer, len(r.Transfers))
		copy(transfers, r.Transfers)
		for i := range transfers {
			transfers[i].Phase = phase
			transfers[i].Tag = "inter-" + transfers[i].Tag
		}
		if len(transfers) > 0 {
			plan.AddRound(phase, transfers)
		}
	}
	// 4. Leader hands the global result back to its local switch.
	fromLeader := make([]FlowTransfer, 0, len(groups))
	for _, g := range groups {
		t := ctx.FlowDevices("hier-leader-to-switch", "local-leader-to-nvswitch", g.LeaderRank, g.LeaderDevice, -1, g.Switch, ctx.Bytes)
		t.Tag = fmt.Sprintf("hier-down-%s", g.ID)
		fromLeader = append(fromLeader, t)
	}
	byPhase("hier-leader-to-switch", fromLeader)
	// 5. Switch multicasts the global result to all local GPUs.
	multicasts := make([]FlowTransfer, 0, len(groups))
	for _, g := range groups {
		t := ctx.FlowMulticast("hier-local-multicast", "local-switch-multicast", g.Switch, g.Positions, ctx.Bytes)
		t.Tag = fmt.Sprintf("hier-mcast-%s", g.ID)
		multicasts = append(multicasts, t)
	}
	byPhase("hier-local-multicast", multicasts)
	FinalizePlan(plan)
	plan.Metadata["traffic_model"] = "intra-rack NVLS multicast + inter-rack leader Ring/Tree + intra-rack multicast"
	plan.Notes = append(plan.Notes, fmt.Sprintf("hierarchical NVLS AllReduce: %d ranks in %d rack groups, inter=%s (%d rounds)", ctx.P, len(groups), interAlgo, len(interPlan.Rounds)))
	return plan, nil
}

// PlanHierarchicalNVLSAllReduce is a convenience wrapper for hierarchical
// NVLS AllReduce.
func PlanHierarchicalNVLSAllReduce(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewHierarchicalNVLSAllReducePlanner().Plan(op, topo, o)
}
