package collectives

import (
	"fmt"
	"math"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// NVLS algorithm and phase identifiers.
const (
	AlgoNVLS           = "nvls"
	PhaseNVLSReduce    = "nvls-reduce"
	PhaseNVLSBroadcast = "nvls-broadcast"
)

// IsNVSwitch reports whether a switch node can perform NVLink SHARP (NVLS)
// in-network reductions.
func IsNVSwitch(s *topology.SwitchNode) bool {
	if s == nil {
		return false
	}
	if s.Kind == "nvswitch" || s.Kind == "nvls" {
		return true
	}
	if s.Labels != nil {
		for _, v := range s.Labels {
			if v == "nvswitch" || v == "nvls" || v == "nvlswitch" {
				return true
			}
		}
	}
	return false
}

// SelectNVLSwitch chooses the best NVSwitch for a group of devices. NVSwitch
// nodes sharing a rack with the devices are preferred; ties break on total
// route latency and then switch ID for determinism.
func SelectNVLSwitch(topo *topology.TopologyGraph, devices []string) (string, error) {
	if topo == nil {
		return "", fmt.Errorf("nvls requires a topology containing an nvswitch")
	}
	if len(devices) == 0 {
		return "", fmt.Errorf("nvls requires at least one device")
	}
	devRack := -1
	allSameRack := true
	seenDev := map[string]bool{}
	for i, id := range devices {
		if id == "" || seenDev[id] {
			return "", fmt.Errorf("nvls device list contains empty or duplicate device %q", id)
		}
		seenDev[id] = true
		d := topo.Device(id)
		if d == nil {
			return "", fmt.Errorf("nvls device %q not found in topology %q", id, topo.Name)
		}
		if i == 0 {
			devRack = d.Rack
		} else if d.Rack != devRack {
			allSameRack = false
		}
	}
	candidates := make([]*topology.SwitchNode, 0)
	for _, s := range topo.Switches {
		if IsNVSwitch(s) {
			candidates = append(candidates, s)
		}
	}
	sort.Slice(candidates, func(i, j int) bool { return candidates[i].ID < candidates[j].ID })
	if len(candidates) == 0 {
		return "", fmt.Errorf("topology %q has no nvswitch nodes for NVLS", topo.Name)
	}
	router := NewDeviceRouter(topo, topology.MetricLatency)
	bestID := ""
	bestCost := math.Inf(1)
	bestRackPenalty := 2
	for _, s := range candidates {
		penalty := 0
		if allSameRack && s.Rack != devRack {
			penalty = 1
		}
		if penalty > bestRackPenalty {
			continue
		}
		cost := 0.0
		ok := true
		for _, d := range devices {
			info := router.Route(d, s.ID)
			if !info.Reachable {
				ok = false
				break
			}
			cost += info.LatencyNs + float64(info.Hops)
		}
		if !ok {
			continue
		}
		if penalty < bestRackPenalty || (penalty == bestRackPenalty && cost < bestCost-1e-9) ||
			(penalty == bestRackPenalty && math.Abs(cost-bestCost) <= 1e-9 && (bestID == "" || s.ID < bestID)) {
			bestRackPenalty = penalty
			bestCost = cost
			bestID = s.ID
		}
	}
	if bestID == "" {
		return "", fmt.Errorf("no nvswitch in topology %q can reach all %d devices", topo.Name, len(devices))
	}
	return bestID, nil
}

// NVLSAllReducePlanner plans NVLink SHARP AllReduce: each GPU sends one copy
// of its partial buffer to an NVSwitch, the switch reduces in-network and
// multicasts the reduced buffer back to every GPU.
type NVLSAllReducePlanner struct{}

// NewNVLSAllReducePlanner returns an NVLS AllReduce planner.
func NewNVLSAllReducePlanner() *NVLSAllReducePlanner { return &NVLSAllReducePlanner{} }

func (p *NVLSAllReducePlanner) Name() string { return AlgoNVLS }

func (p *NVLSAllReducePlanner) SupportedKinds() []OpKind { return []OpKind{OpAllReduce} }

func (p *NVLSAllReducePlanner) Supports(kind OpKind) bool { return kind == OpAllReduce }

func (p *NVLSAllReducePlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpAllReduce {
		return nil, fmt.Errorf("nvls planner only supports %s, got %s", OpAllReduce, op.Kind)
	}
	ctx, err := ResolveContext(op, topo, opts)
	if err != nil {
		return nil, err
	}
	ctx.Op.Reduction = NormalizeReduction(ctx.Op.Reduction)
	if ctx.P <= 1 {
		plan := ctx.NewPlan(AlgoNVLS)
		plan.Slices = 1
		FinalizePlan(plan)
		plan.Metadata["traffic_halving"] = "true"
		plan.Notes = append(plan.Notes, "single-rank nvls AllReduce is a no-op")
		return plan, nil
	}
	sw, err := SelectNVLSwitch(ctx.Topo, ctx.Devices)
	if err != nil {
		return nil, err
	}
	plan := ctx.NewPlan(AlgoNVLS)
	plan.Slices = 1
	plan.Metadata["nvls_switch"] = sw
	plan.Metadata["switch"] = sw
	plan.Metadata["traffic_halving"] = "true"
	plan.Metadata["reduction"] = "in-network nvswitch reduction + multicast"
	positions := make([]int, ctx.P)
	for i := range positions {
		positions[i] = i
	}
	reduce := make([]FlowTransfer, 0, ctx.P)
	for i := 0; i < ctx.P; i++ {
		t := ctx.FlowDevices(PhaseNVLSReduce, "nvls-gpu-to-switch", ctx.Ranks[i], ctx.Devices[i], -1, sw, ctx.Bytes)
		t.Tag = fmt.Sprintf("nvls-up-r%d", ctx.Ranks[i])
		reduce = append(reduce, t)
	}
	plan.AddRound(PhaseNVLSReduce, reduce)
	mcast := ctx.FlowMulticast(PhaseNVLSBroadcast, "nvls-switch-multicast", sw, positions, ctx.Bytes)
	mcast.Tag = "nvls-down-multicast"
	plan.AddRound(PhaseNVLSBroadcast, []FlowTransfer{mcast})
	FinalizePlan(plan)
	plan.Metadata["gpu_bytes_sent"] = fmt.Sprintf("%g", ctx.Bytes)
	plan.Metadata["ring_equiv_bytes_per_rank"] = fmt.Sprintf("%g", ExpectedRingTrafficBytes(OpAllReduce, ctx.Bytes, ctx.P))
	plan.Metadata["traffic_model"] = "1x GPU->NVSwitch plus in-network reduction and multicast"
	plan.Notes = append(plan.Notes, fmt.Sprintf("nvls AllReduce via %s: %d GPUs, %d rounds", sw, ctx.P, len(plan.Rounds)))
	return plan, nil
}

// PlanNVLSAllReduce is a convenience wrapper for NVLS AllReduce.
func PlanNVLSAllReduce(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewNVLSAllReducePlanner().Plan(op, topo, o)
}
