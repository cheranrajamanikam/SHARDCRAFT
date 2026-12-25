package sim

import (
	"fmt"
	"math"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// SimConfig holds deterministic simulation parameters.
type SimConfig struct {
	AlphaNs           float64 // barrier / per-round startup synchronization
	ECMPRails         int     // logical switch egress rails; 0 disables switch queues
	HashSeed          uint64
	SwitchBufferBytes float64
	PortBandwidthGBs  float64
	LinkBWScale       float64
}

// DefaultSimConfig returns interactive simulation defaults.
func DefaultSimConfig() SimConfig {
	return SimConfig{
		AlphaNs:           1000,
		ECMPRails:         1,
		HashSeed:          0x9e3779b97f4a7c15,
		SwitchBufferBytes: 64 << 20,
		LinkBWScale:       1,
	}
}

// RoundTiming captures the barrier window and per-rank stalls of one round.
type RoundTiming struct {
	Index       int             `json:"index"`
	Phase       string          `json:"phase,omitempty"`
	StartNs     float64         `json:"start_ns"`
	FlowEndNs   float64         `json:"flow_end_ns"`
	BarrierNs   float64         `json:"barrier_ns"`
	EndNs       float64         `json:"end_ns"`
	Flows       int             `json:"flows"`
	Bytes       float64         `json:"bytes"`
	StallByRank map[int]float64 `json:"stall_by_rank,omitempty"`
}

// SimulationResult is the complete time-domain outcome of one collective plan.
type SimulationResult struct {
	PlanID          string             `json:"plan_id"`
	Algorithm       string             `json:"algorithm"`
	OpKind          collectives.OpKind `json:"op_kind"`
	Ranks           []int              `json:"ranks"`
	MessageBytes    float64            `json:"message_bytes"`
	DurationNs      float64            `json:"duration_ns"`
	Rounds          []RoundTiming      `json:"rounds"`
	Flows           []FlowTiming       `json:"flows"`
	PerRankFinishNs map[int]float64    `json:"per_rank_finish_ns"`
	TotalBarrierNs  float64            `json:"total_barrier_ns"`
	AlgBWGBs        float64            `json:"alg_bw_gbs"`
	BusBWGBs        float64            `json:"bus_bw_gbs"`
	Barrier         *BarrierReport     `json:"barrier,omitempty"`
}

// Simulator couples the discrete-event clock, fair-share links, ECMP switch
// queues, and barrier synchronization.
type Simulator struct {
	Topo      *topology.TopologyGraph
	Config    SimConfig
	Clock     *Clock
	Links     *LinkEngine
	Switches  *SwitchEngine
	router    *collectives.DeviceRouter
	Modifiers []func(*FlowRequest)
	RNG       *SeededRNG
	RunHooks  []func(*Simulator)

	currentPlan *collectives.AlgoPlan
	rounds      []RoundTiming
	flows       []FlowTiming
	abstractBW  float64
	abstractLat float64
}

// NewSimulator constructs a simulator for topo (topo may be nil).
func NewSimulator(topo *topology.TopologyGraph, cfg SimConfig) *Simulator {
	if cfg.AlphaNs < 0 {
		cfg.AlphaNs = 0
	}
	if cfg.ECMPRails < 0 {
		cfg.ECMPRails = 0
	}
	if cfg.LinkBWScale <= 0 {
		cfg.LinkBWScale = 1
	}
	if cfg.SwitchBufferBytes <= 0 {
		cfg.SwitchBufferBytes = 64 << 20
	}
	if cfg.PortBandwidthGBs <= 0 {
		cfg.PortBandwidthGBs = 100
	}
	links := NewLinkEngine(topo)
	if cfg.LinkBWScale != 1 {
		for _, st := range links.LinkStats() {
			links.RegisterLink(st.ID, st.BandwidthGBs*cfg.LinkBWScale, st.LatencyNs)
		}
	}
	switches := NewSwitchEngine(topo, ECMPConfig{
		Rails: cfg.ECMPRails, HashSeed: cfg.HashSeed,
		PortBandwidthGBs: cfg.PortBandwidthGBs, BufferBytes: cfg.SwitchBufferBytes,
	})
	s := &Simulator{
		Topo: topo, Config: cfg, Clock: NewClock(), Links: links, Switches: switches,
		abstractBW: 100 * cfg.LinkBWScale, abstractLat: 1000,
	}
	if topo != nil {
		s.router = collectives.NewDeviceRouter(topo, topology.MetricLatency)
	}
	s.Clock.On(EventRoundStart, s.onRoundStart)
	return s
}

func (s *Simulator) ensureAbstractLink(src, dst string) string {
	id := "abstract:" + src + "->" + dst
	if s.Links.links[id] == nil {
		s.Links.RegisterLink(id, s.abstractBW, s.abstractLat)
	}
	return id
}

// resolveLinks returns the physical link sequence for one endpoint pair.
func (s *Simulator) resolveLinks(src, dst string, links []string) []string {
	if s.Topo == nil {
		return []string{s.ensureAbstractLink(src, dst)}
	}
	if len(links) > 0 {
		ok := true
		for _, id := range links {
			if s.Topo.Link(id) == nil {
				ok = false
				break
			}
		}
		if ok {
			return append([]string(nil), links...)
		}
	}
	if s.router != nil {
		info := s.router.Route(src, dst)
		if info.Reachable && len(info.Links) > 0 {
			return append([]string(nil), info.Links...)
		}
	}
	return []string{s.ensureAbstractLink(src, dst)}
}

// pathNodes reconstructs the ordered graph nodes traversed by a link path.
func (s *Simulator) pathNodes(src, dst string, links []string) []string {
	if s.Topo == nil || src == "" || dst == "" {
		return []string{src, dst}
	}
	nodes := []string{src}
	cur := src
	for _, lid := range links {
		l := s.Topo.Link(lid)
		if l == nil {
			break
		}
		next := ""
		switch cur {
		case l.Src:
			next = l.Dst
		case l.Dst:
			next = l.Src
		}
		if next == "" {
			break
		}
		nodes = append(nodes, next)
		cur = next
	}
	if cur != dst {
		return []string{src, dst}
	}
	return nodes
}

func (s *Simulator) requestsForRound(round collectives.StepRound) []FlowRequest {
	reqs := make([]FlowRequest, 0, len(round.Transfers))
	for _, f := range round.Transfers {
		expand := func(id string, srcRank, dstRank int, srcDev, dstDev string) {
			if f.Multicast {
				id += "-dst" + fmt.Sprint(dstRank)
			}
			req := FlowRequest{
				ID: id, Path: s.resolveLinks(srcDev, dstDev, f.Links),
				Bytes: f.Bytes, StartNs: s.Clock.NowNs,
				SrcRank: srcRank, DstRank: dstRank,
				SrcDevice: srcDev, DstDevice: dstDev,
				Round: round.Index, Channel: f.Channel,
			}
			for _, mod := range s.Modifiers {
				mod(&req)
			}
			reqs = append(reqs, req)
		}
		if f.Multicast && len(f.DstRanks) > 0 {
			for i, dstRank := range f.DstRanks {
				dstDev := ""
				if i < len(f.DstDevices) {
					dstDev = f.DstDevices[i]
				}
				expand(f.ID, f.SrcRank, dstRank, f.SrcDevice, dstDev)
			}
			continue
		}
		expand(f.ID, f.SrcRank, f.DstRank, f.SrcDevice, f.DstDevice)
	}
	return reqs
}

// switchQueueDelay charges deterministic ECMP hash-selected switch port
// queueing for every switch hop on a flow's path.
func (s *Simulator) switchQueueDelay(req FlowRequest, timing *FlowTiming) float64 {
	if s.Config.ECMPRails <= 0 || s.Topo == nil || len(req.Path) == 0 {
		return 0
	}
	nodes := s.pathNodes(req.SrcDevice, req.DstDevice, req.Path)
	if len(nodes) < 2 {
		return 0
	}
	extra := 0.0
	for hopIndex := 0; hopIndex < len(req.Path) && hopIndex+1 < len(nodes); hopIndex++ {
		swID := nodes[hopIndex]
		if s.Topo.Switch(swID) == nil {
			continue
		}
		portID, _ := s.Switches.SelectPort(swID, req.ID+"|"+req.SrcDevice+"->"+req.DstDevice)
		arrival := s.Clock.NowNs
		if hopIndex < len(timing.Hops) {
			arrival = timing.Hops[hopIndex].StartNs + extra
		}
		pt, err := s.Switches.Enqueue(swID, portID, req.ID, req.Bytes, arrival)
		if err == nil {
			extra += pt.QueueWaitNs
		}
	}
	return extra
}

func (s *Simulator) onRoundStart(ev Event) error {
	roundIdx, _ := ev.Data.(int)
	if s.currentPlan == nil || roundIdx < 0 || roundIdx >= len(s.currentPlan.Rounds) {
		return fmt.Errorf("invalid round index %d", roundIdx)
	}
	round := s.currentPlan.Rounds[roundIdx]
	reqs := s.requestsForRound(round)
	start := ev.TimeNs
	for i := range reqs {
		if reqs[i].StartNs < start {
			reqs[i].StartNs = start
		}
	}
	timings, err := s.Links.ReserveRound(reqs)
	if err != nil {
		return err
	}
	rt := RoundTiming{
		Index: round.Index, Phase: round.Phase, StartNs: start,
		FlowEndNs: start, StallByRank: map[int]float64{},
	}
	for i, req := range reqs {
		t := timings[i]
		wait := s.switchQueueDelay(req, &t)
		if wait > 0 {
			t.EndNs += wait
			t.TotalWaitNs += wait
		}
		s.flows = append(s.flows, t)
		rt.Flows++
		rt.Bytes += req.Bytes
		if t.EndNs > rt.FlowEndNs {
			rt.FlowEndNs = t.EndNs
		}
		for _, rank := range []int{req.SrcRank, req.DstRank} {
			if rank < 0 {
				continue
			}
			if prev, ok := rt.StallByRank[rank]; !ok || t.EndNs > prev {
				rt.StallByRank[rank] = t.EndNs
			}
		}
	}
	for rank, finish := range rt.StallByRank {
		rt.StallByRank[rank] = math.Max(0, rt.FlowEndNs-finish)
	}
	rt.BarrierNs = s.Config.AlphaNs
	rt.EndNs = rt.FlowEndNs + rt.BarrierNs
	s.rounds = append(s.rounds, rt)
	for _, t := range s.flows[len(s.flows)-rt.Flows:] {
		if _, err := s.Clock.Schedule(t.EndNs, 1, EventFlowDone, t.FlowID, t); err != nil {
			return err
		}
	}
	if _, err := s.Clock.Schedule(rt.FlowEndNs, 2, EventBarrier, fmt.Sprintf("round-%d", roundIdx), roundIdx); err != nil {
		return err
	}
	return nil
}

// RunPlan executes a collective plan through the discrete-event clock and
// returns timing, bandwidth, and per-rank barrier stall telemetry.
func (s *Simulator) RunPlan(plan *collectives.AlgoPlan) (*SimulationResult, error) {
	if plan == nil {
		return nil, fmt.Errorf("nil collective plan")
	}
	if err := collectives.ValidatePlanBasics(plan); err != nil {
		return nil, err
	}
	s.Clock.Reset()
	s.Clock.On(EventRoundStart, s.onRoundStart)
	baseModifiers := append([]func(*FlowRequest){}, s.Modifiers...)
	s.Modifiers = append([]func(*FlowRequest){}, baseModifiers...)
	for _, hook := range s.RunHooks {
		hook(s)
	}
	s.currentPlan = plan
	s.rounds = nil
	s.flows = nil
	if len(plan.Rounds) > 0 {
		if _, err := s.Clock.Schedule(0, 0, EventRoundStart, "round-0", 0); err != nil {
			return nil, err
		}
		// Schedule the next round once a barrier completes.
		s.Clock.On(EventBarrier, func(ev Event) error {
			idx, ok := ev.Data.(int)
			if !ok {
				return fmt.Errorf("barrier event missing round index")
			}
			next := idx + 1
			if next < len(s.currentPlan.Rounds) {
				_, err := s.Clock.Schedule(ev.TimeNs+s.Config.AlphaNs, 0, EventRoundStart, fmt.Sprintf("round-%d", next), next)
				return err
			}
			return nil
		})
		if _, err := s.Clock.Run(0); err != nil {
			return nil, err
		}
	}
	res := &SimulationResult{
		PlanID: plan.ID, Algorithm: plan.Algorithm, OpKind: plan.Op.Kind,
		Ranks: append([]int(nil), plan.Ranks...), MessageBytes: plan.Op.Bytes,
		Rounds: s.rounds, Flows: s.flows, PerRankFinishNs: map[int]float64{},
	}
	for _, r := range plan.Ranks {
		res.PerRankFinishNs[r] = 0
	}
	for _, rt := range s.rounds {
		res.TotalBarrierNs += rt.BarrierNs
		if rt.EndNs > res.DurationNs {
			res.DurationNs = rt.EndNs
		}
	}
	for _, f := range s.flows {
		if f.EndNs > res.DurationNs {
			res.DurationNs = f.EndNs
		}
	}
	for _, f := range s.flows {
		if f.SrcRank >= 0 && f.EndNs > res.PerRankFinishNs[f.SrcRank] {
			res.PerRankFinishNs[f.SrcRank] = f.EndNs
		}
		if f.DstRank >= 0 && f.EndNs > res.PerRankFinishNs[f.DstRank] {
			res.PerRankFinishNs[f.DstRank] = f.EndNs
		}
	}
	res.AlgBWGBs = collectives.AlgBWGBs(plan.Op.Bytes, res.DurationNs)
	res.BusBWGBs = collectives.BusBWGBs(plan.Op.Bytes, res.DurationNs, collectives.TheoreticalBusFactorForPlan(plan))
	return res, nil
}

// LinkStats returns deterministic link utilization snapshots after runs.
func (s *Simulator) LinkStats() []LinkStat { return s.Links.LinkStats() }

// PortStats returns deterministic switch port queue snapshots after runs.
func (s *Simulator) PortStats() []PortState { return s.Switches.PortStats() }

// SortedRankList returns sorted participant ranks for deterministic reports.
func SortedRankList(ranks []int) []int {
	out := append([]int(nil), ranks...)
	sort.Ints(out)
	return out
}
