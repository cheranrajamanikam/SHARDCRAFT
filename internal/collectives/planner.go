package collectives

import (
	"fmt"
	"math"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// PlanOptions carries algorithm tuning knobs shared by planners.
type PlanOptions struct {
	Channels       int                    `json:"channels,omitempty"`
	Slices         int                    `json:"slices,omitempty"`
	PipelineChunks int                    `json:"pipeline_chunks,omitempty"`
	GroupSize      int                    `json:"group_size,omitempty"`
	InterAlgorithm string                 `json:"inter_algorithm,omitempty"`
	Metric         topology.RoutingMetric `json:"metric,omitempty"`
	FlowKey        string                 `json:"flow_key,omitempty"`
	NoPaths        bool                   `json:"no_paths,omitempty"`
	// Demand optionally supplies a rank x rank payload table (for example
	// from ZipfDemandMatrix or DirichletDemandMatrix) to All-to-All planners.
	Demand      *DemandMatrix `json:"-"`
	DemandScale float64       `json:"demand_scale,omitempty"`
}

// CollectivePlanner plans one or more collective kinds into an AlgoPlan.
type CollectivePlanner interface {
	Name() string
	SupportedKinds() []OpKind
	Supports(kind OpKind) bool
	Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error)
}

// SupportsKinds reports whether planner supports every listed kind.
func SupportsKinds(planner CollectivePlanner, kinds ...OpKind) bool {
	if planner == nil {
		return false
	}
	for _, k := range kinds {
		if !planner.Supports(k) {
			return false
		}
	}
	return true
}

// RouteInfo is the resolved physical path between two devices.
type RouteInfo struct {
	Src          string
	Dst          string
	Reachable    bool
	Hops         int
	LatencyNs    float64
	BandwidthGBs float64
	Links        []string
}

// DeviceRouter resolves and caches shortest paths between devices.
type DeviceRouter struct {
	Topo   *topology.TopologyGraph
	Metric topology.RoutingMetric
	pf     *topology.PathFinder
	cache  map[[2]string]RouteInfo
}

// NewDeviceRouter creates a cached router. A nil topology yields zero-hop
// abstract routes so planners can still work without a physical graph.
func NewDeviceRouter(topo *topology.TopologyGraph, metric topology.RoutingMetric) *DeviceRouter {
	if metric == "" {
		metric = topology.MetricLatency
	}
	return &DeviceRouter{Topo: topo, Metric: metric, pf: topology.NewPathFinder(topo, metric), cache: map[[2]string]RouteInfo{}}
}

// Route returns the physical route between two devices (cached).
func (r *DeviceRouter) Route(src, dst string) RouteInfo {
	if src == dst {
		return RouteInfo{Src: src, Dst: dst, Reachable: true}
	}
	if r == nil || r.Topo == nil {
		return RouteInfo{Src: src, Dst: dst, Reachable: true, Hops: 1}
	}
	key := [2]string{src, dst}
	if info, ok := r.cache[key]; ok {
		return info
	}
	info := RouteInfo{Src: src, Dst: dst}
	if !r.Topo.NodeExists(src) || !r.Topo.NodeExists(dst) {
		r.cache[key] = info
		return info
	}
	pf := r.pf
	if pf == nil {
		pf = topology.NewPathFinder(r.Topo, r.Metric)
	}
	p, err := pf.ShortestPathMetric(src, dst, r.Metric)
	if err == nil {
		info.Reachable = true
		info.Hops = p.Hops
		info.LatencyNs = p.LatencyNs
		info.BandwidthGBs = p.BandwidthGBs
		info.Links = append([]string(nil), p.Links...)
	}
	r.cache[key] = info
	return info
}

// PlanContext is the validated, resolved input for a planner.
type PlanContext struct {
	Op      CollectiveOp
	Topo    *topology.TopologyGraph
	Options PlanOptions
	Ranks   []int
	Devices []string
	P       int
	Bytes   float64
	Router  *DeviceRouter
}

// ResolveContext validates the op and resolves ranks, device mapping, and the
// cached device router.
func ResolveContext(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*PlanContext, error) {
	if !op.Kind.Valid() {
		return nil, fmt.Errorf("unsupported collective kind %q", op.Kind)
	}
	if !finitePositive(op.Bytes) {
		return nil, fmt.Errorf("collective bytes must be positive and finite, got %v", op.Bytes)
	}
	ranks := append([]int(nil), op.Ranks...)
	switch {
	case len(ranks) > 0:
	case len(op.Devices) > 0:
		ranks = make([]int, len(op.Devices))
		for i := range ranks {
			ranks[i] = i
		}
	case topo != nil && len(topo.Devices) > 0:
		ranks = make([]int, len(topo.Devices))
		for i := range ranks {
			ranks[i] = i
		}
	default:
		return nil, fmt.Errorf("collective has no ranks and no topology devices to derive them from")
	}
	if len(ranks) == 0 {
		return nil, fmt.Errorf("collective has zero ranks")
	}
	seen := map[int]bool{}
	for _, r := range ranks {
		if r < 0 {
			return nil, fmt.Errorf("negative rank %d", r)
		}
		if seen[r] {
			return nil, fmt.Errorf("duplicate rank %d", r)
		}
		seen[r] = true
	}
	devices := make([]string, len(ranks))
	switch {
	case len(op.Devices) > 0:
		if len(op.Devices) != len(ranks) {
			return nil, fmt.Errorf("op has %d devices for %d ranks", len(op.Devices), len(ranks))
		}
		for i, d := range op.Devices {
			if d == "" {
				return nil, fmt.Errorf("empty device for rank %d", ranks[i])
			}
			if topo != nil && topo.Device(d) == nil {
				return nil, fmt.Errorf("device %q for rank %d not found in topology %q", d, ranks[i], topo.Name)
			}
			devices[i] = d
		}
	default:
		for i, r := range ranks {
			if topo != nil {
				if len(topo.Devices) < len(ranks) {
					return nil, fmt.Errorf("topology %q has %d devices, need %d ranks", topo.Name, len(topo.Devices), len(ranks))
				}
				devices[i] = topo.Devices[i].ID
			} else {
				devices[i] = fmt.Sprintf("dev-%d", r)
			}
		}
	}
	ctx := &PlanContext{
		Op:      op,
		Topo:    topo,
		Options: opts,
		Ranks:   ranks,
		Devices: devices,
		P:       len(ranks),
		Bytes:   op.Bytes,
	}
	if !opts.NoPaths {
		ctx.Router = NewDeviceRouter(topo, opts.Metric)
	}
	return ctx, nil
}

// RankPosition returns the position of rank in c.Ranks, or -1.
func (c *PlanContext) RankPosition(rank int) int {
	if c == nil {
		return -1
	}
	for i, r := range c.Ranks {
		if r == rank {
			return i
		}
	}
	return -1
}

// NewPlan initializes a plan skeleton for this context.
func (c *PlanContext) NewPlan(algorithm string) *AlgoPlan {
	plan := &AlgoPlan{
		Algorithm: algorithm,
		Op:        c.Op,
		Ranks:     append([]int(nil), c.Ranks...),
		Devices:   append([]string(nil), c.Devices...),
		Metadata:  map[string]string{},
	}
	if c.Topo != nil {
		plan.TopologyName = c.Topo.Name
	}
	plan.Op.Ranks = append([]int(nil), c.Ranks...)
	plan.Op.Devices = append([]string(nil), c.Devices...)
	return plan
}

// Flow builds a transfer between two rank positions, attaching physical route
// metadata when a topology is available.
func (c *PlanContext) Flow(phase, kind string, srcPos, dstPos int, bytes float64, channel int) FlowTransfer {
	t := FlowTransfer{
		Phase:   phase,
		Kind:    kind,
		SrcRank: c.Ranks[srcPos],
		DstRank: c.Ranks[dstPos],
		Bytes:   bytes,
		Channel: channel,
	}
	if len(c.Devices) == c.P {
		t.SrcDevice = c.Devices[srcPos]
		t.DstDevice = c.Devices[dstPos]
		if c.Router != nil {
			info := c.Router.Route(t.SrcDevice, t.DstDevice)
			t.Links = info.Links
			t.Hops = info.Hops
			t.LatencyNs = info.LatencyNs
		}
	}
	return t
}

// FlowDevices builds a device-to-device transfer not tied to participating
// ranks (for example GPU -> NVSwitch).
func (c *PlanContext) FlowDevices(phase, kind string, srcRank int, srcDev string, dstRank int, dstDev string, bytes float64) FlowTransfer {
	t := FlowTransfer{
		Phase:     phase,
		Kind:      kind,
		SrcRank:   srcRank,
		DstRank:   dstRank,
		SrcDevice: srcDev,
		DstDevice: dstDev,
		Bytes:     bytes,
	}
	if c.Router != nil && srcDev != "" && dstDev != "" {
		info := c.Router.Route(srcDev, dstDev)
		t.Links = info.Links
		t.Hops = info.Hops
		t.LatencyNs = info.LatencyNs
	}
	return t
}

// FlowMulticast builds a one-to-many transfer from a switch (or any device) to
// a set of participant ranks.
func (c *PlanContext) FlowMulticast(phase, kind string, srcDev string, dstPositions []int, bytes float64) FlowTransfer {
	t := FlowTransfer{
		Phase:     phase,
		Kind:      kind,
		SrcRank:   -1,
		DstRank:   -1,
		SrcDevice: srcDev,
		Bytes:     bytes,
		Multicast: true,
		Channel:   0,
	}
	for _, pos := range dstPositions {
		if pos < 0 || pos >= c.P {
			continue
		}
		t.DstRanks = append(t.DstRanks, c.Ranks[pos])
		if pos < len(c.Devices) {
			t.DstDevices = append(t.DstDevices, c.Devices[pos])
		}
	}
	return t
}

// PopulatePaths attaches physical route data to every non-multicast transfer
// that lacks it, and returns the plan.
func PopulatePaths(plan *AlgoPlan, ctx *PlanContext) *AlgoPlan {
	if plan == nil || ctx == nil || ctx.Router == nil {
		return plan
	}
	for ri := range plan.Rounds {
		for ti := range plan.Rounds[ri].Transfers {
			t := &plan.Rounds[ri].Transfers[ti]
			if len(t.Links) > 0 || t.SrcDevice == "" || t.DstDevice == "" {
				continue
			}
			info := ctx.Router.Route(t.SrcDevice, t.DstDevice)
			t.Links = info.Links
			t.Hops = info.Hops
			t.LatencyNs = info.LatencyNs
		}
	}
	return plan
}

// AlphaBetaModel is the classic Hockney alpha-beta cost model.
type AlphaBetaModel struct {
	AlphaNs       float64 `json:"alpha_ns"`
	LinkBandwidth float64 `json:"link_bandwidth_gbs"`
}

// DefaultAlphaBetaModel inspects the topology for a representative link
// bandwidth and uses a 1 microsecond per-step startup latency.
func DefaultAlphaBetaModel(topo *topology.TopologyGraph) AlphaBetaModel {
	m := AlphaBetaModel{AlphaNs: 1000, LinkBandwidth: 100}
	if topo == nil {
		return m
	}
	sum, n := 0.0, 0
	maxBW := 0.0
	for _, l := range topo.Links {
		if l.BandwidthGBs > 0 {
			sum += l.BandwidthGBs
			n++
			if l.BandwidthGBs > maxBW {
				maxBW = l.BandwidthGBs
			}
		}
	}
	if n > 0 {
		m.LinkBandwidth = sum / float64(n)
	}
	if topo.Kind == topology.TopologyKindNVL72 && n > 0 {
		m.LinkBandwidth = maxBW
	}
	return m
}

// AlphaBetaBounds is the theoretical timing envelope of a plan.
type AlphaBetaBounds struct {
	Ranks                 int     `json:"ranks"`
	Rounds                int     `json:"rounds"`
	PerRankBytes          float64 `json:"per_rank_bytes"`
	MaxRoundBytesPerRank  float64 `json:"max_round_bytes_per_rank"`
	LatencyNs             float64 `json:"latency_ns"`
	PerRoundSerialNs      float64 `json:"per_round_serial_ns"`
	SerialNs              float64 `json:"serial_ns"`
	UpperBoundNs          float64 `json:"upper_bound_ns"`
	LowerBoundNs          float64 `json:"lower_bound_ns"`
	LatencyLowerBoundNs   float64 `json:"latency_lower_bound_ns"`
	BandwidthLowerBoundNs float64 `json:"bandwidth_lower_bound_ns"`
	AlphaNs               float64 `json:"alpha_ns"`
	LinkBandwidthGBs      float64 `json:"link_bandwidth_gbs"`
}

// ComputeAlphaBetaBounds computes latency, bandwidth, and per-round serialized
// bounds for a plan under the alpha-beta model.
func ComputeAlphaBetaBounds(plan *AlgoPlan, model AlphaBetaModel) AlphaBetaBounds {
	out := AlphaBetaBounds{AlphaNs: model.AlphaNs, LinkBandwidthGBs: model.LinkBandwidth}
	if plan == nil {
		return out
	}
	if model.AlphaNs <= 0 {
		model.AlphaNs = 1000
	}
	if model.LinkBandwidth <= 0 {
		model.LinkBandwidth = 100
	}
	out.Ranks = len(plan.Ranks)
	out.Rounds = len(plan.Rounds)
	out.PerRankBytes = plan.Op.Bytes
	for _, r := range plan.Rounds {
		sent := map[int]float64{}
		recv := map[int]float64{}
		for _, t := range r.Transfers {
			if !t.Multicast {
				sent[t.SrcRank] += t.Bytes
			}
			if t.Multicast {
				for _, d := range t.DstRanks {
					recv[d] += t.Bytes
				}
			} else if t.DstRank >= 0 {
				recv[t.DstRank] += t.Bytes
			}
		}
		roundMax := 0.0
		for rank := range unionRanks(sent, recv) {
			port := math.Max(sent[rank], recv[rank])
			if port > roundMax {
				roundMax = port
			}
		}
		if roundMax > out.MaxRoundBytesPerRank {
			out.MaxRoundBytesPerRank = roundMax
		}
		out.PerRoundSerialNs += roundMax / (model.LinkBandwidth * 1e9) * 1e9
	}
	out.LatencyNs = float64(out.Rounds) * model.AlphaNs
	out.SerialNs = out.PerRoundSerialNs
	out.UpperBoundNs = out.LatencyNs + out.SerialNs
	// Lower bound: log2(P) latency steps for reduction + distribution and at
	// least ring-equivalent bandwidth time 2*(P-1)/P * bytes / BW.
	if out.Ranks > 1 {
		logP := int(math.Ceil(math.Log2(float64(out.Ranks))))
		out.LatencyLowerBoundNs = 2 * float64(logP) * model.AlphaNs
		out.BandwidthLowerBoundNs = 2 * (float64(out.Ranks-1) / float64(out.Ranks)) * plan.Op.Bytes / (model.LinkBandwidth * 1e9) * 1e9
		out.LowerBoundNs = out.LatencyLowerBoundNs + out.BandwidthLowerBoundNs
	}
	return out
}

func unionRanks(a, b map[int]float64) map[int]bool {
	out := make(map[int]bool, len(a)+len(b))
	for k := range a {
		out[k] = true
	}
	for k := range b {
		out[k] = true
	}
	return out
}

// TheoreticalLowerBoundNs exposes the alpha-beta lower bound directly.
func TheoreticalLowerBoundNs(ranks int, bytes, alphaNs, linkBandwidthGBs float64) float64 {
	if ranks <= 1 || bytes <= 0 || linkBandwidthGBs <= 0 {
		return 0
	}
	logP := math.Ceil(math.Log2(float64(ranks)))
	alpha := alphaNs
	if alpha < 0 {
		alpha = 0
	}
	return 2*logP*alpha + 2*float64(ranks-1)/float64(ranks)*bytes/(linkBandwidthGBs*1e9)*1e9
}

func sortedRanksCopy(ranks []int) []int {
	out := append([]int(nil), ranks...)
	sort.Ints(out)
	return out
}
