package collectives

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// Bandwidth math uses bytes / ns = GB/s because 1 GB/s = 1 byte/ns.

// AlgBWGBs returns the algorithmic (message) bandwidth in GB/s: the full
// logical buffer divided by elapsed time.
func AlgBWGBs(bytes, timeNs float64) float64 {
	if bytes <= 0 || timeNs <= 0 || math.IsNaN(timeNs) || math.IsInf(timeNs, 0) {
		return 0
	}
	return bytes / timeNs
}

// BusBWGBs scales algorithmic bandwidth by the bus factor (effective bytes
// moved per logical buffer byte per rank).
func BusBWGBs(bytes, timeNs, busFactor float64) float64 {
	return AlgBWGBs(bytes, timeNs) * busFactor
}

// RingBusFactor returns the classic per-rank bus factor for ring-optimal
// collectives: 2*(P-1)/P for AllReduce and (P-1)/P for single-pass collectives.
func RingBusFactor(kind OpKind, ranks int) float64 {
	if ranks <= 1 {
		return 0
	}
	frac := float64(ranks-1) / float64(ranks)
	switch kind {
	case OpAllReduce:
		return 2 * frac
	case OpAllGather, OpReduceScatter, OpAllToAll:
		return frac
	case OpBroadcast, OpReduce, OpCollectivePermute:
		return 1
	}
	return 0
}

// PATBusFactor is identical to the ring traffic factor: PAT reduces latency
// to log2(P) rounds without increasing ideal per-rank volume.
func PATBusFactor(kind OpKind, ranks int) float64 { return RingBusFactor(kind, ranks) }

// balancedTreeHeight returns the maximum depth of a heap-shaped binary tree
// over n nodes (0 for n <= 1).
func balancedTreeHeight(n int) int {
	if n <= 1 {
		return 0
	}
	h := 0
	for (1<<(h+1))-1 < n {
		h++
	}
	return h
}

// TreeBusFactor returns the balanced binary-tree per-rank bus factor upper
// bound for AllReduce (height of the balanced tree). It is used as the
// analytical curve for Double Binary Tree schedules.
func TreeBusFactor(kind OpKind, ranks int) float64 {
	if kind == OpAllReduce && ranks > 1 {
		return float64(maxInt(balancedTreeHeight(ranks), 1))
	}
	return RingBusFactor(kind, ranks)
}

// NVLSBusFactor returns 1 for AllReduce: each GPU sends one copy to the
// NVSwitch, which performs in-network reduction and multicast.
func NVLSBusFactor(kind OpKind, ranks int) float64 {
	if kind == OpAllReduce && ranks > 1 {
		return 1
	}
	return RingBusFactor(kind, ranks)
}

// HierarchicalNVLSBusFactor returns the leader-rank bus factor for a
// hierarchical NVLS AllReduce with r rack groups: local up + local down (2)
// plus the inter-rack leader reduce/all-gather ring factor.
func HierarchicalNVLSBusFactor(kind OpKind, racks int) float64 {
	if kind != OpAllReduce || racks <= 0 {
		return RingBusFactor(kind, racks)
	}
	return 2 + RingBusFactor(OpAllReduce, racks)
}

// TheoreticalBusFactor returns the analytical bus factor for an algorithm and
// collective kind. The optional groups argument supplies rack-group count for
// hierarchical collectives.
func TheoreticalBusFactor(algorithm string, kind OpKind, ranks int, groups ...int) float64 {
	algo := strings.ToLower(strings.TrimSpace(algorithm))
	rackCount := ranks
	if len(groups) > 0 && groups[0] > 0 {
		rackCount = groups[0]
	}
	switch {
	case strings.Contains(algo, "hierarchical-nvls"):
		return HierarchicalNVLSBusFactor(kind, rackCount)
	case strings.Contains(algo, "nvls"):
		return NVLSBusFactor(kind, ranks)
	case strings.Contains(algo, "tree"):
		return TreeBusFactor(kind, ranks)
	case strings.Contains(algo, "pat"):
		return PATBusFactor(kind, ranks)
	case strings.Contains(algo, "halving-doubling"):
		return RingBusFactor(kind, ranks)
	default:
		return RingBusFactor(kind, ranks)
	}
}

// EffectiveBusFactor returns the maximum per-rank bytes sent divided by the
// logical message size of a concrete plan.
func EffectiveBusFactor(plan *AlgoPlan) float64 {
	if plan == nil || plan.Op.Bytes <= 0 {
		return 0
	}
	return plan.BytesPerRankSent / plan.Op.Bytes
}

func planRackGroups(plan *AlgoPlan) []int {
	if plan == nil {
		return nil
	}
	s := plan.Metadata["racks"]
	if s == "" {
		return nil
	}
	n, err := strconv.Atoi(s)
	if err != nil || n <= 0 {
		return nil
	}
	return []int{n}
}

// TheoreticalBusFactorForPlan resolves the analytical bus factor using the
// plan's algorithm, rank count, and rack metadata.
func TheoreticalBusFactorForPlan(plan *AlgoPlan) float64 {
	if plan == nil {
		return 0
	}
	return TheoreticalBusFactor(plan.Algorithm, plan.Op.Kind, len(plan.Ranks), planRackGroups(plan)...)
}

// AnalyticalRounds returns the step-round count of the closed-form collective
// curve (not necessarily identical to a concrete plan's emitted rounds).
func AnalyticalRounds(algorithm string, kind OpKind, ranks int, groups ...int) int {
	if ranks <= 1 {
		return 0
	}
	algo := strings.ToLower(strings.TrimSpace(algorithm))
	rackCount := ranks
	if len(groups) > 0 && groups[0] > 0 {
		rackCount = groups[0]
	}
	switch {
	case strings.Contains(algo, "nvls") && !strings.Contains(algo, "hierarchical"):
		return 2
	case strings.Contains(algo, "hierarchical-nvls"):
		return 4 + 2*HDVirtualIterations(rackCount)
	case strings.Contains(algo, "tree"):
		return 2 * balancedTreeHeight(ranks)
	case strings.Contains(algo, "pat"):
		return PATRankRounds(ranks, kind)
	case strings.Contains(algo, "halving-doubling"):
		L := HDVirtualIterations(ranks)
		if kind == OpAllReduce {
			return 2 * L
		}
		return L
	case strings.Contains(algo, "hierarchical-alltoall"):
		return maxInt(rackCount-1, 0) + 2
	default:
		return maxInt(ranks-1, 0) * boolToInt(kind == OpAllReduce)
	}
}

func boolToInt(b bool) int {
	if b {
		return 2
	}
	return 1
}

// AnalyticalTimeNs computes the closed-form alpha-beta completion time:
// rounds * alpha + bytes * busFactor / linkBandwidth (all in ns).
func AnalyticalTimeNs(algorithm string, kind OpKind, ranks int, bytes, linkBWGBs, alphaNs float64, groups ...int) float64 {
	if ranks <= 1 || bytes <= 0 {
		return 0
	}
	if linkBWGBs <= 0 {
		linkBWGBs = 100
	}
	if alphaNs < 0 {
		alphaNs = 0
	}
	rounds := AnalyticalRounds(algorithm, kind, ranks, groups...)
	factor := TheoreticalBusFactor(algorithm, kind, ranks, groups...)
	return float64(rounds)*alphaNs + bytes*factor/linkBWGBs
}

// BandwidthReport compares simulated or supplied timing against analytical
// AlgBW/BusBW curves for a collective.
type BandwidthReport struct {
	Algorithm           string  `json:"algorithm"`
	Kind                OpKind  `json:"kind"`
	Ranks               int     `json:"ranks"`
	MessageBytes        float64 `json:"message_bytes"`
	TimeNs              float64 `json:"time_ns"`
	AlgBWGBs            float64 `json:"alg_bw_gbs"`
	BusBWGBs            float64 `json:"bus_bw_gbs"`
	BusFactor           float64 `json:"bus_factor"`
	EffectiveBusFactor  float64 `json:"effective_bus_factor"`
	EffectiveBusBWGBs   float64 `json:"effective_bus_bw_gbs"`
	TheoreticalTimeNs   float64 `json:"theoretical_time_ns"`
	TheoreticalAlgBWGBs float64 `json:"theoretical_alg_bw_gbs"`
	TheoreticalBusBWGBs float64 `json:"theoretical_bus_bw_gbs"`
	WireBytes           float64 `json:"wire_bytes"`
	PeakLinkBWGBs       float64 `json:"peak_link_bw_gbs,omitempty"`
	Utilization         float64 `json:"utilization,omitempty"`
}

// ComputeBandwidth calculates AlgBW and BusBW for a concrete plan at a
// simulated completion time, and compares them against the analytical curve.
func ComputeBandwidth(plan *AlgoPlan, simulatedNs, peakLinkBWGBs float64) BandwidthReport {
	rep := BandwidthReport{Algorithm: plan.Algorithm, Kind: plan.Op.Kind, Ranks: len(plan.Ranks), MessageBytes: plan.Op.Bytes, TimeNs: simulatedNs, WireBytes: plan.WireBytes, PeakLinkBWGBs: peakLinkBWGBs}
	factor := TheoreticalBusFactorForPlan(plan)
	rep.BusFactor = factor
	rep.EffectiveBusFactor = EffectiveBusFactor(plan)
	rep.AlgBWGBs = AlgBWGBs(rep.MessageBytes, simulatedNs)
	rep.BusBWGBs = BusBWGBs(rep.MessageBytes, simulatedNs, factor)
	rep.EffectiveBusBWGBs = rep.AlgBWGBs * rep.EffectiveBusFactor
	alpha := 1000.0
	bw := peakLinkBWGBs
	if bw <= 0 {
		bw = 100
	}
	rep.TheoreticalTimeNs = AnalyticalTimeNs(plan.Algorithm, plan.Op.Kind, rep.Ranks, rep.MessageBytes, bw, alpha, planRackGroups(plan)...)
	rep.TheoreticalAlgBWGBs = AlgBWGBs(rep.MessageBytes, rep.TheoreticalTimeNs)
	rep.TheoreticalBusBWGBs = BusBWGBs(rep.MessageBytes, rep.TheoreticalTimeNs, factor)
	if peakLinkBWGBs > 0 {
		rep.Utilization = rep.BusBWGBs / peakLinkBWGBs
	}
	return rep
}

// ComputeAnalyticalBandwidth evaluates closed-form AlgBW/BusBW curves directly
// without a concrete plan.
func ComputeAnalyticalBandwidth(algorithm string, kind OpKind, ranks int, bytes, simulatedNs, linkBWGBs, alphaNs float64, groups ...int) BandwidthReport {
	rep := BandwidthReport{
		Algorithm:     algorithm,
		Kind:          kind,
		Ranks:         ranks,
		MessageBytes:  bytes,
		TimeNs:        simulatedNs,
		BusFactor:     TheoreticalBusFactor(algorithm, kind, ranks, groups...),
		PeakLinkBWGBs: linkBWGBs,
	}
	rep.AlgBWGBs = AlgBWGBs(bytes, simulatedNs)
	rep.BusBWGBs = BusBWGBs(bytes, simulatedNs, rep.BusFactor)
	rep.TheoreticalTimeNs = AnalyticalTimeNs(algorithm, kind, ranks, bytes, linkBWGBs, alphaNs, groups...)
	rep.TheoreticalAlgBWGBs = AlgBWGBs(bytes, rep.TheoreticalTimeNs)
	rep.TheoreticalBusBWGBs = BusBWGBs(bytes, rep.TheoreticalTimeNs, rep.BusFactor)
	if linkBWGBs > 0 {
		rep.Utilization = rep.BusBWGBs / linkBWGBs
	}
	return rep
}

// BandwidthSummary returns a compact human-readable AlgBW/BusBW line.
func BandwidthSummary(r BandwidthReport) string {
	return fmt.Sprintf("%s %s ranks=%d algBW=%.2f GB/s busBW=%.2f GB/s (factor=%.3f, effFactor=%.3f)",
		r.Algorithm, r.Kind, r.Ranks, r.AlgBWGBs, r.BusBWGBs, r.BusFactor, r.EffectiveBusFactor)
}
