package collectives

import (
	"fmt"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// DefaultHotSpotRatio is the per-link load ratio above the mean at which a
// link is flagged as a congestion hot spot.
const DefaultHotSpotRatio = 1.5

// LinkLoad summarizes the traffic carried by one physical link.
type LinkLoad struct {
	LinkID         string  `json:"link_id"`
	Bytes          float64 `json:"bytes"`
	Flows          int     `json:"flows"`
	ActiveRounds   int     `json:"active_rounds"`
	PeakRoundBytes float64 `json:"peak_round_bytes"`
	BandwidthGBs   float64 `json:"bandwidth_gbs,omitempty"`
	LoadNs         float64 `json:"load_ns,omitempty"`
	MeanRatio      float64 `json:"mean_ratio,omitempty"`
	Congested      bool    `json:"congested"`
}

// HopHistogramEntry counts transfers and bytes at one physical hop count.
type HopHistogramEntry struct {
	Hops      int     `json:"hops"`
	Transfers int     `json:"transfers"`
	Bytes     float64 `json:"bytes"`
}

// LinkAggregationReport holds per-link loads, hop histogram, and hot-spot
// detection results for one collective plan.
type LinkAggregationReport struct {
	PlanID         string               `json:"plan_id"`
	Algorithm      string               `json:"algorithm"`
	TopologyName   string               `json:"topology_name,omitempty"`
	Links          map[string]*LinkLoad `json:"links"`
	OrderedLinks   []*LinkLoad          `json:"ordered_links"`
	HopHistogram   []HopHistogramEntry  `json:"hop_histogram"`
	TotalFlowBytes float64              `json:"total_flow_bytes"`
	TotalLinkBytes float64              `json:"total_link_bytes"`
	UnroutedFlows  int                  `json:"unrouted_flows"`
	CongestedLinks int                  `json:"congested_links"`
	MeanLinkBytes  float64              `json:"mean_link_bytes"`
	MaxLinkBytes   float64              `json:"max_link_bytes"`
	HottestLink    string               `json:"hottest_link,omitempty"`
}

// AggregatePlanLinks aggregates every routed flow across physical links and
// builds a hop-count histogram plus congestion hot-spot flags.
func AggregatePlanLinks(plan *AlgoPlan, topo *topology.TopologyGraph) *LinkAggregationReport {
	rep := &LinkAggregationReport{Links: map[string]*LinkLoad{}}
	if plan == nil {
		return rep
	}
	rep.PlanID = plan.ID
	rep.Algorithm = plan.Algorithm
	if topo != nil {
		rep.TopologyName = topo.Name
	}
	hops := map[int]*HopHistogramEntry{}
	getLink := func(id string) *LinkLoad {
		l, ok := rep.Links[id]
		if !ok {
			l = &LinkLoad{LinkID: id}
			if topo != nil {
				if pl := topo.Link(id); pl != nil {
					l.BandwidthGBs = pl.BandwidthGBs
				}
			}
			rep.Links[id] = l
		}
		return l
	}
	for _, round := range plan.Rounds {
		roundBytes := map[string]float64{}
		for _, f := range round.Transfers {
			rep.TotalFlowBytes += f.Bytes
			hopCount := f.Hops
			if hopCount == 0 && len(f.Links) > 0 {
				hopCount = len(f.Links)
			}
			entry, ok := hops[hopCount]
			if !ok {
				entry = &HopHistogramEntry{Hops: hopCount}
				hops[hopCount] = entry
			}
			entry.Transfers++
			entry.Bytes += f.Bytes
			if len(f.Links) == 0 {
				rep.UnroutedFlows++
				continue
			}
			for _, lid := range f.Links {
				if lid == "" {
					continue
				}
				l := getLink(lid)
				l.Bytes += f.Bytes
				l.Flows++
				roundBytes[lid] += f.Bytes
			}
		}
		for lid, bytes := range roundBytes {
			l := getLink(lid)
			l.ActiveRounds++
			if bytes > l.PeakRoundBytes {
				l.PeakRoundBytes = bytes
			}
		}
	}
	rep.HopHistogram = make([]HopHistogramEntry, 0, len(hops))
	for _, e := range hops {
		rep.HopHistogram = append(rep.HopHistogram, *e)
	}
	sort.Slice(rep.HopHistogram, func(i, j int) bool {
		return rep.HopHistogram[i].Hops < rep.HopHistogram[j].Hops
	})
	rep.OrderedLinks = make([]*LinkLoad, 0, len(rep.Links))
	for _, l := range rep.Links {
		rep.TotalLinkBytes += l.Bytes
		if l.BandwidthGBs > 0 {
			l.LoadNs = l.Bytes / l.BandwidthGBs
		}
		rep.OrderedLinks = append(rep.OrderedLinks, l)
	}
	if len(rep.OrderedLinks) > 0 {
		rep.MeanLinkBytes = rep.TotalLinkBytes / float64(len(rep.OrderedLinks))
	}
	for _, l := range rep.OrderedLinks {
		if rep.MeanLinkBytes > 0 {
			l.MeanRatio = l.Bytes / rep.MeanLinkBytes
		}
		l.Congested = l.MeanRatio >= DefaultHotSpotRatio
		if l.Congested {
			rep.CongestedLinks++
		}
	}
	sort.Slice(rep.OrderedLinks, func(i, j int) bool {
		a, b := rep.OrderedLinks[i], rep.OrderedLinks[j]
		if a.Bytes != b.Bytes {
			return a.Bytes > b.Bytes
		}
		if a.LoadNs != b.LoadNs {
			return a.LoadNs > b.LoadNs
		}
		return a.LinkID < b.LinkID
	})
	if len(rep.OrderedLinks) > 0 {
		rep.HottestLink = rep.OrderedLinks[0].LinkID
		rep.MaxLinkBytes = rep.OrderedLinks[0].Bytes
	}
	return rep
}

// HopCountHistogram returns the sorted hop-count histogram for plan.
func HopCountHistogram(plan *AlgoPlan) []HopHistogramEntry {
	return AggregatePlanLinks(plan, nil).HopHistogram
}

// HotSpotLinks returns up to topN links sorted by descending load. Non-positive
// topN returns every aggregated link.
func HotSpotLinks(report *LinkAggregationReport, topN int) []LinkLoad {
	if report == nil {
		return nil
	}
	n := len(report.OrderedLinks)
	if topN > 0 && topN < n {
		n = topN
	}
	out := make([]LinkLoad, 0, n)
	for i := 0; i < n; i++ {
		out = append(out, *report.OrderedLinks[i])
	}
	return out
}

// LinkCongestionSummary returns a short textual description of the hottest
// link and aggregate hop distribution.
func LinkCongestionSummary(report *LinkAggregationReport) string {
	if report == nil {
		return "<nil aggregation>"
	}
	return fmt.Sprintf("links=%d flow_bytes=%.0f link_bytes=%.0f hottest=%s(%.0f) congested=%d",
		len(report.Links), report.TotalFlowBytes, report.TotalLinkBytes,
		report.HottestLink, report.MaxLinkBytes, report.CongestedLinks)
}
