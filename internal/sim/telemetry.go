package sim

import (
	"fmt"
	"math"
	"sort"
)

// UtilizationSample captures link utilization over one fixed time bin.
type UtilizationSample struct {
	LinkID      string  `json:"link_id"`
	StartNs     float64 `json:"start_ns"`
	EndNs       float64 `json:"end_ns"`
	Utilization float64 `json:"utilization"`
	ActiveFlows int     `json:"active_flows"`
	Bytes       float64 `json:"bytes"`
}

// CongestionSpike is a contiguous interval of saturated or contended link use.
type CongestionSpike struct {
	LinkID          string  `json:"link_id"`
	StartNs         float64 `json:"start_ns"`
	EndNs           float64 `json:"end_ns"`
	PeakUtilization float64 `json:"peak_utilization"`
	ActiveFlows     int     `json:"active_flows"`
}

// TelemetryReport aggregates per-link time series and detected hot intervals.
type TelemetryReport struct {
	BinNs            float64                        `json:"bin_ns"`
	Series           map[string][]UtilizationSample `json:"series"`
	Spikes           []CongestionSpike              `json:"spikes"`
	MeanUtilization  float64                        `json:"mean_utilization"`
	PeakUtilization  float64                        `json:"peak_utilization"`
	TotalBytes       float64                        `json:"total_bytes"`
	CongestionEvents int                            `json:"congestion_events"`
}

// BuildTelemetry extracts per-link utilization time series from a simulator's
// fair-share link timelines and detects congestion spikes.
func BuildTelemetry(s *Simulator, binNs float64) *TelemetryReport {
	if binNs <= 0 {
		binNs = 1000
	}
	rep := &TelemetryReport{BinNs: binNs, Series: map[string][]UtilizationSample{}}
	if s == nil {
		return rep
	}
	ids := make([]string, 0, len(s.Links.links))
	for id := range s.Links.links {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	sumUtil, count := 0.0, 0
	for _, id := range ids {
		l := s.Links.links[id]
		bins := map[int]*UtilizationSample{}
		for _, seg := range l.segments {
			if seg.end <= seg.start || seg.active <= 0 {
				continue
			}
			first := int(math.Floor(seg.start / binNs))
			last := int(math.Floor((seg.end - 1e-9) / binNs))
			for b := first; b <= last; b++ {
				bs, be := float64(b)*binNs, float64(b+1)*binNs
				lo := math.Max(bs, seg.start)
				hi := math.Min(be, seg.end)
				dt := hi - lo
				if dt <= 0 {
					continue
				}
				sample := bins[b]
				if sample == nil {
					sample = &UtilizationSample{LinkID: id, StartNs: bs, EndNs: be}
					bins[b] = sample
				}
				rate := l.effectiveBW()
				sample.Bytes += rate * dt // aggregate link throughput under fair share
				if seg.active > sample.ActiveFlows {
					sample.ActiveFlows = seg.active
				}
			}
		}
		keys := make([]int, 0, len(bins))
		for b := range bins {
			keys = append(keys, b)
		}
		sort.Ints(keys)
		for _, b := range keys {
			sample := bins[b]
			if l.bandwidthGBs > 0 {
				sample.Utilization = math.Min(1.5, sample.Bytes/(l.bandwidthGBs*binNs))
			}
			rep.Series[id] = append(rep.Series[id], *sample)
			rep.TotalBytes += sample.Bytes
			sumUtil += sample.Utilization
			count++
			if sample.Utilization > rep.PeakUtilization {
				rep.PeakUtilization = sample.Utilization
			}
		}
	}
	if count > 0 {
		rep.MeanUtilization = sumUtil / float64(count)
	}
	rep.Spikes = DetectCongestionSpikes(rep.Series, 0.9)
	rep.CongestionEvents = len(rep.Spikes)
	return rep
}

// DetectCongestionSpikes merges consecutive utilized bins into spike intervals.
func DetectCongestionSpikes(series map[string][]UtilizationSample, threshold float64) []CongestionSpike {
	if threshold <= 0 {
		threshold = 0.9
	}
	spikes := make([]CongestionSpike, 0)
	ids := make([]string, 0, len(series))
	for id := range series {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	for _, id := range ids {
		samples := series[id]
		if len(samples) == 0 {
			continue
		}
		open := false
		var cur CongestionSpike
		flush := func() {
			if open {
				spikes = append(spikes, cur)
				open = false
			}
		}
		for _, sample := range samples {
			hot := sample.Utilization >= threshold || sample.ActiveFlows >= 2
			if !hot {
				flush()
				continue
			}
			if !open {
				open = true
				cur = CongestionSpike{
					LinkID: id, StartNs: sample.StartNs, EndNs: sample.EndNs,
					PeakUtilization: sample.Utilization, ActiveFlows: sample.ActiveFlows,
				}
				continue
			}
			cur.EndNs = sample.EndNs
			if sample.Utilization > cur.PeakUtilization {
				cur.PeakUtilization = sample.Utilization
			}
			if sample.ActiveFlows > cur.ActiveFlows {
				cur.ActiveFlows = sample.ActiveFlows
			}
		}
		flush()
	}
	sort.Slice(spikes, func(i, j int) bool {
		a, b := spikes[i], spikes[j]
		if a.PeakUtilization != b.PeakUtilization {
			return a.PeakUtilization > b.PeakUtilization
		}
		if a.EndNs-a.StartNs != b.EndNs-b.StartNs {
			return a.EndNs-a.StartNs > b.EndNs-b.StartNs
		}
		return a.LinkID < b.LinkID
	})
	return spikes
}

// TelemetrySummary returns a compact summary of utilization and spikes.
func TelemetrySummary(rep *TelemetryReport) string {
	if rep == nil {
		return "<nil telemetry>"
	}
	return fmt.Sprintf("links=%d meanUtil=%.1f%% peakUtil=%.1f%% bytes=%.0f spikes=%d",
		len(rep.Series), rep.MeanUtilization*100, rep.PeakUtilization*100, rep.TotalBytes, rep.CongestionEvents)
}
