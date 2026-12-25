package scheduler

import "fmt"

// CounterSample is one timestamped value on a Perfetto counter track.
type CounterSample struct {
	TimeMs float64        `json:"time_ms"`
	Value  float64        `json:"value"`
	Args   map[string]any `json:"args,omitempty"`
}

// CounterSeries is a named Perfetto counter track.
type CounterSeries struct {
	Name    string          `json:"name"`
	Cat     string          `json:"cat,omitempty"`
	Unit    string          `json:"unit,omitempty"`
	Pid     int             `json:"pid"`
	Tid     int             `json:"tid"`
	Samples []CounterSample `json:"samples"`
}

// CounterTrackIDs returns deterministic PID/TID lanes for the three standard
// counter families (link utilization, HBM occupancy, active collectives).
func CounterTrackIDs(rank int) (linkPid, hbmPid, activePid, tid int) {
	base := 1000 + rank*10
	return base, base + 1, base + 2, 0
}

// AddCounterTracks appends counter ("C") events for every sample in series.
func AddCounterTracks(trace *PerfettoTrace, series []CounterSeries) {
	if trace == nil {
		return
	}
	for _, s := range series {
		for _, sample := range s.Samples {
			args := map[string]any{}
			for k, v := range sample.Args {
				args[k] = v
			}
			if s.Unit != "" {
				args["unit"] = s.Unit
			}
			trace.AddCounter(s.Name, s.Cat, sample.TimeMs*1000, s.Pid, s.Tid, sample.Value, args)
		}
	}
}

// CounterTracksFromSeries builds a standalone counter-only Perfetto trace.
func CounterTracksFromSeries(series []CounterSeries) *PerfettoTrace {
	trace := NewPerfettoTrace()
	trace.Metadata["counter_tracks"] = len(series)
	AddCounterTracks(trace, series)
	return trace
}

// StandardCounterSeries builds the three canonical counter series from raw
// sampled values so pipeline callers can feed simulation telemetry directly.
func StandardCounterSeries(rank int, linkUtilPct, hbmGB, activeCollectives []CounterSample) []CounterSeries {
	linkPid, hbmPid, activePid, tid := CounterTrackIDs(rank)
	return []CounterSeries{
		{Name: "Link Util %", Cat: "telemetry", Unit: "%", Pid: linkPid, Tid: tid, Samples: linkUtilPct},
		{Name: "HBM GB", Cat: "telemetry", Unit: "GB", Pid: hbmPid, Tid: tid, Samples: hbmGB},
		{Name: "Active Collectives", Cat: "telemetry", Unit: "count", Pid: activePid, Tid: tid, Samples: activeCollectives},
	}
}

// CounterSummary returns a compact deterministic summary of counter tracks.
func CounterSummary(series []CounterSeries) string {
	samples := 0
	for _, s := range series {
		samples += len(s.Samples)
	}
	return fmt.Sprintf("tracks=%d samples=%d", len(series), samples)
}
