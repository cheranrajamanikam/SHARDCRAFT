package api

import (
	"math"
	"net/http"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/internal/scheduler"
	"github.com/cheranrajamanikam/shardcraft/internal/shardy"
	"github.com/cheranrajamanikam/shardcraft/internal/sim"
	"github.com/cheranrajamanikam/shardcraft/internal/topology"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func init() {
	routeRegistrars = append(routeRegistrars, registerSimulateRoutes)
}

func registerSimulateRoutes(mux *http.ServeMux, s *Server) {
	mux.HandleFunc("POST /api/v1/simulate", s.handleSimulate)
}

// LinkTelemetry is a UI-friendly per-link view combining physical metadata,
// simulated utilization, and active chaos faults.
type LinkTelemetry struct {
	ID              string  `json:"id"`
	Src             string  `json:"src"`
	Dst             string  `json:"dst"`
	Kind            string  `json:"kind"`
	BandwidthGBs    float64 `json:"bandwidth_gbs"`
	LatencyNs       float64 `json:"latency_ns"`
	Down            bool    `json:"down"`
	Throttle        float64 `json:"throttle"`
	PeakUtilization float64 `json:"peak_utilization"`
	MeanUtilization float64 `json:"mean_utilization"`
	Bytes           float64 `json:"bytes"`
	ActiveFlows     int     `json:"active_flows"`
	Congested       bool    `json:"congested"`
	Fault           string  `json:"fault,omitempty"`
}

// UtilizationPoint is one aggregated time bin across all links.
type UtilizationPoint struct {
	TimeNs      float64 `json:"time_ns"`
	Utilization float64 `json:"utilization"`
	Peak        float64 `json:"peak"`
	ActiveFlows int     `json:"active_flows"`
	Bytes       float64 `json:"bytes"`
}

// CollectivePackets bundles sampled 3D packet frames for one collective.
type CollectivePackets struct {
	CollectiveID string            `json:"collective_id"`
	OpKind       string            `json:"op_kind"`
	Algorithm    string            `json:"algorithm"`
	DurationNs   float64           `json:"duration_ns"`
	Frames       []sim.PacketFrame `json:"frames"`
}

// CollectiveRun is the API projection of one planned and simulated collective.
type CollectiveRun struct {
	ID         string                     `json:"id"`
	Kind       string                     `json:"kind"`
	Tensor     string                     `json:"tensor,omitempty"`
	Axis       string                     `json:"axis,omitempty"`
	Axes       []string                   `json:"axes,omitempty"`
	Bytes      float64                    `json:"bytes"`
	Algorithm  string                     `json:"algorithm"`
	Plan       *collectives.AlgoPlan      `json:"plan"`
	Simulation *sim.SimulationResult      `json:"simulation"`
	Synthetic  shardy.SyntheticCollective `json:"synthetic"`
}

// SimulateResponse is the complete studio payload for one simulation run.
type SimulateResponse struct {
	Summary           sim.SimulationSummary         `json:"summary"`
	Metrics           scheduler.StepMetrics         `json:"metrics"`
	Graph             *ir.ComputationGraph          `json:"graph"`
	Topology          *topology.TopologyGraph       `json:"topology"`
	Shardings         map[string]ir.TensorSharding  `json:"shardings"`
	Synthesis         *shardy.SynthesisPlan         `json:"synthesis"`
	HBM               ir.HBMAnalysis                `json:"hbm"`
	Rounds            []shardy.RoundAudit           `json:"rounds"`
	Collectives       []CollectiveRun               `json:"collectives"`
	Packets           []CollectivePackets           `json:"packets"`
	Links             []LinkTelemetry               `json:"links"`
	UtilizationSeries []UtilizationPoint            `json:"utilization_series"`
	TelemetrySummary  *sim.TelemetryReport          `json:"telemetry_summary"`
	Gantt             *scheduler.DAGSchedule        `json:"gantt"`
	Overlap           *scheduler.OverlapReport      `json:"overlap"`
	Pipeline          *scheduler.PipelineSchedule   `json:"pipeline,omitempty"`
	Critical          *scheduler.CriticalPathReport `json:"critical"`
	Barrier           *sim.BarrierReport            `json:"barrier"`
	Chaos             []sim.FaultSpec               `json:"chaos,omitempty"`
	PerfettoBytes     int                           `json:"perfetto_bytes"`
}

func buildLinks(res *sim.PipelineResult) []LinkTelemetry {
	out := make([]LinkTelemetry, 0)
	if res == nil || res.Topology == nil {
		return out
	}
	faults := map[string]sim.FaultSpec{}
	if res.Chaos != nil {
		for _, f := range res.Chaos.Faults {
			if f.Target != "" {
				faults[f.Target] = f
			}
		}
	}
	spikes := map[string]bool{}
	if res.Telemetry != nil {
		for _, sp := range res.Telemetry.Spikes {
			spikes[sp.LinkID] = true
		}
	}
	for _, l := range res.Topology.Links {
		if l == nil {
			continue
		}
		lt := LinkTelemetry{
			ID: l.ID, Src: l.Src, Dst: l.Dst, Kind: l.Kind,
			BandwidthGBs: l.BandwidthGBs, LatencyNs: l.LatencyNs,
			Down: l.Down, Throttle: 1,
		}
		if f, ok := faults[l.ID]; ok {
			lt.Fault = string(f.Kind)
			switch f.Kind {
			case sim.FaultLinkDown:
				lt.Down = true
			case sim.FaultLinkThrottle, sim.FaultThermalThrottle:
				if f.Factor > 0 {
					lt.Throttle = f.Factor
				}
			}
		}
		if res.Telemetry != nil {
			if samples, ok := res.Telemetry.Series[l.ID]; ok && len(samples) > 0 {
				sumUtil := 0.0
				for _, s := range samples {
					sumUtil += s.Utilization
					if s.Utilization > lt.PeakUtilization {
						lt.PeakUtilization = s.Utilization
					}
					lt.Bytes += s.Bytes
					if s.ActiveFlows > lt.ActiveFlows {
						lt.ActiveFlows = s.ActiveFlows
					}
				}
				lt.MeanUtilization = sumUtil / float64(len(samples))
			}
		}
		lt.Congested = lt.PeakUtilization >= 0.85 || spikes[l.ID] || lt.Throttle < 1 || lt.Down
		out = append(out, lt)
	}
	return out
}

func buildUtilizationSeries(res *sim.PipelineResult) []UtilizationPoint {
	if res == nil || res.Telemetry == nil {
		return []UtilizationPoint{}
	}
	type acc struct {
		sum, peak, bytes float64
		flows, count     int
	}
	bins := map[float64]*acc{}
	for _, samples := range res.Telemetry.Series {
		for _, s := range samples {
			a := bins[s.StartNs]
			if a == nil {
				a = &acc{}
				bins[s.StartNs] = a
			}
			a.sum += s.Utilization
			if s.Utilization > a.peak {
				a.peak = s.Utilization
			}
			a.bytes += s.Bytes
			if s.ActiveFlows > a.flows {
				a.flows = s.ActiveFlows
			}
			a.count++
		}
	}
	times := make([]float64, 0, len(bins))
	for t := range bins {
		times = append(times, t)
	}
	sort.Float64s(times)
	out := make([]UtilizationPoint, 0, len(times))
	for _, t := range times {
		a := bins[t]
		mean := 0.0
		if a.count > 0 {
			mean = a.sum / float64(a.count)
		}
		out = append(out, UtilizationPoint{
			TimeNs: t, Utilization: mean, Peak: a.peak,
			ActiveFlows: a.flows, Bytes: a.bytes,
		})
	}
	return out
}

func buildCollectiveRuns(res *sim.PipelineResult) []CollectiveRun {
	out := make([]CollectiveRun, 0, len(res.Collectives))
	for _, pc := range res.Collectives {
		run := CollectiveRun{
			ID: pc.Op.ID, Kind: string(pc.Op.Kind), Tensor: pc.Synthetic.Tensor,
			Axis: pc.Synthetic.Axis, Axes: append([]string(nil), pc.Synthetic.Axes...),
			Bytes: pc.Op.Bytes, Algorithm: "", Plan: pc.Plan, Simulation: pc.Sim,
			Synthetic: pc.Synthetic,
		}
		if pc.Plan != nil {
			run.Algorithm = pc.Plan.Algorithm
		}
		out = append(out, run)
	}
	return out
}

func buildPacketTracks(res *sim.PipelineResult, frames int) []CollectivePackets {
	out := make([]CollectivePackets, 0, len(res.Collectives))
	if frames <= 0 {
		frames = 24
	}
	if frames > 96 {
		frames = 96
	}
	for _, pc := range res.Collectives {
		if pc.Plan == nil || pc.Sim == nil {
			continue
		}
		fr, err := sim.SamplePacketFrames(pc.Plan, res.Topology, pc.Sim, sim.FrameSamplerConfig{Frames: frames})
		if err != nil {
			continue
		}
		out = append(out, CollectivePackets{
			CollectiveID: pc.Op.ID, OpKind: string(pc.Op.Kind),
			Algorithm: pc.Plan.Algorithm, DurationNs: pc.Sim.DurationNs, Frames: fr,
		})
	}
	return out
}

func compactTelemetry(rep *sim.TelemetryReport) *sim.TelemetryReport {
	if rep == nil {
		return nil
	}
	out := *rep
	out.Series = nil // full series is represented by utilization_series
	return &out
}

func (s *Server) handleSimulate(w http.ResponseWriter, r *http.Request) {
	var req RunRequest
	if !s.decodeBody(w, r, &req) {
		return
	}
	in, _, err := resolveRunRequest(req, true)
	if err != nil {
		writeError(w, r, http.StatusBadRequest, "invalid_request", err.Error(), nil)
		return
	}
	if req.Frames <= 0 {
		req.Frames = 24
	}
	res, err := sim.RunPipeline(in)
	if err != nil {
		writeError(w, r, http.StatusUnprocessableEntity, "simulation_failed", err.Error(), nil)
		return
	}
	var rounds []shardy.RoundAudit
	if res.Partition != nil && res.Partition.Solver != nil {
		rounds = res.Partition.Solver.Audit.Rounds
	}
	if rounds == nil {
		rounds = []shardy.RoundAudit{}
	}
	var chaos []sim.FaultSpec
	if res.Chaos != nil {
		chaos = res.Chaos.Faults
	}
	resp := SimulateResponse{
		Summary: res.Summary, Metrics: res.Metrics, Graph: res.Graph,
		Topology: res.Topology, Shardings: res.Partition.Shardings,
		Synthesis: res.Synthesis, HBM: res.Partition.HBM, Rounds: rounds,
		Collectives: buildCollectiveRuns(res), Packets: buildPacketTracks(res, req.Frames),
		Links: buildLinks(res), UtilizationSeries: buildUtilizationSeries(res),
		TelemetrySummary: compactTelemetry(res.Telemetry),
		Gantt:            res.DAG, Overlap: res.Overlap, Pipeline: res.PipelineSchedule,
		Critical: res.Critical, Barrier: res.Barrier, Chaos: chaos,
		PerfettoBytes: len(res.Perfetto),
	}
	// Guard against NaN/Inf leaking into JSON.
	sanitizeMetrics(&resp)
	writeJSON(w, r, http.StatusOK, resp)
}

func sanitizeMetrics(resp *SimulateResponse) {
	fix := func(v *float64) {
		if math.IsNaN(*v) || math.IsInf(*v, 0) {
			*v = 0
		}
	}
	fix(&resp.Summary.StepMs)
	fix(&resp.Summary.ComputeMs)
	fix(&resp.Summary.ExposedCommMs)
	fix(&resp.Summary.CollectiveTotalNs)
	fix(&resp.Summary.MFU)
	fix(&resp.Summary.HFU)
	fix(&resp.Metrics.TotalMs)
	fix(&resp.Metrics.MFU)
	fix(&resp.Metrics.HFU)
}
