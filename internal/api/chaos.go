package api

import (
	"net/http"

	"github.com/cheranrajamanikam/shardcraft/internal/sim"
)

func init() {
	routeRegistrars = append(routeRegistrars, registerChaosRoutes)
}

func registerChaosRoutes(mux *http.ServeMux, s *Server) {
	mux.HandleFunc("POST /api/v1/chaos", s.handleChaos)
}

// ChaosRequest configures a before/after chaos comparison.
type ChaosRequest struct {
	RunRequest
	SkipBaseline bool `json:"skip_baseline"`
}

// ChaosResponse compares a healthy baseline against one fault-injected run.
type ChaosResponse struct {
	Baseline     sim.SimulationSummary `json:"baseline"`
	Chaos        sim.SimulationSummary `json:"chaos"`
	BaselineStep float64               `json:"baseline_step_ms"`
	ChaosStep    float64               `json:"chaos_step_ms"`
	StepDeltaMs  float64               `json:"step_delta_ms"`
	MFUDelta     float64               `json:"mfu_delta"`
	Diff         sim.SimulationDiff    `json:"diff"`
	Faults       []sim.FaultSpec       `json:"faults"`
	Barrier      *sim.BarrierReport    `json:"barrier"`
	Links        []LinkTelemetry       `json:"links"`
	Telemetry    *sim.TelemetryReport  `json:"telemetry"`
	Utilization  []UtilizationPoint    `json:"utilization_series"`
	Summary      sim.SimulationSummary `json:"summary"`
}

func (s *Server) handleChaos(w http.ResponseWriter, r *http.Request) {
	var req ChaosRequest
	if !s.decodeBody(w, r, &req) {
		return
	}
	req.normalize()
	if req.ChaosPreset == "" && len(req.Faults) == 0 {
		req.ChaosPreset = "straggler"
	}
	chaosIn, _, err := resolveRunRequest(req.RunRequest, true)
	if err != nil {
		writeError(w, r, http.StatusBadRequest, "invalid_request", err.Error(), nil)
		return
	}
	chaosRes, err := sim.RunPipeline(chaosIn)
	if err != nil {
		writeError(w, r, http.StatusUnprocessableEntity, "chaos_failed", err.Error(), nil)
		return
	}
	var baselineSummary sim.SimulationSummary
	var baselineStep float64
	if !req.SkipBaseline {
		baseReq := req.RunRequest
		baseReq.ChaosPreset = ""
		baseReq.Chaos = ""
		baseReq.Faults = nil
		baseIn, _, rerr := resolveRunRequest(baseReq, true)
		if rerr != nil {
			writeError(w, r, http.StatusBadRequest, "invalid_request", rerr.Error(), nil)
			return
		}
		baseRes, berr := sim.RunPipeline(baseIn)
		if berr != nil {
			writeError(w, r, http.StatusUnprocessableEntity, "baseline_failed", berr.Error(), nil)
			return
		}
		baselineSummary = baseRes.Summary
		baselineStep = baseRes.Metrics.TotalMs
	} else {
		baselineSummary = chaosRes.Summary
		baselineSummary.ChaosFaults = 0
		baselineSummary.BarrierBubbleNs = 0
		baselineStep = chaosRes.Metrics.TotalMs
	}
	faults := []sim.FaultSpec{}
	if chaosRes.Chaos != nil {
		faults = append(faults, chaosRes.Chaos.Faults...)
	}
	resp := ChaosResponse{
		Baseline: baselineSummary, Chaos: chaosRes.Summary,
		BaselineStep: baselineStep, ChaosStep: chaosRes.Metrics.TotalMs,
		StepDeltaMs: chaosRes.Metrics.TotalMs - baselineStep,
		MFUDelta:    chaosRes.Metrics.MFU - baselineSummary.MFU,
		Diff:        sim.DiffSummaries(baselineSummary, chaosRes.Summary),
		Faults:      faults, Barrier: chaosRes.Barrier,
		Links: buildLinks(chaosRes), Telemetry: compactTelemetry(chaosRes.Telemetry),
		Utilization: buildUtilizationSeries(chaosRes), Summary: chaosRes.Summary,
	}
	writeJSON(w, r, http.StatusOK, resp)
}
