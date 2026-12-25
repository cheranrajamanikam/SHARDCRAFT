package api

import (
	"net/http"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/scheduler"
	"github.com/cheranrajamanikam/shardcraft/internal/sim"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func init() {
	routeRegistrars = append(routeRegistrars, registerSweepRoutes)
}

func registerSweepRoutes(mux *http.ServeMux, s *Server) {
	mux.HandleFunc("POST /api/v1/sweep", s.handleSweep)
}

// SweepRequest extends RunRequest with algorithm and axis-sweep controls.
type SweepRequest struct {
	RunRequest
	Algorithms []string `json:"algorithms"`
	AxisSweep  *bool    `json:"axis_sweep"`
}

// SweepRun is one measured full-pipeline run for an algorithm.
type SweepRun struct {
	Name            string                `json:"name"`
	Algorithm       string                `json:"algorithm"`
	Summary         sim.SimulationSummary `json:"summary"`
	Metrics         scheduler.StepMetrics `json:"metrics"`
	Collectives     int                   `json:"collectives"`
	MFU             float64               `json:"mfu"`
	StepMs          float64               `json:"step_ms"`
	ExposedCommMs   float64               `json:"exposed_comm_ms"`
	CollectiveTotal float64               `json:"collective_total_ns"`
}

// ParetoPoint is one candidate in the MFU/step-time Pareto frontier.
type ParetoPoint struct {
	Name          string  `json:"name"`
	Source        string  `json:"source"`
	Algorithm     string  `json:"algorithm"`
	Mesh          string  `json:"mesh"`
	StepMs        float64 `json:"step_ms"`
	MFU           float64 `json:"mfu"`
	ExposedCommMs float64 `json:"exposed_comm_ms"`
	DeltaStepMs   float64 `json:"delta_step_ms"`
	DeltaMFU      float64 `json:"delta_mfu"`
}

// SweepResponse contains measured runs, what-if projections, and the frontier.
type SweepResponse struct {
	Baseline SweepRun                     `json:"baseline"`
	Runs     []SweepRun                   `json:"runs"`
	WhatIf   *scheduler.WhatIfSweepReport `json:"what_if"`
	Pareto   []ParetoPoint                `json:"pareto"`
	Best     ParetoPoint                  `json:"best"`
}

func defaultSweepAlgorithms(workloadAlgo string) []string {
	base := []string{"ring-allreduce", "double-binary-tree", "nvls", "pat-allreduce"}
	if workloadAlgo != "" {
		canon := strings.ToLower(strings.TrimSpace(workloadAlgo))
		found := false
		for _, a := range base {
			if strings.EqualFold(a, canon) {
				found = true
				break
			}
		}
		if !found {
			base = append(base, workloadAlgo)
		}
	}
	return base
}

func buildAxisScenarios(mesh ir.DeviceMesh) []scheduler.WhatIfScenario {
	var out []scheduler.WhatIfScenario
	for _, ax := range mesh.Axes {
		if ax.Size <= 1 {
			continue
		}
		for _, mode := range []string{"half", "double"} {
			alt := ir.DeviceMesh{Name: mesh.Name + "-" + ax.Name + "-" + mode}
			for _, a := range mesh.Axes {
				size := a.Size
				if a.Name == ax.Name {
					if mode == "half" {
						size = a.Size / 2
					} else {
						size = a.Size * 2
					}
					if size < 1 {
						size = 1
					}
				}
				alt.Axes = append(alt.Axes, ir.MeshAxis{Name: a.Name, Size: size})
			}
			factor := 1.0
			if strings.EqualFold(ax.Name, "tensor") || strings.EqualFold(ax.Name, "tp") || strings.EqualFold(ax.Name, "model") {
				if mode == "half" {
					factor = 1.25
				} else {
					factor = 0.8
				}
			}
			out = append(out, scheduler.WhatIfScenario{
				Name: "axis:" + ax.Name + ":" + mode, Mesh: alt,
				CollCommFactor: factor,
				Notes:          []string{"mesh axis sweep"},
			})
		}
	}
	return out
}

func (s *Server) handleSweep(w http.ResponseWriter, r *http.Request) {
	var req SweepRequest
	if !s.decodeBody(w, r, &req) {
		return
	}
	baseIn, _, err := resolveRunRequest(req.RunRequest, true)
	if err != nil {
		writeError(w, r, http.StatusBadRequest, "invalid_request", err.Error(), nil)
		return
	}
	algorithms := req.Algorithms
	if len(algorithms) == 0 {
		algorithms = defaultSweepAlgorithms(baseIn.CollectiveAlgorithm)
	}
	// Deduplicate algorithms while preserving request order.
	seen := map[string]bool{}
	unique := make([]string, 0, len(algorithms))
	for _, a := range algorithms {
		key := strings.ToLower(strings.TrimSpace(a))
		if key == "" || seen[key] {
			continue
		}
		seen[key] = true
		unique = append(unique, strings.TrimSpace(a))
	}
	if len(unique) == 0 {
		unique = []string{"ring-allreduce"}
	}
	var runs []SweepRun
	var baseRes *sim.PipelineResult
	for i, algo := range unique {
		in := baseIn
		in.CollectiveAlgorithm = algo
		res, err := sim.RunPipeline(in)
		if err != nil {
			writeError(w, r, http.StatusUnprocessableEntity, "sweep_failed",
				"algorithm "+algo+": "+err.Error(), nil)
			return
		}
		if i == 0 {
			baseRes = res
		}
		runs = append(runs, SweepRun{
			Name: algo, Algorithm: algo, Summary: res.Summary, Metrics: res.Metrics,
			Collectives: len(res.Collectives), MFU: res.Metrics.MFU,
			StepMs: res.Metrics.TotalMs, ExposedCommMs: res.Metrics.ExposedCommMs,
			CollectiveTotal: res.Summary.CollectiveTotalNs,
		})
	}
	// Build what-if scenarios for the remaining algorithms and mesh axes.
	axisSweep := true
	if req.AxisSweep != nil {
		axisSweep = *req.AxisSweep
	}
	var scenarios []scheduler.WhatIfScenario
	for i, algo := range unique {
		if i == 0 {
			continue
		}
		scenarios = append(scenarios, scheduler.WhatIfScenario{
			Name: "algo:" + algo, Mesh: baseRes.Graph.Mesh, Algorithm: algo,
		})
	}
	if axisSweep {
		scenarios = append(scenarios, buildAxisScenarios(baseRes.Graph.Mesh)...)
	}
	whatIf := scheduler.RunWhatIfSweep(baseRes.Graph, baseRes.Hardware, baseRes.DAG, baseRes.Metrics, scenarios)

	baseline := runs[0]
	pareto := make([]ParetoPoint, 0, len(runs)+len(whatIf.Scenarios))
	for _, run := range runs {
		pareto = append(pareto, ParetoPoint{
			Name: run.Name, Source: "measured", Algorithm: run.Algorithm,
			Mesh: run.Summary.Mesh, StepMs: run.StepMs, MFU: run.MFU,
			ExposedCommMs: run.ExposedCommMs,
			DeltaStepMs:   run.StepMs - baseline.StepMs, DeltaMFU: run.MFU - baseline.MFU,
		})
	}
	for _, sc := range whatIf.Scenarios {
		pareto = append(pareto, ParetoPoint{
			Name: sc.Name, Source: "projected", Algorithm: sc.Algorithm,
			Mesh: sc.Mesh, StepMs: sc.EstimatedStepMs, MFU: sc.MFU,
			ExposedCommMs: sc.ExposedCommMs,
			DeltaStepMs:   sc.DeltaStepMs, DeltaMFU: sc.DeltaMFU,
		})
	}
	sort.SliceStable(pareto, func(i, j int) bool {
		if pareto[i].StepMs != pareto[j].StepMs {
			return pareto[i].StepMs < pareto[j].StepMs
		}
		return pareto[i].MFU > pareto[j].MFU
	})
	best := ParetoPoint{}
	if len(pareto) > 0 {
		best = pareto[0]
		for _, p := range pareto[1:] {
			if p.StepMs < best.StepMs || (p.StepMs == best.StepMs && p.MFU > best.MFU) {
				best = p
			}
		}
	}
	writeJSON(w, r, http.StatusOK, SweepResponse{
		Baseline: baseline, Runs: runs, WhatIf: whatIf, Pareto: pareto, Best: best,
	})
}
