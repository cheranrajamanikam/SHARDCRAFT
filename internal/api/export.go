package api

import (
	"fmt"
	"net/http"
	"strconv"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/sim"
	"github.com/cheranrajamanikam/shardcraft/internal/workloads"
)

func init() {
	routeRegistrars = append(routeRegistrars, registerExportRoutes)
}

func registerExportRoutes(mux *http.ServeMux, s *Server) {
	mux.HandleFunc("GET /api/v1/export/perfetto", s.handleExportPerfettoGet)
	mux.HandleFunc("POST /api/v1/export/perfetto", s.handleExportPerfetto)
	mux.HandleFunc("GET /api/v1/export/scorecard", s.handleExportScorecardGet)
	mux.HandleFunc("POST /api/v1/export/scorecard", s.handleExportScorecard)
}

func queryRunRequest(r *http.Request) RunRequest {
	q := r.URL.Query()
	req := RunRequest{
		Preset:          q.Get("preset"),
		Source:          q.Get("source"),
		Topology:        q.Get("topology"),
		Algorithm:       q.Get("algorithm"),
		Algo:            q.Get("algo"),
		HardwareProfile: q.Get("hardware_profile"),
		ChaosPreset:     q.Get("chaos"),
		Frames:          24,
	}
	if req.ChaosPreset == "" {
		req.ChaosPreset = q.Get("chaos_preset")
	}
	if s := q.Get("seed"); s != "" {
		if v, err := strconv.ParseUint(s, 10, 64); err == nil {
			req.Seed = v
		}
	}
	if s := q.Get("auto_shard"); s != "" {
		if v, err := strconv.ParseBool(s); err == nil {
			req.AutoShard = &v
		}
	}
	return req
}

func exportFilename(req RunRequest, res *sim.PipelineResult, ext string) string {
	id := strings.TrimSpace(req.Preset)
	if id == "" {
		id = "custom"
	}
	if p, ok := workloads.Get(id); ok {
		id = p.ID
	}
	id = strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			return r
		}
		return '-'
	}, id)
	if res != nil && res.Summary.Topology != "" {
		id += "-" + strings.ToLower(strings.ReplaceAll(res.Summary.Topology, " ", "-"))
	}
	return fmt.Sprintf("shardcraft-%s%s", id, ext)
}

func (s *Server) exportPipeline(w http.ResponseWriter, r *http.Request, req RunRequest) (*sim.PipelineResult, bool) {
	in, _, err := resolveRunRequest(req, true)
	if err != nil {
		writeError(w, r, http.StatusBadRequest, "invalid_request", err.Error(), nil)
		return nil, false
	}
	res, err := sim.RunPipeline(in)
	if err != nil {
		writeError(w, r, http.StatusUnprocessableEntity, "export_failed", err.Error(), nil)
		return nil, false
	}
	return res, true
}

func (s *Server) handleExportPerfettoGet(w http.ResponseWriter, r *http.Request) {
	s.exportPerfetto(w, r, queryRunRequest(r))
}

func (s *Server) handleExportPerfetto(w http.ResponseWriter, r *http.Request) {
	var req RunRequest
	if !s.decodeBody(w, r, &req) {
		return
	}
	s.exportPerfetto(w, r, req)
}

func (s *Server) exportPerfetto(w http.ResponseWriter, r *http.Request, req RunRequest) {
	res, ok := s.exportPipeline(w, r, req)
	if !ok {
		return
	}
	w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="%s"`, exportFilename(req, res, "-trace.json")))
	writeBytes(w, http.StatusOK, "application/json; charset=utf-8", res.Perfetto)
}

func (s *Server) handleExportScorecardGet(w http.ResponseWriter, r *http.Request) {
	s.exportScorecard(w, r, queryRunRequest(r))
}

func (s *Server) handleExportScorecard(w http.ResponseWriter, r *http.Request) {
	var req RunRequest
	if !s.decodeBody(w, r, &req) {
		return
	}
	s.exportScorecard(w, r, req)
}

func (s *Server) exportScorecard(w http.ResponseWriter, r *http.Request, req RunRequest) {
	res, ok := s.exportPipeline(w, r, req)
	if !ok {
		return
	}
	if r.URL.Query().Get("download") == "1" {
		w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="%s"`, exportFilename(req, res, "-scorecard.md")))
	}
	writeText(w, http.StatusOK, "text/markdown; charset=utf-8", res.Scorecard)
}
