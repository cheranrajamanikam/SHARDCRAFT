package api

import (
	"net/http"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/internal/sim"
	"github.com/cheranrajamanikam/shardcraft/internal/topology"
	"github.com/cheranrajamanikam/shardcraft/internal/workloads"
)

func init() {
	routeRegistrars = append(routeRegistrars, registerCatalogRoutes)
}

func registerCatalogRoutes(mux *http.ServeMux, s *Server) {
	mux.HandleFunc("GET /api/v1/presets", s.handlePresets)
	mux.HandleFunc("GET /api/v1/presets/{id}", s.handlePreset)
	mux.HandleFunc("GET /api/v1/topologies", s.handleTopologies)
	mux.HandleFunc("GET /api/v1/topologies/{name}", s.handleTopology)
	mux.HandleFunc("GET /api/v1/algorithms", s.handleAlgorithms)
	mux.HandleFunc("GET /api/v1/chaos/presets", s.handleChaosPresets)
	mux.HandleFunc("GET /api/v1/hardware", s.handleHardwareProfiles)
}

type presetDetail struct {
	workloads.WorkloadInfo
	Source string `json:"source"`
}

type algorithmInfo struct {
	Name       string   `json:"name"`
	Kinds      []string `json:"kinds"`
	AllReduce  bool     `json:"all_reduce"`
	AllGather  bool     `json:"all_gather"`
	ReduceScat bool     `json:"reduce_scatter"`
	AllToAll   bool     `json:"all_to_all"`
	Permute    bool     `json:"collective_permute"`
}

func (s *Server) handlePresets(w http.ResponseWriter, r *http.Request) {
	infos := workloads.Infos()
	writeJSON(w, r, http.StatusOK, map[string]any{
		"presets":    infos,
		"count":      len(infos),
		"categories": workloads.Categories(),
	})
}

func (s *Server) handlePreset(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	p, ok := workloads.Get(id)
	if !ok {
		writeError(w, r, http.StatusNotFound, "preset_not_found",
			"unknown workload preset "+id, map[string]any{"available": workloads.IDs()})
		return
	}
	info, _ := workloads.Info(id)
	writeJSON(w, r, http.StatusOK, map[string]any{
		"preset": presetDetail{WorkloadInfo: info, Source: p.Source},
	})
}

func catalogTopologyInfos() []topology.PresetInfo {
	out := append([]topology.PresetInfo(nil), topology.Presets()...)
	out = append(out, topology.PresetInfo{
		Name:        "Ironwood-256",
		Kind:        topology.TopologyKindIronwood3D,
		Devices:     256,
		Profile:     topology.ProfileIronwood,
		Description: "Google TPU Ironwood 256-chip 8x8x4 3D torus for mega-batch training presets",
	})
	return out
}

func buildCatalogTopology(name string) (*topology.TopologyGraph, error) {
	if strings.EqualFold(strings.TrimSpace(name), "ironwood-256") ||
		strings.EqualFold(strings.TrimSpace(name), "ironwood256") {
		return topology.BuildIronwood3DTorus(8, 8, 4), nil
	}
	return topology.BuildPreset(name)
}

func (s *Server) handleTopologies(w http.ResponseWriter, r *http.Request) {
	infos := catalogTopologyInfos()
	writeJSON(w, r, http.StatusOK, map[string]any{
		"topologies": infos,
		"count":      len(infos),
		"profiles":   topology.HardwareProfiles(),
	})
}

func (s *Server) handleTopology(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	topo, err := buildCatalogTopology(name)
	if err != nil {
		writeError(w, r, http.StatusNotFound, "topology_not_found", err.Error(), map[string]any{
			"available": []string{"NVL72", "Ironwood-64", "Ironwood-128", "Ironwood-256", "Torus-64", "Dragonfly-64", "FatTree-64"},
		})
		return
	}
	resp := map[string]any{
		"topology": topo,
		"devices":  len(topo.Devices),
		"links":    len(topo.Links),
		"switches": len(topo.Switches),
	}
	if r.URL.Query().Get("metrics") != "0" {
		resp["metrics"] = topology.AnalyzeTopology(topo)
	}
	writeJSON(w, r, http.StatusOK, resp)
}

func (s *Server) handleAlgorithms(w http.ResponseWriter, r *http.Request) {
	planners := collectives.AllPlanners()
	out := make([]algorithmInfo, 0, len(planners))
	for _, p := range planners {
		kinds := p.SupportedKinds()
		names := make([]string, 0, len(kinds))
		info := algorithmInfo{Name: p.Name()}
		for _, k := range kinds {
			names = append(names, string(k))
			switch k {
			case collectives.OpAllReduce:
				info.AllReduce = true
			case collectives.OpAllGather:
				info.AllGather = true
			case collectives.OpReduceScatter:
				info.ReduceScat = true
			case collectives.OpAllToAll:
				info.AllToAll = true
			case collectives.OpCollectivePermute:
				info.Permute = true
			}
		}
		info.Kinds = names
		out = append(out, info)
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	writeJSON(w, r, http.StatusOK, map[string]any{
		"algorithms": out,
		"count":      len(out),
		"aliases": map[string]string{
			"pat": "pat-allreduce", "ring": "ring-allreduce", "tree": "double-binary-tree",
			"hd": "halving-doubling", "nvls": "nvls", "a2a": "pairwise-alltoall",
		},
	})
}

func (s *Server) handleChaosPresets(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, r, http.StatusOK, map[string]any{
		"presets": sim.ChaosPresets(),
		"count":   len(sim.ChaosPresets()),
	})
}

func (s *Server) handleHardwareProfiles(w http.ResponseWriter, r *http.Request) {
	profiles := topology.HardwareProfiles()
	writeJSON(w, r, http.StatusOK, map[string]any{
		"profiles": profiles,
		"count":    len(profiles),
	})
}
