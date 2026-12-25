package api

import (
	"fmt"
	"net/http"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/scheduler"
	"github.com/cheranrajamanikam/shardcraft/internal/shardy"
	"github.com/cheranrajamanikam/shardcraft/internal/sim"
	"github.com/cheranrajamanikam/shardcraft/internal/workloads"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func init() {
	routeRegistrars = append(routeRegistrars, registerCompileRoutes)
}

func registerCompileRoutes(mux *http.ServeMux, s *Server) {
	mux.HandleFunc("POST /api/v1/compile", s.handleCompile)
}

// RunRequest is the shared request payload accepted by compile, simulate,
// sweep, chaos, and export endpoints.
type RunRequest struct {
	Preset          string          `json:"preset"`
	Source          string          `json:"source"`
	Topology        string          `json:"topology"`
	Algorithm       string          `json:"algorithm"`
	Algo            string          `json:"algo"`
	HardwareProfile string          `json:"hardware_profile"`
	ChaosPreset     string          `json:"chaos_preset"`
	Chaos           string          `json:"chaos"`
	Faults          []sim.FaultSpec `json:"faults"`
	Seed            uint64          `json:"seed"`
	AutoShard       *bool           `json:"auto_shard"`
	Frames          int             `json:"frames"`
	AxisToggles     map[string]bool `json:"axis_toggles"`
}

func (req *RunRequest) normalize() {
	req.Preset = strings.TrimSpace(req.Preset)
	req.Topology = strings.TrimSpace(req.Topology)
	if req.Algorithm == "" {
		req.Algorithm = req.Algo
	}
	req.Algorithm = strings.TrimSpace(req.Algorithm)
	if req.ChaosPreset == "" {
		req.ChaosPreset = req.Chaos
	}
	req.ChaosPreset = strings.TrimSpace(req.ChaosPreset)
}

// resolveRunRequest converts an API request into a sim.PipelineInput.
func resolveRunRequest(req RunRequest, defaultAutoShard bool) (sim.PipelineInput, string, error) {
	req.normalize()
	source := req.Source
	presetID := ""
	topology := req.Topology
	algorithm := req.Algorithm
	if source == "" {
		if req.Preset == "" {
			req.Preset = "llama-405b"
		}
		p, ok := workloads.Get(req.Preset)
		if !ok {
			return sim.PipelineInput{}, "", fmt.Errorf("unknown workload preset %q (available: %s)", req.Preset, strings.Join(workloads.IDs(), ", "))
		}
		presetID = p.ID
		source = p.Source
		if topology == "" {
			topology = p.Topology
		}
		if algorithm == "" {
			algorithm = p.Algorithm
		}
	} else if req.Preset != "" {
		if p, ok := workloads.Get(req.Preset); ok {
			presetID = p.ID
			if topology == "" {
				topology = p.Topology
			}
			if algorithm == "" {
				algorithm = p.Algorithm
			}
		}
	}
	if topology == "" {
		topology = "NVL72"
	}
	auto := defaultAutoShard
	if req.AutoShard != nil {
		auto = *req.AutoShard
	}
	in := sim.PipelineInput{
		Source:              source,
		TopologyName:        topology,
		HardwareProfile:     req.HardwareProfile,
		AutoShard:           auto,
		CollectiveAlgorithm: algorithm,
		ChaosPreset:         req.ChaosPreset,
		Faults:              append([]sim.FaultSpec(nil), req.Faults...),
		Seed:                req.Seed,
	}
	return in, presetID, nil
}

// ShardingDiffEntry captures how one tensor's sharding changed through the
// Shardy solver.
type ShardingDiffEntry struct {
	Tensor      string   `json:"tensor"`
	Role        string   `json:"role,omitempty"`
	Before      []string `json:"before_axes"`
	After       []string `json:"after_axes"`
	Unreduced   []string `json:"unreduced,omitempty"`
	Changed     bool     `json:"changed"`
	BeforeBytes float64  `json:"before_bytes"`
	AfterBytes  float64  `json:"after_bytes"`
	SavedBytes  float64  `json:"saved_bytes"`
}

// IRDiff summarizes sharding and collective changes introduced by the solver.
type IRDiff struct {
	Changes              []ShardingDiffEntry          `json:"changes"`
	ChangedTensors       int                          `json:"changed_tensors"`
	TotalTensors         int                          `json:"total_tensors"`
	Synthesized          []shardy.SyntheticCollective `json:"synthesized"`
	CollectiveCounts     map[string]int               `json:"collective_counts"`
	TotalCollectiveBytes float64                      `json:"total_collective_bytes"`
}

// CompileResponse is the complete output of POST /api/v1/compile.
type CompileResponse struct {
	Preset    string                       `json:"preset,omitempty"`
	Graph     *ir.ComputationGraph         `json:"graph"`
	Mesh      ir.DeviceMesh                `json:"mesh"`
	Partition *shardy.PartitionResult      `json:"partition"`
	Shardings map[string]ir.TensorSharding `json:"shardings"`
	Synthesis *shardy.SynthesisPlan        `json:"synthesis"`
	HBM       ir.HBMAnalysis               `json:"hbm"`
	Rounds    []shardy.RoundAudit          `json:"rounds"`
	Trace     []shardy.TraceStep           `json:"trace,omitempty"`
	IRDiff    IRDiff                       `json:"ir_diff"`
	Summary   sim.SimulationSummary        `json:"summary"`
	Roofline  scheduler.RooflineSummary    `json:"roofline"`
}

func axisList(ts ir.TensorSharding) []string {
	seen := map[string]bool{}
	var out []string
	for _, d := range ts.Dims {
		for _, a := range d.Axes {
			if a.Name != "" && !seen[a.Name] {
				seen[a.Name] = true
				out = append(out, a.Name)
			}
		}
	}
	sort.Strings(out)
	return out
}

func buildIRDiff(g *ir.ComputationGraph, before map[string]ir.TensorSharding, after map[string]ir.TensorSharding, synth *shardy.SynthesisPlan) IRDiff {
	diff := IRDiff{Changes: []ShardingDiffEntry{}, Synthesized: []shardy.SyntheticCollective{}, CollectiveCounts: map[string]int{}}
	names := make([]string, 0, len(g.Tensors))
	for name := range g.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		t := g.Tensors[name]
		if t == nil {
			continue
		}
		b := before[name]
		a := after[name]
		ba, aa := axisList(b), axisList(a)
		changed := strings.Join(ba, ",") != strings.Join(aa, ",") || strings.Join(b.UnreducedNames(), ",") != strings.Join(a.UnreducedNames(), ",")
		if changed {
			diff.ChangedTensors++
		}
		beforeBytes := tensorShardedBytes(t, b, g.Mesh)
		afterBytes := tensorShardedBytes(t, a, g.Mesh)
		diff.Changes = append(diff.Changes, ShardingDiffEntry{
			Tensor: name, Role: string(t.Role), Before: ba, After: aa,
			Unreduced: a.UnreducedNames(), Changed: changed,
			BeforeBytes: beforeBytes, AfterBytes: afterBytes, SavedBytes: beforeBytes - afterBytes,
		})
	}
	diff.TotalTensors = len(names)
	if synth != nil {
		diff.Synthesized = append(diff.Synthesized, synth.Collectives...)
		for _, c := range synth.Collectives {
			diff.CollectiveCounts[string(c.Kind)]++
			diff.TotalCollectiveBytes += c.Bytes
		}
	}
	return diff
}

func tensorShardedBytes(t *ir.TensorNode, ts ir.TensorSharding, mesh ir.DeviceMesh) float64 {
	if t == nil {
		return 0
	}
	full := t.Bytes()
	div := 1
	for dim, d := range ts.Dims {
		if dim >= t.Shape.Rank() {
			break
		}
		extent := t.Shape.Dim(dim)
		for _, ax := range d.Axes {
			m, ok := mesh.Axis(ax.Name)
			if !ok || m.Size <= 1 {
				continue
			}
			if extent > 0 && extent%int64(m.Size) == 0 {
				div *= m.Size
			}
		}
	}
	if div <= 0 {
		div = 1
	}
	return full / float64(div)
}

func (s *Server) handleCompile(w http.ResponseWriter, r *http.Request) {
	var req RunRequest
	if !s.decodeBody(w, r, &req) {
		return
	}
	in, presetID, err := resolveRunRequest(req, true)
	if err != nil {
		writeError(w, r, http.StatusBadRequest, "invalid_request", err.Error(), nil)
		return
	}
	// Capture pre-solve shardings for the IR diff.
	before := map[string]ir.TensorSharding{}
	if g0, perr := workloads.ParseSource(in.Source); perr == nil {
		for name, t := range g0.Tensors {
			if t != nil && t.Sharding != nil {
				before[name] = t.Sharding.Clone()
			}
		}
	}
	res, err := sim.RunPipeline(in)
	if err != nil {
		writeError(w, r, http.StatusUnprocessableEntity, "compile_failed", err.Error(), nil)
		return
	}
	after := res.Partition.Shardings
	if after == nil {
		after = map[string]ir.TensorSharding{}
	}
	var rounds []shardy.RoundAudit
	var trace []shardy.TraceStep
	if res.Partition.Solver != nil {
		rounds = res.Partition.Solver.Audit.Rounds
		trace = res.Partition.Solver.Trace
	}
	if rounds == nil {
		rounds = []shardy.RoundAudit{}
	}
	resp := CompileResponse{
		Preset: presetID, Graph: res.Graph, Mesh: res.Graph.Mesh,
		Partition: res.Partition, Shardings: after, Synthesis: res.Synthesis,
		HBM: res.Partition.HBM, Rounds: rounds, Trace: trace,
		IRDiff:   buildIRDiff(res.Graph, before, after, res.Synthesis),
		Summary:  res.Summary,
		Roofline: scheduler.RooflineGraph(res.Graph, res.Hardware),
	}
	writeJSON(w, r, http.StatusOK, resp)
}
