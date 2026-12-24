package shardy

import (
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// PartitionOptions configures the beam/DP cost-model auto-partitioner.
type PartitionOptions struct {
	BeamWidth         int            `json:"beam_width"`
	MaxSearchTensors  int            `json:"max_search_tensors"`
	MaxCandidates     int            `json:"max_candidates"`
	MaxIterations     int            `json:"max_iterations"`
	CapacityGB        float64        `json:"capacity_gb"`
	CommWeight        float64        `json:"comm_weight"`
	HBMPenaltyPerGB   float64        `json:"hbm_penalty_per_gb"`
	PreferBatch       bool           `json:"prefer_batch"`
	Axes              []string       `json:"axes,omitempty"`
	OOMGuard          bool           `json:"oom_guard"`
	UsePriorityRounds bool           `json:"use_priority_rounds"`
	CostModel         *MeshCostModel `json:"cost_model,omitempty"`
}

// DefaultPartitionOptions returns a beam partitioner sized for interactive use.
func DefaultPartitionOptions(capacityGB float64) PartitionOptions {
	if capacityGB <= 0 {
		capacityGB = 288
	}
	return PartitionOptions{
		BeamWidth:         3,
		MaxSearchTensors:  12,
		MaxCandidates:     4,
		MaxIterations:     24,
		CapacityGB:        capacityGB,
		CommWeight:        1.0,
		HBMPenaltyPerGB:   1000.0,
		PreferBatch:       true,
		OOMGuard:          true,
		UsePriorityRounds: true,
	}
}

// PartitionState is one candidate assignment explored by the beam search.
type PartitionState struct {
	Seeds         map[string]ir.TensorSharding `json:"seeds"`
	Signature     string                       `json:"signature"`
	Score         float64                      `json:"score"`
	CommMs        float64                      `json:"comm_ms"`
	OverflowGB    float64                      `json:"overflow_gb"`
	PenaltyMs     float64                      `json:"penalty_ms"`
	PeakGB        float64                      `json:"peak_gb"`
	OOM           bool                         `json:"oom"`
	Invalid       bool                         `json:"invalid,omitempty"`
	InvalidIssues int                          `json:"invalid_issues,omitempty"`
	Chosen        map[string]string            `json:"chosen,omitempty"`
	solved        map[string]ir.TensorSharding
	result        *PropagationResult
	hbm           ir.HBMAnalysis
}

// PartitionResult is the auto-partitioner output with cost, HBM, and solver
// details for the studio's precision panel.
type PartitionResult struct {
	Shardings           map[string]ir.TensorSharding `json:"shardings"`
	Solver              *PropagationResult           `json:"solver,omitempty"`
	HBM                 ir.HBMAnalysis               `json:"hbm"`
	OOMGuard            *OOMGuardReport              `json:"oom_guard,omitempty"`
	OOM                 bool                         `json:"oom"`
	CommunicationMs     float64                      `json:"communication_ms"`
	HBMOverflowGB       float64                      `json:"hbm_overflow_gb"`
	HBMOverflowPenalty  float64                      `json:"hbm_overflow_penalty"`
	Objective           float64                      `json:"objective"`
	BeamsExplored       int                          `json:"beams_explored"`
	Evaluations         int                          `json:"evaluations"`
	SearchTensors       []string                     `json:"search_tensors"`
	CandidatesPerTensor map[string]int               `json:"candidates_per_tensor"`
	CostModel           MeshCostModel                `json:"cost_model"`
	BestState           *PartitionState              `json:"best_state,omitempty"`
}

// PartitionCommunicationMs estimates communication volume for a full sharding
// assignment: unreduced partial-sum reductions plus FSDP/ZeRO weight
// all-gathers before each consumer.
func PartitionCommunicationMs(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, model MeshCostModel) float64 {
	if g == nil {
		return 0
	}
	names := make([]string, 0, len(g.Tensors))
	for name := range g.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	total := 0.0
	for _, name := range names {
		t := g.Tensors[name]
		ts, ok := shardings[name]
		if t == nil || !ok {
			continue
		}
		for _, axis := range ts.SortedUnreduced() {
			total += model.EstimateAllReduce(t.Shape, t.DType, ts, axis).TimeMs
		}
		role := t.Role
		if role == ir.RoleWeight || role == ir.RoleParameter {
			consumers := len(t.Consumers)
			if consumers < 1 {
				consumers = 1
			}
			for _, axis := range ts.AllAxes() {
				round := RoundForAxis(axis)
				if round != RoundDP && round != RoundZeRO {
					continue
				}
				cost := model.EstimateAllGather(t.Shape, t.DType, ts, axis)
				total += cost.TimeMs * float64(consumers)
			}
		}
	}
	return total
}

func partitionSeedBase(g *ir.ComputationGraph, fixed map[string]bool) map[string]ir.TensorSharding {
	seeds := map[string]ir.TensorSharding{}
	for name, t := range g.Tensors {
		ts := ir.TensorSharding{Mesh: g.Mesh.Name}
		if t.Sharding != nil {
			ts = t.Sharding.Clone()
		}
		if ts.Mesh == "" {
			ts.Mesh = g.Mesh.Name
		}
		ts.EnsureDims(t.Shape.Rank())
		seeds[name] = ts
	}
	for _, d := range g.Constraints() {
		if d.Sharding == nil {
			continue
		}
		if t, ok := g.Tensors[d.Target]; ok {
			cp := d.Sharding.Clone()
			if cp.Mesh == "" {
				cp.Mesh = g.Mesh.Name
			}
			cp.EnsureDims(t.Shape.Rank())
			seeds[d.Target] = cp
			fixed[d.Target] = true
		}
	}
	return seeds
}

func seedSignature(seeds map[string]ir.TensorSharding) string {
	keys := make([]string, 0, len(seeds))
	for k := range seeds {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	for _, k := range keys {
		b.WriteString(k)
		b.WriteByte('=')
		b.WriteString(seeds[k].Key())
		b.WriteByte(';')
	}
	return b.String()
}

// AutoPartition searches candidate shardings with a beam search that minimizes
// communication time plus an HBM overflow penalty, then runs the OOM guard if
// the best assignment still exceeds capacity.
func AutoPartition(g *ir.ComputationGraph, opts PartitionOptions) *PartitionResult {
	if g == nil {
		return &PartitionResult{Shardings: map[string]ir.TensorSharding{}}
	}
	def := DefaultPartitionOptions(opts.CapacityGB)
	if opts.BeamWidth <= 0 {
		opts.BeamWidth = def.BeamWidth
	}
	if opts.MaxSearchTensors <= 0 {
		opts.MaxSearchTensors = def.MaxSearchTensors
	}
	if opts.MaxCandidates <= 0 {
		opts.MaxCandidates = def.MaxCandidates
	}
	if opts.MaxIterations <= 0 {
		opts.MaxIterations = def.MaxIterations
	}
	if opts.CapacityGB <= 0 {
		opts.CapacityGB = 288
	}
	if opts.CommWeight <= 0 {
		opts.CommWeight = 1.0
	}
	if opts.HBMPenaltyPerGB <= 0 {
		opts.HBMPenaltyPerGB = 1000.0
	}
	model := DefaultMeshCostModel(g.Mesh)
	if opts.CostModel != nil {
		model = *opts.CostModel
	}
	fixed := map[string]bool{}
	baseSeeds := partitionSeedBase(g, fixed)

	evaluate := func(seeds map[string]ir.TensorSharding) *PartitionState {
		so := PropagationOptions{
			MaxIterations:     opts.MaxIterations,
			Directions:        []Direction{DirForward, DirBackward},
			UsePriorityRounds: opts.UsePriorityRounds,
			PreferBatch:       opts.PreferBatch,
			PreferLargestDim:  true,
			EnableBarriers:    true,
			EnableGroups:      true,
			TrackUnreduced:    true,
			RecordTrace:       false,
			Seeds:             seeds,
		}
		res := Solve(g, so)
		hbm := ir.AnalyzeHBM(g, res.Shardings, opts.CapacityGB)
		comm := PartitionCommunicationMs(g, res.Shardings, model)
		overflow := 0.0
		if hbm.OOM {
			overflow = hbm.PerChip.GB() - opts.CapacityGB
			if overflow < 0 {
				overflow = 0
			}
		}
		penalty := overflow * opts.HBMPenaltyPerGB
		verify := VerifyShardingConsistency(g, res.Shardings)
		invalid := !verify.OK
		if invalid {
			// Incompatible cross-tensor seeds (e.g. the same mesh axis requested
			// on two dimensions) are infeasible; steer the beam away from them.
			penalty += 1e9 * float64(len(verify.Issues))
		}
		return &PartitionState{
			Seeds:         cloneShardingMap(seeds),
			Signature:     seedSignature(seeds),
			Score:         comm*opts.CommWeight + penalty,
			CommMs:        comm,
			OverflowGB:    overflow,
			PenaltyMs:     penalty,
			PeakGB:        hbm.PerChip.GB(),
			OOM:           hbm.OOM,
			Invalid:       invalid,
			InvalidIssues: len(verify.Issues),
			solved:        res.Shardings,
			result:        res,
			hbm:           hbm,
		}
	}

	// Rank tensors by footprint (weights slightly boosted because data-parallel
	// weight sharding is the primary HBM lever).
	type rankedTensor struct {
		name  string
		score float64
	}
	var ranked []rankedTensor
	for name, t := range g.Tensors {
		if fixed[name] {
			continue
		}
		score := t.Bytes()
		if t.Role == ir.RoleWeight || t.Role == ir.RoleParameter {
			score *= 1.25
		}
		ranked = append(ranked, rankedTensor{name: name, score: score})
	}
	sort.SliceStable(ranked, func(i, j int) bool {
		if ranked[i].score != ranked[j].score {
			return ranked[i].score > ranked[j].score
		}
		return ranked[i].name < ranked[j].name
	})
	if len(ranked) > opts.MaxSearchTensors {
		ranked = ranked[:opts.MaxSearchTensors]
	}

	candOpts := CandidateOptions{
		MaxCandidates:      opts.MaxCandidates,
		IncludeReplication: true,
		AxisOrder:          opts.Axes,
		PreferBatch:        opts.PreferBatch,
		AllowMultiAxis:     true,
	}
	candidatesByTensor := map[string][]ShardingCandidate{}
	searchTensors := make([]string, 0, len(ranked))
	candCounts := map[string]int{}
	for _, rt := range ranked {
		t := g.Tensors[rt.name]
		base := baseSeeds[rt.name]
		// Generate relative to graph/constraint seed, not propagated state.
		cands := GenerateTensorCandidates(t, g.Mesh, base, opts.Axes, candOpts)
		candidatesByTensor[rt.name] = cands
		candCounts[rt.name] = len(cands)
		if len(cands) > 1 {
			searchTensors = append(searchTensors, rt.name)
		}
	}

	evals := 0
	initial := evaluate(baseSeeds)
	evals++
	beam := []*PartitionState{initial}
	best := initial

	for _, name := range searchTensors {
		type keyedState struct {
			state *PartitionState
			key   string
		}
		seen := map[string]bool{}
		var expanded []*PartitionState
		consider := func(st *PartitionState) {
			// Key includes only this tensor's candidate plus full seed signature.
			k := st.Signature
			if seen[k] {
				return
			}
			seen[k] = true
			expanded = append(expanded, st)
		}
		// Retain every current beam state (option to leave tensor unchanged).
		for _, st := range beam {
			consider(st)
		}
		for _, st := range beam {
			for _, cand := range candidatesByTensor[name] {
				seeds := cloneShardingMap(st.Seeds)
				if seeds[name].Key() == cand.Sharding.Key() {
					continue
				}
				cp := cand.Sharding.Clone()
				cp.EnsureDims(g.Tensors[name].Shape.Rank())
				seeds[name] = cp
				sig := seedSignature(seeds)
				if seen[sig] {
					continue
				}
				// Compute chosen map cheaply for tie diagnostics.
				chosen := map[string]string{}
				for k, v := range st.Chosen {
					chosen[k] = v
				}
				chosen[name] = cand.Kind + ":" + cand.Axis
				next := evaluate(seeds)
				evals++
				next.Chosen = chosen
				seen[sig] = true
				expanded = append(expanded, next)
			}
		}
		sort.SliceStable(expanded, func(i, j int) bool {
			a, b := expanded[i], expanded[j]
			if a.Score != b.Score {
				return a.Score < b.Score
			}
			if a.CommMs != b.CommMs {
				return a.CommMs < b.CommMs
			}
			if a.PeakGB != b.PeakGB {
				return a.PeakGB < b.PeakGB
			}
			return a.Signature < b.Signature
		})
		if len(expanded) > opts.BeamWidth {
			expanded = expanded[:opts.BeamWidth]
		}
		beam = expanded
		if len(beam) > 0 && beam[0].Score < best.Score {
			best = beam[0]
		}
	}

	finalShardings := cloneShardingMap(best.solved)
	finalResult := best.result
	finalHBM := best.hbm
	var guardReport *OOMGuardReport
	if opts.OOMGuard && finalHBM.OOM {
		gopts := DefaultOOMGuardOptions(opts.CapacityGB)
		if len(opts.Axes) > 0 {
			gopts.PreferredAxes = opts.Axes
		}
		var guarded map[string]ir.TensorSharding
		guardReport, guarded = ApplyOOMGuard(g, finalShardings, gopts)
		if guardReport.Applied {
			so := PropagationOptions{
				MaxIterations:     opts.MaxIterations,
				Directions:        []Direction{DirForward, DirBackward},
				UsePriorityRounds: opts.UsePriorityRounds,
				PreferBatch:       opts.PreferBatch,
				PreferLargestDim:  true,
				EnableBarriers:    true,
				EnableGroups:      true,
				TrackUnreduced:    true,
				RecordTrace:       true,
				Seeds:             guarded,
			}
			finalResult = Solve(g, so)
			finalShardings = finalResult.Shardings
			finalHBM = ir.AnalyzeHBM(g, finalShardings, opts.CapacityGB)
		}
	}
	comm := PartitionCommunicationMs(g, finalShardings, model)
	overflow := 0.0
	if finalHBM.OOM {
		overflow = finalHBM.PerChip.GB() - opts.CapacityGB
		if overflow < 0 {
			overflow = 0
		}
	}
	penalty := overflow * opts.HBMPenaltyPerGB
	res := &PartitionResult{
		Shardings:           finalShardings,
		Solver:              finalResult,
		HBM:                 finalHBM,
		OOMGuard:            guardReport,
		OOM:                 finalHBM.OOM,
		CommunicationMs:     comm,
		HBMOverflowGB:       overflow,
		HBMOverflowPenalty:  penalty,
		Objective:           comm*opts.CommWeight + penalty,
		BeamsExplored:       len(beam),
		Evaluations:         evals,
		SearchTensors:       searchTensors,
		CandidatesPerTensor: candCounts,
		CostModel:           model,
		BestState:           best,
	}
	return res
}
