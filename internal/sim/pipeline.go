package sim

import (
	"fmt"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/internal/parser"
	"github.com/cheranrajamanikam/shardcraft/internal/scheduler"
	"github.com/cheranrajamanikam/shardcraft/internal/shardy"
	"github.com/cheranrajamanikam/shardcraft/internal/topology"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// PipelineInput configures the unified parse -> shard -> route -> simulate ->
// schedule flow.
type PipelineInput struct {
	Source              string
	TopologyName        string
	HardwareProfile     string
	AutoShard           bool
	CollectiveAlgorithm string
	ChaosPreset         string
	Faults              []FaultSpec
	Seed                uint64
	SimConfig           *SimConfig
	ShardOptions        *shardy.PartitionOptions
	Pipeline            *scheduler.PipelineConfig
}

// SimulationSummary is the compact before/after comparison payload.
type SimulationSummary struct {
	Topology          string  `json:"topology"`
	Hardware          string  `json:"hardware"`
	Mesh              string  `json:"mesh"`
	AutoShard         bool    `json:"auto_shard"`
	Ranks             int     `json:"ranks"`
	Ops               int     `json:"ops"`
	Collectives       int     `json:"collectives"`
	StepMs            float64 `json:"step_ms"`
	ComputeMs         float64 `json:"compute_ms"`
	ExposedCommMs     float64 `json:"exposed_comm_ms"`
	CollectiveTotalNs float64 `json:"collective_total_ns"`
	BubblePct         float64 `json:"bubble_pct"`
	MFU               float64 `json:"mfu"`
	HFU               float64 `json:"hfu"`
	BarrierBubbleNs   float64 `json:"barrier_bubble_ns"`
	ChaosFaults       int     `json:"chaos_faults"`
}

// PipelineResult contains every artifact produced by RunPipeline.
type PipelineResult struct {
	Graph            *ir.ComputationGraph
	Partition        *shardy.PartitionResult
	Synthesis        *shardy.SynthesisPlan
	Topology         *topology.TopologyGraph
	Hardware         scheduler.HardwareSpec
	Collectives      []PipelineCollective
	Simulation       *SimulationResult
	Simulations      []*SimulationResult
	Telemetry        *TelemetryReport
	Barrier          *BarrierReport
	Chaos            *ChaosInjector
	DAG              *scheduler.DAGSchedule
	Overlap          *scheduler.OverlapReport
	PipelineSchedule *scheduler.PipelineSchedule
	Metrics          scheduler.StepMetrics
	Critical         *scheduler.CriticalPathReport
	Perfetto         []byte
	Scorecard        string
	Summary          SimulationSummary
}

func parsePipelineSource(src string) (*ir.ComputationGraph, error) {
	trimmed := strings.TrimSpace(src)
	if trimmed == "" {
		return nil, fmt.Errorf("pipeline source is empty")
	}
	switch {
	case strings.Contains(trimmed, "sdy.mesh"):
		return parser.ParseModule(src)
	case strings.HasPrefix(trimmed, "{"):
		return parser.ParseWorkloadJSON([]byte(src))
	default:
		return parser.ParseWorkloadYAML([]byte(src))
	}
}

// RunPipeline executes the full SHARDCRAFT compilation and simulation stack.
func RunPipeline(in PipelineInput) (*PipelineResult, error) {
	g, err := parsePipelineSource(in.Source)
	if err != nil {
		return nil, fmt.Errorf("parse source: %w", err)
	}
	meshRanks := g.Mesh.NumDevices()
	if meshRanks <= 0 {
		return nil, fmt.Errorf("parsed graph %q has no device mesh", g.Name)
	}
	preset := in.TopologyName
	if preset == "" {
		preset = "NVL72"
	}
	var topo *topology.TopologyGraph
	if strings.EqualFold(strings.TrimSpace(preset), "ironwood-256") {
		// Dedicated 256-chip Ironwood 3D torus (8x8x4) for the mega-batch
		// workload; it is intentionally not part of the compact catalog.
		topo = topology.BuildIronwood3DTorus(8, 8, 4)
	} else {
		topo, err = topology.BuildPreset(preset)
		if err != nil {
			return nil, err
		}
	}
	if meshRanks > len(topo.Devices) {
		return nil, fmt.Errorf("topology %s has %d devices, mesh needs %d", preset, len(topo.Devices), meshRanks)
	}
	profile := in.HardwareProfile
	if profile == "" {
		profile = topo.Devices[0].Profile
	}
	hw := scheduler.HardwareFromProfile(profile)
	res := &PipelineResult{Graph: g, Topology: topo, Hardware: hw}

	if in.AutoShard {
		opts := shardy.DefaultPartitionOptions(hw.HBMGB)
		if in.ShardOptions != nil {
			opts = *in.ShardOptions
		}
		res.Partition = shardy.AutoPartition(g, opts)
		res.Synthesis = shardy.SynthesizeCollectives(g, res.Partition.Shardings, shardy.DefaultSynthesisOptions())
		shardy.FuseCollectives(res.Synthesis)
	} else {
		res.Partition = &shardy.PartitionResult{
			Shardings: map[string]ir.TensorSharding{},
			HBM:       ir.AnalyzeHBM(g, nil, hw.HBMGB),
		}
		for name, t := range g.Tensors {
			if t != nil && t.Sharding != nil {
				res.Partition.Shardings[name] = *t.Sharding
			}
		}
		res.Synthesis = shardy.SynthesizeCollectives(g, res.Partition.Shardings, shardy.DefaultSynthesisOptions())
	}
	pcs, err := planPipelineCollectives(g, res.Synthesis, res.Partition.Shardings, topo, in.CollectiveAlgorithm)
	if err != nil {
		return nil, err
	}
	res.Collectives = pcs

	// Clone topology before fault injection so repeat runs stay isolated.
	if in.ChaosPreset != "" || len(in.Faults) > 0 {
		res.Topology = topo.Clone()
		topo = res.Topology
	}
	cfg := DefaultSimConfig()
	if in.SimConfig != nil {
		cfg = *in.SimConfig
	}
	sim := NewSimulator(topo, cfg)
	sim.SetSeed(in.Seed)
	var chaos *ChaosInjector
	if in.ChaosPreset != "" {
		chaos, err = ApplyChaosPreset(in.ChaosPreset, topo, meshRanks, in.Seed)
		if err != nil {
			return nil, err
		}
	}
	if len(in.Faults) > 0 {
		if chaos == nil {
			chaos = NewChaosInjector(in.Seed)
		}
		for _, f := range in.Faults {
			chaos.Add(f)
		}
	}
	if chaos != nil {
		res.Chaos = chaos
		chaos.ApplyTo(sim)
	}
	ops, err := g.TopologicalSort()
	if err != nil {
		ops = append([]*ir.GraphOp(nil), g.Ops...)
	}
	comm := make([]scheduler.CommActivity, 0, len(pcs))
	aggregate := &SimulationResult{
		PlanID: "pipeline-aggregate", Algorithm: "pipeline", OpKind: collectives.OpAllReduce,
		Ranks: make([]int, 0, meshRanks), PerRankFinishNs: map[int]float64{},
	}
	for i := 0; i < meshRanks; i++ {
		aggregate.Ranks = append(aggregate.Ranks, i)
		aggregate.PerRankFinishNs[i] = 0
	}
	for i := range pcs {
		pc := &pcs[i]
		sr, err := sim.RunPlan(pc.Plan)
		if err != nil {
			return nil, fmt.Errorf("simulate %s: %w", pc.Op.ID, err)
		}
		pc.Sim = sr
		res.Simulations = append(res.Simulations, sr)
		aggregate.DurationNs += sr.DurationNs
		aggregate.TotalBarrierNs += sr.TotalBarrierNs
		aggregate.Rounds = append(aggregate.Rounds, sr.Rounds...)
		aggregate.Flows = append(aggregate.Flows, sr.Flows...)
		for rank, finish := range sr.PerRankFinishNs {
			if finish > aggregate.PerRankFinishNs[rank] {
				aggregate.PerRankFinishNs[rank] = finish
			}
		}
		afterOp := ops[i%len(ops)].IDOrName()
		if pc.Synthetic.FromOp != "" {
			afterOp = pc.Synthetic.FromOp
		}
		comm = append(comm, scheduler.CommActivity{
			ID: pc.Op.ID, Name: pc.Op.ID, Kind: pc.Op.Kind,
			AfterOp: afterOp, Bytes: pc.Op.Bytes,
			DurationMs: sr.DurationNs / 1e6,
			Algorithm:  pc.Plan.Algorithm,
		})
	}
	aggregate.MessageBytes = res.Partition.HBM.PeakDeviceGB * 1e9
	aggregate.AlgBWGBs = collectives.AlgBWGBs(aggregate.MessageBytes, aggregate.DurationNs)
	res.Simulation = aggregate
	res.Telemetry = BuildTelemetry(sim, 1000)
	res.Barrier = PropagateBarrierBubbles(aggregate, res.Chaos)

	dag, err := scheduler.ScheduleDAG(g, hw, comm, scheduler.DAGSchedulerOptions{AllowAsyncOverlap: false})
	if err != nil {
		return nil, fmt.Errorf("schedule DAG: %w", err)
	}
	res.DAG = dag
	res.Overlap = scheduler.ApplyAsyncOverlap(dag, g, scheduler.OverlapOptions{})
	if in.Pipeline != nil {
		pipe, err := scheduler.BuildPipelineSchedule(*in.Pipeline)
		if err != nil {
			return nil, fmt.Errorf("pipeline schedule: %w", err)
		}
		res.PipelineSchedule = pipe
	}
	res.Metrics = scheduler.ComputeStepMetrics(hw, g, dag, res.PipelineSchedule)
	res.Critical = scheduler.AnalyzeCriticalPath(dag, g)

	ranks := make([]int, 0, meshRanks)
	for i := 0; i < meshRanks; i++ {
		ranks = append(ranks, i)
	}
	trace := scheduler.TraceFromGraphAndSchedule(g, dag, ranks)
	if res.PipelineSchedule != nil {
		scheduler.ExportPipelinePerfetto(res.PipelineSchedule, ranks, trace)
	}
	scheduler.AddCounterTracks(trace, pipelineCounterSeries(res, ranks))
	data, err := trace.Marshal()
	if err != nil {
		return nil, err
	}
	res.Perfetto = data
	res.Scorecard = scheduler.GenerateMarkdownScorecard(scheduler.ScorecardInput{
		Title:    "SHARDCRAFT Simulation Pipeline Scorecard",
		Topology: topo.Name, HardwareName: hw.Name,
		Mesh: meshStringFromMesh(g.Mesh), Ranks: meshRanks, Collectives: len(pcs),
		Hardware: hw, Roofline: scheduler.RooflineGraph(g, hw),
		DAG: dag, Overlap: res.Overlap, Pipeline: res.PipelineSchedule,
		Metrics: res.Metrics, Critical: res.Critical,
		BarrierSummary: FormatBarrierReport(res.Barrier),
		ChaosSummary:   chaosSummaryText(res.Chaos),
	})
	chaosFaults := 0
	if res.Chaos != nil {
		chaosFaults = len(res.Chaos.Faults)
	}
	res.Summary = SimulationSummary{
		Topology: topo.Name, Hardware: hw.Name, Mesh: meshStringFromMesh(g.Mesh),
		AutoShard: in.AutoShard, Ranks: meshRanks, Ops: len(g.Ops), Collectives: len(pcs),
		StepMs: res.Metrics.TotalMs, ComputeMs: res.Metrics.ComputeMs,
		ExposedCommMs: res.Metrics.ExposedCommMs, CollectiveTotalNs: aggregate.DurationNs,
		BubblePct: res.Metrics.PipelineBubblePct, MFU: res.Metrics.MFU, HFU: res.Metrics.HFU,
		BarrierBubbleNs: res.Barrier.TotalBubbleNs, ChaosFaults: chaosFaults,
	}
	return res, nil
}

func meshStringFromMesh(m ir.DeviceMesh) string {
	parts := make([]string, 0, len(m.Axes))
	for _, a := range m.Axes {
		parts = append(parts, a.Name+"="+itoaSim(a.Size))
	}
	return strings.Join(parts, "x")
}

func chaosSummaryText(c *ChaosInjector) string {
	if c == nil {
		return "none"
	}
	return fmt.Sprintf("faults=%d", len(c.Faults))
}

func pipelineCounterSeries(res *PipelineResult, ranks []int) []scheduler.CounterSeries {
	rank := 0
	if len(ranks) > 0 {
		rank = ranks[0]
	}
	var util, hbm, active []scheduler.CounterSample
	if res.Telemetry != nil {
		ids := make([]string, 0, len(res.Telemetry.Series))
		for id := range res.Telemetry.Series {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		for _, id := range ids {
			samples := res.Telemetry.Series[id]
			if len(samples) == 0 {
				continue
			}
			for _, s := range samples {
				util = append(util, scheduler.CounterSample{
					TimeMs: s.StartNs / 1e6, Value: s.Utilization * 100,
					Args: map[string]any{"link": id},
				})
			}
			break // one representative link track for compact traces
		}
	}
	peak := res.Partition.HBM.PeakDeviceGB
	if peak > 0 {
		hbm = append(hbm, scheduler.CounterSample{TimeMs: 0, Value: peak})
	}
	collectiveCount := 0
	for _, ev := range res.DAG.Events {
		if ev.Stream == scheduler.StreamCollective {
			collectiveCount++
			active = append(active, scheduler.CounterSample{TimeMs: ev.StartMs, Value: float64(collectiveCount)})
		}
	}
	return scheduler.StandardCounterSeries(rank, util, hbm, active)
}
