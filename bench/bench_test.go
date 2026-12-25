package bench

import (
	"fmt"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/internal/shardy"
	"github.com/cheranrajamanikam/shardcraft/internal/sim"
	"github.com/cheranrajamanikam/shardcraft/internal/topology"
	"github.com/cheranrajamanikam/shardcraft/internal/workloads"
)

func benchmarkPreset(b *testing.B, id string) (source, topo, algo string) {
	b.Helper()
	p, ok := workloads.Get(id)
	if !ok {
		b.Fatalf("missing preset %q", id)
	}
	return p.Source, p.Topology, p.Algorithm
}

func BenchmarkShardyPropagation(b *testing.B) {
	for _, id := range []string{"llama-405b", "deepseek-moe", "ironwood-256"} {
		id := id
		b.Run(id, func(b *testing.B) {
			source, _, _ := benchmarkPreset(b, id)
			g, err := workloads.ParseSource(source)
			if err != nil {
				b.Fatalf("parse %s: %v", id, err)
			}
			opts := shardy.DefaultPropagationOptions()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				res := shardy.Solve(g, opts)
				if res == nil {
					b.Fatal("nil propagation result")
				}
			}
		})
	}
}

func BenchmarkShardyPartitionAutoShard(b *testing.B) {
	for _, id := range []string{"llama-405b", "deepseek-moe"} {
		id := id
		b.Run(id, func(b *testing.B) {
			source, _, _ := benchmarkPreset(b, id)
			g, err := workloads.ParseSource(source)
			if err != nil {
				b.Fatalf("parse %s: %v", id, err)
			}
			opts := shardy.DefaultPartitionOptions(288)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				res := shardy.AutoPartition(g, opts)
				if res == nil || len(res.Shardings) == 0 {
					b.Fatalf("unexpected partition result: %+v", res)
				}
			}
		})
	}
}

func allReduceOp(ranks int, bytes float64) collectives.CollectiveOp {
	op := collectives.CollectiveOp{ID: "bench-allreduce", Kind: collectives.OpAllReduce, Bytes: bytes}
	for i := 0; i < ranks; i++ {
		op.Ranks = append(op.Ranks, i)
	}
	return op
}

func BenchmarkPlanCollectives(b *testing.B) {
	topo := topology.MustPreset("NVL72")
	cases := []struct {
		name    string
		planner string
		ranks   int
		bytes   float64
	}{
		{name: "PAT-8x64MiB", planner: collectives.AlgoPATAllReduce, ranks: 8, bytes: 64 << 20},
		{name: "NVLS-8x64MiB", planner: collectives.AlgoNVLS, ranks: 8, bytes: 64 << 20},
		{name: "NVLS-72x64MiB", planner: collectives.AlgoNVLS, ranks: 72, bytes: 64 << 20},
		{name: "Ring-8x64MiB", planner: "ring-allreduce", ranks: 8, bytes: 64 << 20},
	}
	for _, tc := range cases {
		tc := tc
		b.Run(tc.name, func(b *testing.B) {
			planner, ok := collectives.PlannerByName(tc.planner)
			if !ok {
				b.Fatalf("planner %q not registered", tc.planner)
			}
			op := allReduceOp(tc.ranks, tc.bytes)
			if _, err := planner.Plan(op, topo, collectives.PlanOptions{}); err != nil {
				b.Fatalf("warmup plan: %v", err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				plan, err := planner.Plan(op, topo, collectives.PlanOptions{})
				if err != nil {
					b.Fatalf("plan: %v", err)
				}
				if plan == nil || len(plan.Ranks) != tc.ranks {
					b.Fatalf("unexpected plan: %+v", plan)
				}
			}
		})
	}
}

func BenchmarkSimulationPipeline(b *testing.B) {
	cases := []struct {
		name    string
		preset  string
		topo    string
		algo    string
		chaos   string
		frames  int
		onlySim bool
	}{
		{name: "llama-405b-NVL72-PAT", preset: "llama-405b", topo: "NVL72", algo: "pat"},
		{name: "deepseek-moe-NVL72-PAT", preset: "deepseek-moe", topo: "NVL72", algo: "pat"},
		{name: "deepseek-moe-NVL72-ring", preset: "deepseek-moe", topo: "NVL72", algo: "ring"},
		{name: "deepseek-moe-chaos-straggler", preset: "deepseek-moe", topo: "NVL72", algo: "pat", chaos: "straggler"},
	}
	for _, tc := range cases {
		tc := tc
		b.Run(tc.name, func(b *testing.B) {
			source, topo, _ := benchmarkPreset(b, tc.preset)
			topoName := tc.topo
			if topoName == "" {
				topoName = topo
			}
			in := sim.PipelineInput{
				Source:              source,
				TopologyName:        topoName,
				AutoShard:           true,
				CollectiveAlgorithm: tc.algo,
				ChaosPreset:         tc.chaos,
				Seed:                42,
			}
			if _, err := sim.RunPipeline(in); err != nil {
				b.Fatalf("warmup pipeline: %v", err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				res, err := sim.RunPipeline(in)
				if err != nil {
					b.Fatalf("pipeline: %v", err)
				}
				if res.Metrics.TotalMs < 0 || res.Graph == nil {
					b.Fatalf("invalid result: %+v", res)
				}
			}
		})
	}
}

func BenchmarkPacketFrameSampling(b *testing.B) {
	source, _, _ := benchmarkPreset(b, "deepseek-moe")
	res, err := sim.RunPipeline(sim.PipelineInput{
		Source: source, TopologyName: "NVL72", AutoShard: true,
		CollectiveAlgorithm: "pat", Seed: 7,
	})
	if err != nil {
		b.Fatalf("pipeline: %v", err)
	}
	if len(res.Collectives) == 0 {
		b.Fatal("no collectives to sample")
	}
	pc := res.Collectives[0]
	cfg := sim.FrameSamplerConfig{Frames: 24}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		frames, err := sim.SamplePacketFrames(pc.Plan, res.Topology, pc.Sim, cfg)
		if err != nil {
			b.Fatalf("sample frames: %v", err)
		}
		if len(frames) != cfg.Frames {
			b.Fatalf("frames = %d, want %d", len(frames), cfg.Frames)
		}
	}
}

func BenchmarkFullStudioPayloadEstimate(b *testing.B) {
	// Measures the repeated compile+simulate work that backs one studio
	// simulate request, including packet sampling for every collective.
	for _, id := range []string{"llama-405b", "deepseek-moe"} {
		id := id
		b.Run(fmt.Sprintf("%s-NVL72", id), func(b *testing.B) {
			source, _, _ := benchmarkPreset(b, id)
			in := sim.PipelineInput{
				Source: source, TopologyName: "NVL72", AutoShard: true,
				CollectiveAlgorithm: "pat", Seed: 11,
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				res, err := sim.RunPipeline(in)
				if err != nil {
					b.Fatalf("pipeline: %v", err)
				}
				for _, pc := range res.Collectives {
					if _, err := sim.SamplePacketFrames(pc.Plan, res.Topology, pc.Sim, sim.FrameSamplerConfig{Frames: 12}); err != nil {
						b.Fatalf("frames: %v", err)
					}
				}
			}
		})
	}
}
