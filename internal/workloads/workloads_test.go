package workloads

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/scheduler"
	"github.com/cheranrajamanikam/shardcraft/internal/sim"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func TestEmbeddedWorkloadRegistryCatalog(t *testing.T) {
	wantIDs := []string{
		"llama-405b", "deepseek-moe", "long-context-ring", "fsdp-zero3",
		"megatron-tp8", "dualpipe", "multimodal-vlm", "fp8-disagg",
		"moe-hot-expert", "hpc-3d-fft", "ironwood-256", "shardy-playground",
	}
	if Count() != 12 || len(wantIDs) != 12 {
		t.Fatalf("registry count = %d, want 12", Count())
	}
	ids := IDs()
	for i, want := range wantIDs {
		if i >= len(ids) || ids[i] != want {
			t.Fatalf("IDs[%d] = %q, want %q (all=%v)", i, ids[i], want, ids)
		}
	}
	all := All()
	infos := Infos()
	if len(all) != 12 || len(infos) != 12 {
		t.Fatalf("All=%d Infos=%d, want 12", len(all), len(infos))
	}
	seen := map[string]bool{}
	for i, p := range all {
		if seen[p.ID] {
			t.Fatalf("duplicate preset id %q", p.ID)
		}
		seen[p.ID] = true
		if p.Name == "" || p.Category == "" || p.Summary == "" || p.Description == "" || p.Topology == "" || p.Algorithm == "" || p.Source == "" {
			t.Fatalf("incomplete preset metadata: %+v", p)
		}
		if len(p.Tags) == 0 {
			t.Fatalf("%s has no tags", p.ID)
		}
		if p.ExpectedMFU <= 0 || p.ExpectedMFU > 100 || p.BaselineMFU < 0 || p.BaselineMFU >= p.ExpectedMFU {
			t.Fatalf("%s has invalid MFU metadata: baseline=%v expected=%v", p.ID, p.BaselineMFU, p.ExpectedMFU)
		}
		if p.MFUGainPct <= 0 {
			t.Fatalf("%s has non-positive MFU gain %v", p.ID, p.MFUGainPct)
		}
		info := infos[i]
		if info.ID != p.ID || info.Ranks <= 0 || info.Ops <= 0 || info.Tensors <= 0 || info.Mesh == "" || len(info.Axes) == 0 {
			t.Fatalf("%s derived info incomplete: %+v", p.ID, info)
		}
		got, ok := Get(p.ID)
		if !ok || got.ID != p.ID || got.Source != p.Source {
			t.Fatalf("Get(%q) failed", p.ID)
		}
		byInfo, ok := Info(p.ID)
		if !ok || byInfo.ID != p.ID || byInfo.Ranks != info.Ranks {
			t.Fatalf("Info(%q) failed", p.ID)
		}
		// Returned slices must be copies.
		info.Axes[0] = "mutated"
		if fresh, _ := Info(p.ID); fresh.Axes[0] == "mutated" {
			t.Fatalf("%s Info did not copy axes", p.ID)
		}
	}
	cats := Categories()
	if len(cats) < 5 {
		t.Fatalf("expected diverse categories, got %v", cats)
	}
	for alias, want := range map[string]string{
		"llama405b": "llama-405b", "deepseek-v3": "deepseek-moe", "1m-context": "long-context-ring",
		"fsdp": "fsdp-zero3", "zero3": "fsdp-zero3", "megatron": "megatron-tp8",
		"dualpipe-pp": "dualpipe", "vlm": "multimodal-vlm", "fp8": "fp8-disagg",
		"hot-expert": "moe-hot-expert", "3d-fft": "hpc-3d-fft", "ironwood256": "ironwood-256",
		"playground": "shardy-playground",
	} {
		if got, ok := Get(alias); !ok || got.ID != want {
			t.Fatalf("alias %q resolved to %q, want %q", alias, got.ID, want)
		}
	}
	if _, ok := Get("does-not-exist"); ok {
		t.Fatal("unknown preset should not resolve")
	}
	if _, err := Graph("does-not-exist"); err == nil {
		t.Fatal("Graph(unknown) should error")
	}
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("MustGet(unknown) should panic")
			}
		}()
		_ = MustGet("nope")
	}()
}

func TestAllTwelveWorkloadsParsePropagateAndSimulate(t *testing.T) {
	if Count() != 12 {
		t.Fatalf("expected 12 workloads, got %d", Count())
	}
	for _, p := range All() {
		p := p
		t.Run(p.ID, func(t *testing.T) {
			g, err := Graph(p.ID)
			if err != nil {
				t.Fatalf("parse: %v", err)
			}
			if issues := ir.Verify(g); len(issues) != 0 {
				t.Fatalf("verify: %v", issues)
			}
			info, _ := Info(p.ID)
			if g.Mesh.NumDevices() != info.Ranks || len(g.Ops) != info.Ops {
				t.Fatalf("derived info mismatch: ranks=%d/%d ops=%d/%d", g.Mesh.NumDevices(), info.Ranks, len(g.Ops), info.Ops)
			}
			// Full pipeline: parse -> auto-shard/propagate -> synthesize ->
			// route -> simulate -> schedule -> Perfetto/scorecard.
			res, err := sim.RunPipeline(sim.PipelineInput{
				Source:       p.Source,
				TopologyName: p.Topology,
				AutoShard:    true,
				Seed:         42,
			})
			if err != nil {
				t.Fatalf("pipeline: %v", err)
			}
			if res.Graph == nil || res.Partition == nil || res.Synthesis == nil || res.Topology == nil {
				t.Fatal("pipeline missing parse/shard artifacts")
			}
			if res.Partition.Solver != nil && !res.Partition.Solver.Converged {
				t.Fatalf("propagation did not converge: %+v", res.Partition.Solver.Audit)
			}
			if len(res.Partition.Shardings) == 0 {
				t.Fatal("auto-partitioner produced no shardings")
			}
			if len(res.Collectives) == 0 || len(res.Simulations) != len(res.Collectives) {
				t.Fatalf("collectives=%d simulations=%d", len(res.Collectives), len(res.Simulations))
			}
			for i, pc := range res.Collectives {
				if pc.Plan == nil || pc.Sim == nil || pc.Sim.DurationNs <= 0 {
					t.Fatalf("collective %d (%s) not routed/simulated", i, pc.Op.ID)
				}
				if len(pc.Plan.Rounds) == 0 || pc.Plan.TransferCount() == 0 {
					t.Fatalf("collective %d (%s) plan has no flows", i, pc.Op.ID)
				}
			}
			if res.Simulation == nil || res.Simulation.DurationNs <= 0 || res.Simulation.TotalBarrierNs < 0 {
				t.Fatalf("aggregate simulation invalid: %+v", res.Simulation)
			}
			if res.Telemetry == nil || len(res.Telemetry.Series) == 0 {
				t.Fatal("telemetry series missing")
			}
			if res.DAG == nil || res.Overlap == nil || res.Critical == nil || res.Metrics.TotalMs <= 0 {
				t.Fatal("schedule/metrics missing")
			}
			if res.Metrics.MFU < 0 || res.Metrics.MFU > 1 || res.Metrics.HFU < 0 || res.Metrics.HFU > 1 {
				t.Fatalf("MFU/HFU out of bounds: MFU=%v HFU=%v", res.Metrics.MFU, res.Metrics.HFU)
			}
			if res.Summary.MFU != res.Metrics.MFU || res.Summary.StepMs != res.Metrics.TotalMs {
				t.Fatalf("summary mismatch: %+v vs %+v", res.Summary, res.Metrics)
			}
			if res.Barrier == nil || res.Critical.Bottlenecks == nil {
				t.Fatal("barrier/critical analysis missing")
			}
			trace, err := scheduler.ParsePerfettoTrace(res.Perfetto)
			if err != nil || len(trace.TraceEvents) == 0 {
				t.Fatalf("Perfetto trace invalid: %v", err)
			}
			if res.Scorecard == "" {
				t.Fatal("empty scorecard")
			}
			t.Logf("%s: topology=%s ranks=%d collectives=%d step=%.4fms MFU=%.1f%% HFU=%.1f%% collective_ns=%.0f",
				p.ID, p.Topology, info.Ranks, len(res.Collectives), res.Metrics.TotalMs,
				res.Metrics.MFU*100, res.Metrics.HFU*100, res.Simulation.DurationNs)
		})
	}
}

func TestWorkloadSimulationDeterminism(t *testing.T) {
	p := MustGet("deepseek-moe")
	in := sim.PipelineInput{Source: p.Source, TopologyName: p.Topology, AutoShard: true, Seed: 1234}
	a, err := sim.RunPipeline(in)
	if err != nil {
		t.Fatalf("first run: %v", err)
	}
	b, err := sim.RunPipeline(in)
	if err != nil {
		t.Fatalf("second run: %v", err)
	}
	if a.Summary != b.Summary || len(a.Perfetto) == 0 || len(b.Perfetto) == 0 {
		t.Fatalf("non-deterministic pipeline summary:\n%+v\n%+v", a.Summary, b.Summary)
	}
	if a.Scorecard != b.Scorecard {
		t.Fatal("scorecard is not deterministic for the same seed")
	}
}
