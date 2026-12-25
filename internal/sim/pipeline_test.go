package sim

import (
	"strings"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/scheduler"
)

func pipelineTestSource() string {
	return `sdy.mesh @mesh = <["data"=2, "tensor"=4]>
func.func @pipeline(%x: tensor<512x512xbf16>, %w: tensor<512x512xbf16>) -> tensor<512x512xbf16> {
  %y = stablehlo.dot_general %x, %w {name = "proj"} : (tensor<512x512xbf16>, tensor<512x512xbf16>) -> tensor<512x512xbf16>
  %z = stablehlo.add %y, %y {name = "act"} : (tensor<512x512xbf16>, tensor<512x512xbf16>) -> tensor<512x512xbf16>
  sdy.sharding_constraint %x, sharding=#sdy.sharding<@mesh, [{}, {"tensor"}]>
  return %z : tensor<512x512xbf16>
}`
}

func TestFullPipelineNaiveVsAutoShardedMFU(t *testing.T) {
	src := pipelineTestSource()
	naive, err := RunPipeline(PipelineInput{Source: src, TopologyName: "NVL72", AutoShard: false, Seed: 42})
	if err != nil {
		t.Fatalf("naive pipeline: %v", err)
	}
	auto, err := RunPipeline(PipelineInput{Source: src, TopologyName: "NVL72", AutoShard: true, Seed: 42})
	if err != nil {
		t.Fatalf("auto pipeline: %v", err)
	}
	for name, res := range map[string]*PipelineResult{"naive": naive, "auto": auto} {
		if res.Graph == nil || len(res.Collectives) == 0 || len(res.Simulations) != len(res.Collectives) {
			t.Fatalf("%s: missing graph/collectives/simulations", name)
		}
		if res.DAG == nil || res.Overlap == nil || res.Critical == nil || res.Telemetry == nil || res.Barrier == nil {
			t.Fatalf("%s: missing schedule or telemetry", name)
		}
		trace, err := scheduler.ParsePerfettoTrace(res.Perfetto)
		if err != nil || len(trace.TraceEvents) == 0 {
			t.Fatalf("%s: invalid Perfetto trace: %v", name, err)
		}
		if !strings.Contains(res.Scorecard, "MFU") || res.Summary.MFU != res.Metrics.MFU {
			t.Fatalf("%s: scorecard/summary mismatch", name)
		}
		if res.Metrics.MFU < 0 || res.Metrics.MFU > 1 || res.Simulation.DurationNs <= 0 {
			t.Fatalf("%s: invalid metrics %s", name, scheduler.MetricsSummary(res.Metrics))
		}
	}
	t.Logf("naive: %s collective_ns=%.0f shardings=%v synth=%d", scheduler.MetricsSummary(naive.Metrics), naive.Summary.CollectiveTotalNs, naive.Partition.Shardings, len(naive.Synthesis.Collectives))
	t.Logf("auto:  %s collective_ns=%.0f shardings=%v synth=%d", scheduler.MetricsSummary(auto.Metrics), auto.Summary.CollectiveTotalNs, auto.Partition.Shardings, len(auto.Synthesis.Collectives))
	if auto.Summary.CollectiveTotalNs <= 0 || naive.Summary.CollectiveTotalNs <= 0 {
		t.Fatal("expected positive collective simulation time in both configs")
	}
	// Auto-sharding should change at least one of MFU or collective traffic.
	if auto.Metrics.MFU == naive.Metrics.MFU && auto.Summary.CollectiveTotalNs == naive.Summary.CollectiveTotalNs {
		t.Fatal("auto-sharding had no measurable effect on MFU or collective time")
	}
}

func TestPipelineChaosAlgorithmAndErrors(t *testing.T) {
	src := pipelineTestSource()
	chaos, err := RunPipeline(PipelineInput{
		Source: src, TopologyName: "NVL72", AutoShard: true,
		CollectiveAlgorithm: "ring-allreduce", ChaosPreset: "straggler", Seed: 7,
		Pipeline: &scheduler.PipelineConfig{Stages: 2, Microbatches: 4, FwdMs: 1, BwdMs: 1},
	})
	if err != nil {
		t.Fatalf("chaos pipeline: %v", err)
	}
	if chaos.Chaos == nil || len(chaos.Chaos.Faults) == 0 || chaos.Summary.ChaosFaults == 0 {
		t.Fatal("chaos faults missing from pipeline result")
	}
	if chaos.PipelineSchedule == nil || chaos.Barrier.TotalBubbleNs < 0 {
		t.Fatal("pipeline schedule or barrier report missing")
	}
	if chaos.Telemetry == nil || len(chaos.Perfetto) == 0 {
		t.Fatal("telemetry or Perfetto export missing")
	}
	if _, err := RunPipeline(PipelineInput{Source: ""}); err == nil {
		t.Fatal("expected empty source error")
	}
	if _, err := RunPipeline(PipelineInput{Source: src, TopologyName: "nonexistent"}); err == nil {
		t.Fatal("expected unknown topology error")
	}
	if _, err := RunPipeline(PipelineInput{Source: src, TopologyName: "NVL72", ChaosPreset: "bogus"}); err == nil {
		t.Fatal("expected unknown chaos preset error")
	}
}
