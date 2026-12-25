package scheduler

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func TestRooflineComputeAndMemoryBound(t *testing.T) {
	g := testIRGraph()
	hw := HardwareSpec{Name: "test-hw", BF16TFLOPS: 1000, FP8TFLOPS: 2000, HBMGB: 192, HBMBandwidthGBs: 8000, LinkBandwidthGBs: 900}
	matmul, _ := g.Op("matmul")
	act, _ := g.Op("act")
	roofMatmul := RooflineOpDuration(matmul, g, hw)
	roofAct := RooflineOpDuration(act, g, hw)
	wantFlops := 2.0 * 1024 * 1024 * 1024
	assertNearSch(t, "matmul flops", roofMatmul.Flops, wantFlops, 1e-9)
	assertNearSch(t, "matmul compute ms", roofMatmul.ComputeMs, wantFlops/(1000*1e9), 1e-9)
	assertNearSch(t, "matmul memory ms", roofMatmul.MemoryMs, 3*float64(1024*1024*2)/(8000*1e6), 1e-9)
	if roofMatmul.Bottleneck != "compute" {
		t.Fatalf("large matmul should be compute-bound, got %s", roofMatmul.Bottleneck)
	}
	if roofAct.Bottleneck != "memory" {
		t.Fatalf("elementwise op should be memory-bound, got %s", roofAct.Bottleneck)
	}
	assertNearSch(t, "ridge point", roofMatmul.RidgePoint, 1000*1e12/(8000*1e9), 1e-9)
	assertNearSch(t, "effective TFLOPS", EffectiveTFLOPS(wantFlops, roofMatmul.DurationMs), 1000, 1e-6)
}

func TestRooflineFP8AndGraphSummary(t *testing.T) {
	g := testIRGraph()
	hw := DefaultHardware()
	matmul, _ := g.Op("matmul")
	bf16 := RooflineOpDuration(matmul, g, hw)
	fp8Node := g.Tensors["y"]
	fp8Node.DType = ir.FP8
	fp8 := RooflineOpDuration(matmul, g, hw)
	fp8Node.DType = ir.BF16
	if fp8.DurationMs >= bf16.DurationMs {
		t.Fatalf("FP8 should be faster than BF16 on Tensor Cores: %v vs %v", fp8.DurationMs, bf16.DurationMs)
	}
	sum := RooflineGraph(g, hw)
	if len(sum.Ops) != 3 || sum.TotalFlops <= 0 || sum.DurationMs <= 0 || sum.CriticalOp == "" {
		t.Fatalf("invalid graph roofline summary: %+v", sum)
	}
	sorted := SortedRooflineOps(sum)
	if len(sorted) != 3 || sorted[0].DurationMs < sorted[2].DurationMs {
		t.Fatalf("sorted ops not descending: %+v", sorted)
	}
	if RooflineSummaryText(sum) == "" {
		t.Fatal("empty roofline summary text")
	}
}
