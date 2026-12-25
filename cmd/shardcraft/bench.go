package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sort"
	"time"

	"github.com/cheranrajamanikam/shardcraft/internal/sim"
)

func init() {
	registerCommand("bench", "benchmark end-to-end compilation and simulation latency", runBench)
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(p * float64(len(sorted)-1))
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func runBench(args []string) int {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	var rf runFlags
	addRunFlags(fs, &rf)
	iterations := fs.Int("iterations", 5, "number of benchmark iterations")
	warmup := fs.Int("warmup", 1, "number of warmup iterations")
	asJSON := fs.Bool("json", false, "emit JSON output")
	if code, ok := parseFlags(fs, args); !ok {
		return code
	}
	if *iterations < 1 {
		*iterations = 1
	}
	if *warmup < 0 {
		*warmup = 0
	}
	in, presetID, err := rf.toInput()
	if err != nil {
		fail("%v", err)
		return 2
	}
	for i := 0; i < *warmup; i++ {
		if _, err := sim.RunPipeline(in); err != nil {
			fail("warmup failed: %v", err)
			return 1
		}
	}
	samples := make([]float64, 0, *iterations)
	var last *sim.PipelineResult
	for i := 0; i < *iterations; i++ {
		start := time.Now()
		res, err := sim.RunPipeline(in)
		elapsed := float64(time.Since(start).Microseconds()) / 1000.0
		if err != nil {
			fail("benchmark iteration %d failed: %v", i+1, err)
			return 1
		}
		last = res
		samples = append(samples, elapsed)
	}
	sorted := append([]float64(nil), samples...)
	sort.Float64s(sorted)
	mean := 0.0
	for _, v := range sorted {
		mean += v
	}
	mean /= float64(len(sorted))
	median := percentile(sorted, 0.5)
	p95 := percentile(sorted, 0.95)
	if *asJSON {
		payload := map[string]any{
			"preset": presetID, "topology": in.TopologyName, "algorithm": in.CollectiveAlgorithm,
			"iterations": *iterations, "samples_ms": samples,
			"min_ms": sorted[0], "mean_ms": mean, "median_ms": median, "p95_ms": p95,
			"mfu": last.Metrics.MFU, "step_ms": last.Metrics.TotalMs,
			"collectives": len(last.Collectives), "ranks": last.Summary.Ranks,
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(payload)
		return 0
	}
	printBanner("bench")
	heading("End-to-End Pipeline Benchmark")
	fmt.Printf("  %-18s %s · %s · %s\n", gray("Workload"), bold(presetID), cyan(in.TopologyName), violet(in.CollectiveAlgorithm))
	fmt.Printf("  %-18s %d iterations (+%d warmup) · %d ranks · %d collectives\n\n", gray("Config"), *iterations, *warmup, last.Summary.Ranks, len(last.Collectives))
	printTable([]string{"STATISTIC", "LATENCY"}, [][]string{
		{"min", fmtMs(sorted[0])},
		{"mean", fmtMs(mean)},
		{"median", bold(fmtMs(median))},
		{"p95", fmtMs(p95)},
		{"max", fmtMs(sorted[len(sorted)-1])},
		{"throughput", fmt.Sprintf("%.1f runs/s", 1000.0/mean)},
		{"simulated MFU", lime(fmtPct(last.Metrics.MFU))},
		{"simulated step", fmtMs(last.Metrics.TotalMs)},
	})
	success("bench complete · median %s · MFU %s", bold(fmtMs(median)), lime(fmtPct(last.Metrics.MFU)))
	return 0
}
