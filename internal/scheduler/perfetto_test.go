package scheduler

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
)

func TestPerfettoChromeTraceSchemaAndRoundTrip(t *testing.T) {
	g := testIRGraph()
	hw := DefaultHardware()
	comm := []CommActivity{{ID: "ag", Name: "allgather", Kind: collectives.OpAllGather, AfterOp: "matmul", Bytes: 1 << 20}}
	dag, err := ScheduleDAG(g, hw, comm, DAGSchedulerOptions{AllowAsyncOverlap: true})
	if err != nil {
		t.Fatalf("ScheduleDAG: %v", err)
	}
	ranks := []int{0, 1, 2, 3}
	trace := TraceFromGraphAndSchedule(g, dag, ranks)
	if trace.DisplayTimeUnit != "us" || len(trace.TraceEvents) != len(dag.Events)*len(ranks) {
		t.Fatalf("unexpected trace header/event count: %d", len(trace.TraceEvents))
	}
	for _, ev := range trace.TraceEvents {
		if ev.Ph != "X" || ev.Ts < 0 || ev.Dur < 0 || ev.Pid < 1 || ev.Pid > 4 || ev.Tid > 1 {
			t.Fatalf("invalid Chrome-Trace event: %+v", ev)
		}
	}
	data, err := trace.Marshal()
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	parsed, err := ParsePerfettoTrace(data)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if len(parsed.TraceEvents) != len(trace.TraceEvents) || parsed.Metadata["graph"] != "roofline-test" {
		t.Fatalf("Perfetto JSON roundtrip mismatch: %+v", parsed.Metadata)
	}
	counterSamples := []CounterSample{{TimeMs: 0, Value: 25.5}, {TimeMs: 1, Value: 80.0}}
	mk := func(v float64) []CounterSample {
		return []CounterSample{{TimeMs: 0, Value: v}, {TimeMs: 1, Value: v}}
	}
	series := StandardCounterSeries(0, counterSamples, mk(288), mk(3))
	AddCounterTracks(trace, series)
	if CounterSummary(series) == "" {
		t.Fatal("empty counter summary")
	}
	counters := 0
	for _, ev := range trace.TraceEvents {
		if ev.Ph == "C" {
			counters++
			if ev.Args["unit"] == nil || ev.Args["value"] == nil {
				t.Fatalf("counter event missing unit/value: %+v", ev)
			}
		}
	}
	if counters != 6 {
		t.Fatalf("counter events = %d, want 6", counters)
	}
	pipe, err := BuildPipelineSchedule(PipelineConfig{Stages: 2, Microbatches: 2, FwdMs: 1, BwdMs: 1})
	if err != nil {
		t.Fatalf("pipeline: %v", err)
	}
	ExportPipelinePerfetto(pipe, ranks, trace)
	stageLanes := 0
	for _, ev := range trace.TraceEvents {
		if ev.Tid >= 10 {
			stageLanes++
		}
	}
	if stageLanes == 0 {
		t.Fatal("pipeline stage lanes missing from Perfetto trace")
	}
}

func TestScorecardReportGeneration(t *testing.T) {
	g := testIRGraph()
	hw := DefaultHardware()
	dag, err := ScheduleDAG(g, hw, nil, DAGSchedulerOptions{AllowAsyncOverlap: true})
	if err != nil {
		t.Fatalf("ScheduleDAG: %v", err)
	}
	metrics := ComputeStepMetrics(hw, g, dag, nil)
	crit := AnalyzeCriticalPath(dag, g)
	sweep := RunWhatIfSweep(g, hw, dag, metrics, []WhatIfScenario{{Name: "nvls", Algorithm: "nvls"}})
	in := ScorecardInput{
		Title: "Unit Test Scorecard", Topology: "NVL72", HardwareName: hw.Name,
		Mesh: meshString(g.Mesh), Ranks: 8, Hardware: hw, Roofline: RooflineGraph(g, hw),
		DAG: dag, Metrics: metrics, Critical: crit, Sweep: sweep,
		BarrierSummary: "bubbles=2", ChaosSummary: "none",
	}
	md := GenerateMarkdownScorecard(in)
	for _, want := range []string{"Unit Test Scorecard", "## Step Performance", "MFU", "HFU", "## Roofline", "## Top 5 Bottlenecks", "## What-If Sweep", "## Simulation Notes"} {
		if !strings.Contains(md, want) {
			t.Fatalf("scorecard missing %q", want)
		}
	}
	path := filepath.Join(t.TempDir(), "scorecard.md")
	if err := WriteScorecard(path, in); err != nil {
		t.Fatalf("WriteScorecard: %v", err)
	}
	back, err := os.ReadFile(path)
	if err != nil || string(back) != md {
		t.Fatalf("written scorecard mismatch: %v", err)
	}
}
