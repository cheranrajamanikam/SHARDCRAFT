# Discrete-Event Simulation, Overlap Scheduling & Perfetto Export

SHARDCRAFT ships a deterministic, CGO-free discrete-event collective network
simulator (`internal/sim`) and a Roofline-aware dual-stream scheduler
(`internal/scheduler`). Together they turn a parsed SHARDCRAFT module or
workload into a step-time breakdown, critical-path report, what-if sweep,
Markdown scorecard, and Chrome-Trace / Perfetto JSON trace.

## Simulation Architecture

```
source (MLIR / YAML / JSON)
        │
        ▼
   parser.ParseModule / ParseWorkload*        parse
        │
        ▼
   shardy.AutoPartition + SynthesizeCollectives   shard
        │
        ▼
   collectives.Planner (ring, HD, NVLS, PAT, ...) route
        │
        ▼
   sim.Simulator.RunPlan (discrete-event clock)   simulate
        │
        ▼
   scheduler.ScheduleDAG + overlap + pipeline      schedule
        │
        ├──▶ Perfetto JSON trace (events + counters)
        ├──▶ Markdown scorecard / critical path / sweep
        └──▶ SimulationDiff (Before vs After)
```

### Discrete-Event Clock

`SimClock` is a min-heap priority queue keyed by `(TimeNs, Seq)` with a
monotonic sequence tie-break, making event ordering deterministic even when
timestamps collide. Events are scheduled at absolute nanosecond timestamps;
`Processed` counts every popped event. A run resets the clock, re-registers
the round-start handler, and snapshots/restores the base fault modifiers so
repeat runs with the same seed replay byte-for-byte identically.

### Links, Switches & Flow Timing

- **LinkEngine** models every physical link as a finite-bandwidth resource
  (`BandwidthGBs`) plus propagation latency (`LatencyNs`). Reservations split
  flow bytes into load segments; serialization time is
  `bytes / (bandwidthGBs * 1e9) * 1e9 ns`. Propagation latency is added per
  hop, so a multi-hop path accumulates each hop's latency.
- **Fair-share contention** (`FairShare` / flow overlays) throttles concurrent
  flows sharing a link according to active reservation overlap. `SetThrottle`
  and link-down faults affect future reservations; existing load segments
  remain on that link.
- **SwitchEngine** models ingress/egress ports with bounded `BufferBytes` and
  ECMP rail hashing (FNV-1a over seed + switch ID + `|` + flow key, modulo
  rails). Ports report utilization, backlog, `Congested` when usage exceeds
  the buffer, and `Dropped` when a single enqueue exceeds `BufferBytes`.
  `DeterministicKeys` produces stable flow keys for collision tests.
- **Propagation / barrier** (`propagation.go`) walks each collective plan's
  flow rounds, resolves links through the topology graph, and records
  `FlowTiming` (round, source/destination rank, bytes, start/end ns), per-rank
  finish times, and barrier synchronization time (`AlphaNs` per round). The
  barrier event schedules the next round after `FlowEndNs + AlphaNs`.

### Telemetry & Packet Frames

`BuildTelemetry(sim, bucketNs)` aggregates link load into per-link time
series with utilization, congestion spikes, and peak throughput, exposed via
`TelemetrySummary`. `SamplePacketFrames(plan, topo, result, FrameSamplerConfig)`
samples deterministic 3D packet frames synchronized to simulation timestamps
for the studio's animated packet view.

### Deterministic RNG & Chaos Injection

`RNG` is a seeded splitmix64/xorshift-style generator used for jitter, skew,
and fault timing. `ChaosInjector` applies `FaultSpec`s (`link-throttle`,
`link-down`, `switch-kill`, `slow-rank`, `jitter`, `thermal-throttle`,
`hot-expert`) as simulator hooks and flow modifiers. Presets include
`thermal-throttle`, `moe-hot-expert`, `straggler`, and `link-failure` via
`ApplyChaosPreset(name, topo, ranks, seed)`.

`PropagateBarrierBubbles(result, chaos)` measures downstream rank stalls per
round, identifies the `CriticalRank` (largest cumulative bubble), and marks
cascading bubbles when a stalled rank or cause persists across consecutive
rounds.

### Unified Pipeline Facade

`RunPipeline(PipelineInput)` chains parse → shard → route → simulate →
schedule in one call:

```go
res, err := sim.RunPipeline(sim.PipelineInput{
    Source:       mlirOrYAML,
    TopologyName: "NVL72",
    AutoShard:    true,
    CollectiveAlgorithm: "ring-allreduce", // optional override
    ChaosPreset:  "straggler",             // optional
    Seed:         42,
    Pipeline:     &scheduler.PipelineConfig{Stages: 4, Microbatches: 8, FwdMs: 1, BwdMs: 1},
})
```

The result bundles the graph, partition, synthesis plan, routed collectives,
per-collective simulation results, telemetry, barrier report, DAG schedule,
overlap report, pipeline schedule, step metrics, critical path, Perfetto JSON,
Markdown scorecard, and compact `SimulationSummary`. `DiffSimulations` /
`DiffSummaries` compare a naive baseline against an auto-sharded run and
classify each metric as improved, regressed, or unchanged.

## Roofline Scheduler

`internal/scheduler` estimates op duration from hardware limits:

- `HardwareSpec` carries peak dense TFLOPS (BF16/FP8), HBM bandwidth (GB/s),
  HBM capacity, NVLink/scale-out bandwidth, and launch overhead.
  `HardwareFromProfile` maps topology chip profiles to specs.
- `RooflineGraph(g, hw)` computes each op's FLOPs and bytes, then:
  `computeMs = flops / (peakTFLOPS * 1e12) * 1e3`,
  `memoryMs = bytes / (hbmGBs * 1e9) * 1e3`,
  `opMs = max(computeMs, memoryMs) + launchOverheadMs`.
  Compute-bound ops report arithmetic intensity; memory-bound ops report HBM
  pressure.

### Dual-Stream DAG Scheduling & Overlap

`ScheduleDAG(g, hw, comm, opts)` places compute ops on a compute stream and
collective activities on an async collective stream, honoring data
dependencies. `AllowAsyncOverlap` overlaps eligible collectives:

- **AllGather prefetch** overlaps when the collective kind is `all_gather`
  (or the name contains `allgather`/`prefetch`) before its consumer.
- **ReduceScatter backward overlap** overlaps `reduce_scatter` collectives
  whose `AfterOp` (or name) identifies a backward/gradient operation
  (`backward`, `grad`, `dgrad`, `wgrad`).

`ApplyAsyncOverlap(dag, g, opts)` returns an `OverlapReport` with prefetched
and backward-overlapped counts, baseline exposed communication, optimized
exposed communication, saved time, and overlap time.

### Pipeline Parallelism & Step Metrics

`BuildPipelineSchedule(PipelineConfig{Stages, Microbatches, FwdMs, BwdMs, Mode})`
builds 1F1B and DualPipe schedules. Forward stage `s` waits for forward stage
`s-1` of the same microbatch; backward stage `s` waits for backward stage
`s+1`. DualPipe overlaps a bounded fraction of communication with forward
work. The builder reports per-stage/microbatch intervals, makespan,
`BubblePct`, and `PeakActiveStages`.

`ComputeStepMetrics(hw, g, dag, pipe)` computes compute time, exposed
communication, overlap percentage, pipeline bubble percentage, MFU, and HFU:

- `MFU = min(1, effectiveTFLOPS / peakTFLOPS)`
- `HFU = min(1, effectiveHBMBW / peakHBMGBs)`
- With a pipeline schedule, per-op FLOPs/HBM bytes scale by
  `max(Microbatches, 1)`, pipeline communication is added, and makespan uses
  the pipeline makespan when larger than the DAG makespan.

### Critical Path, What-If Sweeps & Scorecard

- `AnalyzeCriticalPath(dag, g)` walks the scheduled dependency graph to
  compute earliest start, slack, and the critical path, returning the top five
  bottlenecks with critical flags and durations. `FormatCriticalPath` renders
  a compact summary.
- `RunWhatIfSweep(g, hw, baseDAG, baseMetrics, scenarios)` re-evaluates
  candidate meshes, collective algorithms, and communication factors. Each
  `WhatIfScenario` reports estimated step time, delta, MFU, and summary;
  `RankWhatIfScenarios` sorts ascending by step time.
- `GenerateMarkdownScorecard(ScorecardInput)` produces a Markdown report with
  step performance (MFU/HFU), Roofline table, top five bottlenecks, what-if
  sweep, and simulation notes. `WriteScorecard` writes it to disk.

## Perfetto / Chrome-Trace Export

`TraceFromGraphAndSchedule(g, dag, ranks)` creates a Chrome-Trace JSON object
with `displayTimeUnit: "us"` and one `X` (complete) event per scheduled op per
rank:

- `pid` identifies the rank (1..N), `tid` 0 is compute and 1 is collective
  (or higher lanes for pipeline stages, starting at tid 10).
- Events carry `name`, `cat`, `ph`, `ts`, `dur`, and `args` (op kind, rank,
  stream, dependencies).

`ExportPipelinePerfetto(pipe, ranks, trace)` adds pipeline stage lanes with
`fwd`/`bwd`/`comm` events aligned to the pipeline schedule. Counter tracks are
added with `StandardCounterSeries(rank, linkUtil, hbmGB, activeCollectives)`
and `AddCounterTracks(trace, series)`, emitting `C` events with `unit` and
`value` args for **Link Util %**, **HBM GB**, and **Active Collectives**.
`CounterSummary` renders a compact counter digest.

`trace.Marshal()` emits indented JSON; `ParsePerfettoTrace(data)` validates
and decodes it back into `PerfettoTrace` for round-trip verification and
studio playback.

## Reproducing Verification

```bash
go test -race ./internal/sim/... ./internal/scheduler/...
```

The suites cover discrete-event clock ordering, fair-share contention, ECMP
collisions, deterministic replay, chaos and cascading barrier bubbles, race
safety across all five topology presets and six collective algorithms,
Roofline and overlap accuracy, 1F1B/DualPipe bubbles and MFU, critical-path
and what-if sweeps, Perfetto schema/round-trip, and full-pipeline naive vs
auto-sharded comparisons.
