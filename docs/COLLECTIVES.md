# Collective Algorithms

`internal/collectives` turns logical `CollectiveOp` requests into executable,
step-level `AlgoPlan` schedules over the physical `TopologyGraph` from
`internal/topology`. Plans are deterministic, JSON-serializable, and
openly inspectable by the discrete-event simulator and the 3D studio.

## Core data model

| Type | Role |
| --- | --- |
| `CollectiveOp` | Logical operation: `Kind`, `Ranks`, `Devices`, `Bytes`, `DType`, `Reduction`, `SourceTargets` |
| `OpKind` | `all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `broadcast`, `reduce`, `collective_permute` |
| `FlowTransfer` | One unicast or multicast flow with source/destination ranks and devices, bytes, slice index, channel, direction, physical `Links`, `Hops`, `LatencyNs`, `Tag` |
| `StepRound` | Synchronized set of `FlowTransfer`s sharing a phase |
| `AlgoPlan` | Full schedule, `RingOrder`, phase list, channels/slices, per-rank sent/received byte totals, `TotalBytes`, `WireBytes`, metadata |

`CollectivePlanner` exposes `Name`, `SupportedKinds`, `Supports`, and
`Plan(op, topo, opts)`. `ResolveContext` validates ranks/devices and builds a
cached `DeviceRouter` over `topology.NewPathFinder`. `FinalizePlan` assigns
round/flow indices, computes per-rank byte totals, and derives phase order.

## Theoretical model

`AlphaBetaModel` captures per-step startup latency `AlphaNs` and representative
link bandwidth `LinkBandwidthGBs`. `ComputeAlphaBetaBounds` returns:

- `LatencyNs = rounds * alpha`
- `SerialNs` = per-round serialized bytes / link bandwidth, summed
- `UpperBoundNs = LatencyNs + SerialNs`
- `LowerBoundNs = 2*ceil(log2(P))*alpha + 2*(P-1)/P * bytes / bandwidth`

`AlgBW = bytes / timeNs` GB/s (because 1 GB/s = 1 byte/ns). `BusBW =
AlgBW * busFactor`, where `busFactor` is the effective bytes moved per logical
buffer byte per rank. `EffectiveBusFactor` reads `BytesPerRankSent / Op.Bytes`
from a concrete plan; `TheoreticalBusFactor`, `AnalyticalRounds`, and
`AnalyticalTimeNs` implement closed-form ring/tree/PAT/NVLS curves.

## 1. Ring family (`ring_order.go`, `ring_allreduce.go`, `ring_collectives.go`, `dual_ring.go`)

`OrderRing` builds a topology-aware Hamiltonian cycle with nearest-neighbor
construction and 2-opt refinement over shortest-path latency (or hops). It
records edge hops/latencies, total cost, maximum hop count, and whether the
order came from the given order or the optimizer.

- **Ring AllReduce** (`ring-allreduce`): `2*(P-1)` rounds split into
  `reduce-scatter` then `all-gather`. Each round moves `bytes/P` from rank `i`
  to its clockwise neighbor. Per-rank traffic is `2*(P-1)/P * bytes`.
- **Ring AllGather / ReduceScatter** (`ring-allgather`, `ring-reducescatter`):
  `P-1` rounds with `(P-1)/P * bytes` sent and received per rank.
- **Dual-ring pipelining** (`dual-ring`): `channels` even and >= 2; even
  channels run clockwise and odd channels counter-clockwise concurrently.
  Each round carries `P * channels` flows of `bytes/(P*channels)`, preserving
  the ring traffic optimum while multiplying per-round concurrency.

## 2. Recursive Halving-Doubling (`halving_doubling.go`, `hd_folding.go`, `hd_collectives.go`)

For power-of-two `P`, Halving-Doubling AllReduce uses `L = log2(P)`
reduce-scatter rounds with geometrically shrinking chunks (`bytes/2`,
`bytes/4`, ...) followed by `L` mirror all-gather rounds, for `2*L` rounds and
`2*(P-1)/P * bytes` per rank.

For arbitrary `P`, `HDVirtualRankCount(P)` pads to `Q = nextPow2(P)` and
`FoldVirtualRank(v, P) = v mod P` maps virtual ranks onto physical containers
(`buildFoldedHDAllReduce`). Self transfers created by folding are skipped;
remaining exchanges stay `2*log2(Q)` deep. Metadata records `folded`,
`folded_ranks`, `virtual_ranks`, and `padding_ranks`.

`HalvingDoublingAllGatherPlanner` and
`HalvingDoublingReduceScatterPlanner` emit single `L`-round binomial passes
with blocks of `1, 2, 4, ...` chunks for AllGather and the descending mirror
for ReduceScatter, each sending `(Q-1)/Q * bytes` per virtual rank.

## 3. Balanced Binary Tree & Double Binary Tree (`binary_tree.go`, `double_binary_tree.go`)

`BuildBalancedBinaryTree` builds a heap-shaped spanning tree over participants
(root at slot 0, parent of slot `i` is `(i-1)/2`) with locality-aware
ordering and physical path resolution for every edge. `routeAvoidingLinks`
computes a deterministic shortest detour that excludes a blocked link set;
fallbacks are recorded in `avoid_fallbacks`.

`DoubleBinaryTreePlanner` (`double-binary-tree`) runs two complementary trees
concurrently: tree A uses locality order, tree B reverses participant order and
routes around tree A's link set. The payload is split into two halves
(`channel 0` and `channel 1`). Bottom-up `tree-reduce` rounds from max depth to
1 are followed by top-down `tree-broadcast` rounds 1..max depth, for `2*height`
rounds. `LinkOverlap`, `tree_link_overlap`, and `link_disjoint` expose physical
link separation; schedules attach each tree edge's routed `Links` so
link-disjoint routing survives into simulation and playback.

## 4. NVLS and hierarchical multi-rack NVLS (`nvls.go`, `hierarchical_nvls.go`)

`SelectNVLSwitch` chooses a reachable NVSwitch (preferring the devices' rack)
for in-network SHARP reduction. `NVLSAllReducePlanner` (`nvls`) schedules:

1. `nvls-reduce`: every GPU sends one full `bytes` copy to the NVSwitch.
2. `nvls-broadcast`: one multicast transfer from the switch to all ranks.

GPU egress drops from `2*(P-1)/P * bytes` (ring) to `1 * bytes` because the
switch reduces in-network. `GroupRanksByRack` partitions participants by
`ChipNode.Rack`. `HierarchicalNVLSAllReducePlanner`
(`hierarchical-nvls`) combines:

1. `hier-local-reduce` and `hier-switch-to-leader` (intra-rack NVLS),
2. `inter-*` leader AllReduce over `Ring` or `Double Binary Tree`
   (`PlanOptions.InterAlgorithm`),
3. `hier-leader-to-switch` and `hier-local-multicast` (intra-rack broadcast).

## 5. NCCL PAT (`pat.go`, `pat_allgather.go`, `pat_reducescatter.go`)

`GeneratePATSteps` emits a binomial Parallel Aggregated Trees schedule for
power-of-two `P`. Each step pairs rank `r` with `r ^ 2^k` and moves `2^k`
chunks of `bytes/P`:

- **AllGather** (`pat-allgather`): `k = 0..L-1`, growing blocks
  `[r & ^(2^k-1), +2^k)`.
- **ReduceScatter** (`pat-reducescatter`): `k = L-1..0`, descending mirror
  blocks `[partner & ^(2^k-1), +2^k)`; a rank only transmits slices it does
  not retain (`PATDoubleBuffer() == false`).
- **AllReduce** (`pat-allreduce`): mirror ReduceScatter followed by AllGather,
  `2*L` rounds.

All PAT passes move `(P-1)/P * bytes` per rank while cutting latency from
`O(P)` to `O(log P)` rounds.

## 6. All-to-All and MoE skew (`alltoall.go`, `hierarchical_alltoall.go`, `moe_demand.go`)

- **Pairwise Shift** (`pairwise-alltoall`): `P-1` shift rounds; position `i`
  sends chunk destined for `(i+shift)%P` to `(i+shift)%P`, covering every
  ordered pair exactly once with `(P-1)/P * bytes` per rank.
- **Hierarchical** (`hierarchical-alltoall`): `intra-gather` delivers each
  rank's non-self chunks to its rack leader, `inter-exchange` swaps aggregated
  bundles between leaders over `R-1` shift rounds (bundle size
  `|Gi| * |Gj| * bytes/P`), and `intra-scatter` distributes received chunks
  locally. Cross-node flow count drops from `O(P^2)` to `O(R^2)`.
- **Demand matrices**: `ZipfDemandMatrix(ranks, totalTokens, exponent)` models
  hot experts with destination weight `1/(j+1)^exponent`;
  `DirichletDemandMatrix(ranks, totalTokens, alpha, seed)` draws deterministic
  per-source row distributions (small `alpha` gives sparse skew). Passing
  `PlanOptions.Demand` and `DemandScale` (bytes per token) to the pairwise
  planner weights each `(src,dst)` shift flow; `plan.Op.Bytes` becomes the
  off-diagonal network payload.

`CollectivePermutePlanner` (`collective-permute`) plans
`CollectiveOp.SourceTargets` as point-to-point pipeline transfers split into
`PlanOptions.PipelineChunks` stages (identity pairs stay local).

## Selection, validation, bandwidth, aggregation, playback

- `HeuristicSelector` (`heuristic.go`) picks NVLS when a domain has NVSwitches
  (hierarchical NVLS across racks), Double Binary Tree for latency-bound small
  messages, PAT for large power-of-two groups, multi-channel dual-ring when
  `Channels >= 2`, Ring otherwise, and hierarchical vs pairwise All-to-All by
  rack count. `AllPlanners`/`PlannerByName` provide the registry.
- `ValidatePlan` / `ValidatePlanDetailed` (`validator.go`) check round order,
  flow IDs, slice bounds, cached totals, per-rank byte conservation, and
  algorithm-specific completion (AllReduce one-copy minimum, AllGather /
  ReduceScatter / AllToAll ideal traffic, permutation pair delivery).
- `ComputeBandwidth` (`bandwidth.go`) reports `AlgBWGBs`, `BusBWGBs`,
  `EffectiveBusFactor`, theoretical curve time/bandwidth, and link utilization.
- `AggregatePlanLinks` (`aggregation.go`) sums bytes per physical link,
  tracks active rounds and peak-round load, builds the hop-count histogram,
  and flags hot spots above `DefaultHotSpotRatio` of mean link bytes.
- `BuildPlaybackDocument` / `MarshalPlaybackJSON` / `SavePlaybackJSON`
  (`serialize.go`) expand multicast flows into per-destination packets with
  node sequences, physical links, hop counts, and monotonic round start/end
  timestamps for the 3D animation studio.
