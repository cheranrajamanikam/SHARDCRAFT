# SHARDCRAFT Topology Engine

`internal/topology` models five physical interconnect families used by 2026
AI clusters, analyzes their bandwidth/diameter properties, maps logical
`ir.DeviceMesh` ranks onto physical devices, routes flows with topology-aware
hashing, and simulates live link/switch failures. Every topology is a
`TopologyGraph` that serializes deterministically to YAML/JSON and to a 3D
scene payload consumed by the Three.js studio.

## Graph model

| Type | Purpose | Key fields |
| --- | --- | --- |
| `TopologyGraph` | Complete physical interconnect | `Name`, `Kind`, `Devices []*ChipNode`, `Switches []*SwitchNode`, `Links []*PhysicalLink`, `Metadata map[string]any` |
| `ChipNode` | Accelerator | `ID`, `Profile`, resolved `Spec ChipSpec`, `Index`, `Rack`, `Tray`, `Domain`, `Rail`, `Grid [3]int`, `Coord Vec3`, `Labels` |
| `SwitchNode` | NVSwitch / ICI router / Dragonfly router / spine / aggregation / ToR | `ID`, `Kind`, `Rack`, `Tray`, `Domain`, `Rail`, `Pod`, `BandwidthGBs`, `LatencyNs`, `Ports`, `Coord`, `Down` |
| `PhysicalLink` | Undirected (default) or directed fabric edge | `ID`, `Src`, `Dst`, `Kind`, `BandwidthGBs`, `LatencyNs`, `Rail`, `Directed`, `Down`, `Labels` |
| `ChipSpec` | Hardware profile record | HBM size/type/bandwidth, BF16/FP8/FP4/FP32 TFLOPS, TDP, link kind/bandwidth/latency/count, domain size |

Topology kinds: `nvl72`, `nvl72-multi-rack`, `ironwood-3d-torus`, `torus-2d`,
`dragonfly`, `fat-tree`, `custom`. Link kinds: `nvlink`, `ici`, `ethernet`,
`optical`, `dragonfly-mesh`. Graph helpers include `Device`, `Switch`, `Link`,
`AddDevice`, `AddSwitch`, `AddLink`, `IncidentLinks`, `Degree`, `ActiveLinks`,
`Clone`, `Summary`, and typed metadata getters (`MetadataString/Int/Float/
Strings/Ints`).

## 2026 hardware profiles

| Profile | Vendor / architecture | HBM | HBM BW (GB/s) | BF16 TFLOP/s | FP8 | FP4 | TDP (W) | Fabric link | Bidir link BW | Link latency | Domain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `GB300` | NVIDIA Blackwell Ultra (2026) | 288 GB HBM3E | 8000 | 2250 | 4500 | 9000 | 1400 | NVLink 6 | 130000 / 72 = 1805.56 GB/s per GPU | 450 ns | 72 GPUs |
| `B200` | NVIDIA Blackwell (2025) | 192 GB HBM3E | 8000 | 2250 | 4500 | 9000 | 1000 | NVLink 5 | 1800 GB/s | 550 ns | 8 GPUs |
| `H100` | NVIDIA Hopper (2022) | 80 GB HBM3 | 3350 | 989 | 1979 | -- | 700 | NVLink 4 | 900 GB/s | 750 ns | 8 GPUs |
| `Ironwood` | Google TPU v7 (2026) | 192 GB HBM3E | 7370 | 2300 | 4600 | 9200 | 850 | ICI | 1200 GB/s | 1500 ns | 64 chips |
| `Trillium` | Google TPU v6e (2024) | 32 GB HBM2E | 1600 | 918 | 1836 | -- | 450 | ICI | 800 GB/s | 1800 ns | 64 chips |

`ProfileByName` accepts case-insensitive aliases (`gb300`, `blackwell-ultra`,
`tpu7`, `tpu6e`, `hopper`, ...). `HardwareProfiles()` returns all five in
deterministic order. Additional device specs: GB300 has 18 NVLink ports and
8 TB/s HBM; Ironwood has 6 ICI links per chip (1200 / 6 = 200 GB/s each).

## NVL72 (GB300 rack)

`BuildNVL72()` builds one NVL72 rack:

- 72 GPUs (`gpu-00`..`gpu-71`, `ProfileGB300`) across 18 trays of 4 GPUs.
- 18 NVSwitches (`nvswitch-00`..`nvswitch-17`), 2 per tray.
- 1,296 links (`nvlink-<gpu>-sw<switch>`): every GPU connects to all 18
  switches (72 x 18 = 1,296), each 130000/72 = 1805.56 GB/s, 450 ns.
- Metadata: `aggregate_nvlink_gbs=130000`, `gpus=72`, `trays=18`,
  `nvswitches=18`, `domain_size=72`, `racks=1`, `profile=GB300`,
  `topology=nvl72`.
- `NVL72LinkBandwidthGBs()`, `NVL72LinkCount()`, `NVL72PerGPUGBs()` expose the
  accounting. Each GPU has 18 equal-cost single-hop paths to every other GPU,
  so per-GPU injection bandwidth is 18 x 1805.56 = 32,500 GB/s and aggregate
  fabric capacity is 130,000 GB/s.

### Switch-domain multicast table

`BuildNVL72MulticastTable(g)` returns 21 groups:

| Group | Kind | Members | Bandwidth |
| --- | --- | --- | --- |
| `mcast-all` | `domain` | all 72 GPUs | 130000 GB/s |
| `mcast-half-0`, `mcast-half-1` | `half` | 36 GPUs each | 65000 GB/s |
| `mcast-tray-00`..`mcast-tray-17` | `tray` | 4 GPUs each | 4 x per-GPU NVLink |

Every GPU belongs to exactly three groups: one domain, one half, one tray.
`MulticastTable` exposes `AddGroup`, `Group`, `MustGroup`, `GroupIDs`,
`GroupsForDevice`, `MembersExcept`, `GroupsIntersecting`, and `Validate`.
Group membership is validated against the topology when a graph is supplied.

### Multi-rack NVL72 scale-out rail bridge

`BuildNVL72MultiRack(racks)` extends the rack with an InfiniBand XDR
scale-out fabric:

| Constant | Value |
| --- | --- |
| `ScaleOutRails` | 8 |
| `InfiniBandXDRBandwidthGBs` | 100 GB/s per rail link |
| `InfiniBandXDRLatencyNs` | 900 ns |
| `ScaleOutSpineBandwidthGBs` | 900 GB/s per spine switch |
| `NVL72GPUsPerRail` | 9 (72 / 8) |

Per rack: 72 GPUs, 18 NVSwitches, 8 rail leaf switches plus a global set of 8
spine switches. GPU `i` attaches to rail `i % 8` (9 GPUs per rail); each leaf
links to its rail's global spine. IDs are rack-prefixed: `rack<r>-gpu-<nn>`,
`rack<r>-nvswitch-<nn>`, `rack<r>-ib-leaf-<rail>`, `ib-spine-<rail>`.
Same-rail GPUs in different racks traverse GPU -> leaf -> spine -> leaf -> GPU
(4 hops). Metadata records `racks`, `rails`, `gpus`, `topology`.

## Google TPU Ironwood 3D torus

`BuildIronwood3DTorus(x, y, z)` (non-positive dimensions default to 4;
`BuildIronwood64` = 4x4x4, `BuildIronwood128` = 4x4x8):

- `tpu-%03d` device IDs, linear index with **X fastest**, then Y, then Z
  (`index = x + dimX*(y + dimY*z)`), `Grid = [3]int{x, y, z}`.
- Each chip has 6 links: one forward and one backward neighbour on each axis.
  Wrap-around links close each ring; links are labelled `axis`, `wrap`, and
  `topology`. 192 links for 4x4x4, 384 links for 4x4x8.
- Each link is 1200 / 6 = 200 GB/s and 1500 ns (`IronwoodICILinkBandwidthGBs`).
- Coordinates are centered with 2.2 spacing; `Tray = z`.
- Metadata: `dims: [x,y,z]`, `dims_x/dims_y/dims_z`, `chips`, `ici_bidir_gbs`,
  `ici_link_gbs`, `links_per_chip=6`, `profile=Ironwood`, `topology=3d-torus`.

### Dimension-order wrap routing

`TorusRouter` and `TorusRouteOnGraph(g, src, dst)` route X, then Y, then Z:

1. Per axis, compute signed delta `dst - src`; if `|delta| > dim/2` wrap the
   other way (`dim - |delta|` hops, on the wrap link). Ties (`dim` even,
   `|delta| == dim/2`) choose the positive direction.
2. Links are looked up between the current node and the next coordinate; the
   active link with the smallest ID is chosen, and a missing/down link yields
   an error (deterministic failover is tested via re-routing APIs).

`TorusRouter` also provides `Normalize`, `IndexOf`, `CoordOf`, `NumNodes`,
`PerAxisHops`, `HopDistance`, `Route`, `RouteIndices`, `WrapCount`, and
`RouteString`. `TorusRouteOnGraph` returns a `Path` carrying nodes, link IDs,
hops, latency, bandwidth (minimum link bandwidth) and a fingerprint.
On a 4x4x4 torus the diameter is 6 hops (3+3), with 9,000 ns worst-case
latency; on 4x4x8 it is 2+2+4 = 8 hops. A symmetric axis cut crosses
32 links (16 forward + 16 wrap) for 6,400 GB/s bisection bandwidth. The
`AnalyzeTopology` bisection heuristic reports the largest of several candidate
partitions (dimension split, sorted coordinate, domain/rack order, BFS order).

## Configurable 2D torus

`Torus2DConfig` / `DefaultTorus2DConfig(x, y)` configure a 2D torus slice
using the Trillium profile: per-link bandwidth is `800 / 4 = 200 GB/s` and
latency 1,800 ns. `Torus2DDeviceID(i)` = `tpu2d-%03d`, X fastest, metadata
`dims: [x,y]`, `dims_x`, `dims_y`, `chips`, `profile`, `topology=2d-torus`.

`Torus2DRouter` performs the same X-then-Y dimension-order routing with wrap
ties choosing the positive direction; `WrapCount` counts wrapping steps.
`BuildTorus2D(x, y)` (zero dimensions default to 8x8) and `BuildTorus64()`
(8x8, `Name: "Torus-64"`, 64 devices, 128 links, 2D diameter 8 hops).

## Dragonfly

`DragonflyConfig` defaults: 4 groups x 4 routers per group x 4 hosts per
router = 64 hosts, 16 routers, 112 links:

| Link role | Count | Bandwidth | Latency |
| --- | --- | --- | --- |
| `host` (host <-> router) | 64 | 200 GB/s | 400 ns |
| `local` (router clique inside a group) | 24 (4 groups x C(4,2)) | 400 GB/s | 500 ns |
| `global` (optical, group g <-> group g' at same router index) | 24 (C(4,2) x 4) | 400 GB/s | 1800 ns |

IDs: `df-dev-<group>-<router>-<host>`, `df-rtr-<group>-<router>`,
`df-global-g<a>-g<b>-r<idx>`. Routers use kind `dragonfly-router` with
`Ports = H + (R-1) + (G-1)`. Metadata records `groups`,
`routers_per_group`, `hosts_per_router`, `hosts`, `routers`, `local_links`,
`global_links`, bandwidths, profile, topology. `DragonflyGroupOf` and
`DragonflyGroupHosts` map nodes to groups.

### Routing policies

`NewDragonflyRouteEngine(g)` derives G/R/H from the graph.

- **Minimal** (`DragonflyPolicyMinimal`, default): if source and destination
  share a group, use at most one local hop up to the destination router. If
  they differ, pick the destination's router index `rD` in the source group
  (adds one local hop when `rSrc != rD`), then one optical global hop
  `(gS, rD) -> (gD, rD)`, then one host hop. So inter-group minimal paths use
  exactly **1 global hop** and at most 1 local hop.
- **Valiant** (`DragonflyPolicyValiant`): inter-group traffic is load-balanced
  across groups by hashing the flow key to an intermediate group
  `IntermediateGroup(gS, gD, flowKey)` (deterministic, never `gS` or `gD`).
  Path: source host -> router `(gS, rS)` -> router `(gM, rS)` -> (local hop if
  `rS != rD` to `(gM, rD)`) -> router `(gD, rD)` -> destination host. That is
  **2 global hops** and at most 1 extra local hop. Same-group traffic and
  graphs with fewer than 3 groups fall back to minimal routing.

`Route(src, dst, policy, flowKey)`, `MinimalRoute`, `ValiantRoute`,
`RouterID`, `HostLocation`, and `SortedGroups` are exposed, along with
`DragonflyPathGlobalHops` / `DragonflyPathLocalHops` helpers.

## Multi-rail Fat-Tree

`FatTreeConfig` defaults: `Ports=4`, `Rails=1`, 100 GB/s links, 1,000 ns
latency. Derived values: `Pods = Ports`, `ToRsPerPod = Ports/2`,
`AggsPerPod = Ports/2`, `Spines = Ports/2`, `HostsPerToR = Ports/2`.

- `DefaultFatTreeConfig()` -> classic non-blocking 4-ary fat-tree: 16 hosts,
  4 pods, 8 ToRs, 8 aggregation switches, 2 spines, 48 links.
- `BuildFatTree64()` -> 2 rails, 4 pods, 2 ToRs/pod, 2 aggs/pod, 2 spines per
  rail, 8 hosts per ToR: 64 hosts, 36 switches (8 spines + 16 aggs + 16 ToRs),
  192 links.

Tiers and IDs: `spine-r<rail>-<i>`, `agg-r<rail>-p<pod>-<i>`,
`tor-r<rail>-p<pod>-<i>`, `host-<nn>`; links carry labels `tier` (`host`,
`tor-agg`, `agg-spine`), `rail`, and `pod`.

**Oversubscription:** per ToR, host-facing bandwidth is
`HostsPerToR * linkBW` and uplink bandwidth is `AggsPerPod * linkBW`, so
`TheoryOversubscription = HostsPerToR / AggsPerPod`. `FatTreeOversubscriptionReport`
computes `HostBandwidthGBs`, `FabricBandwidthGBs` (uplinks), `SpineBandwidthGBs`,
aggregate `Ratio = Host / Fabric`, `SpineRatio = Fabric / Spine`,
`PerToRRatio`, `PerRailRatio`, `MinRatio`/`MaxRatio`, and `NonBlocking`
(true when every ratio is 1). For FatTree-64 the ratio is 8 hosts / 2 uplinks
= 4:1 (SpineRatio 1:1); the default tree is 1:1.

**Rail-aligned ECMP:** `FatTreeRailForFlow(flowKey, rails)` hashes the flow
key (FNV-1a through `HashFlowKey`) to a rail; `RouteFatTreeFlow(g, src, dst,
flowKey)` restricts routing to that rail's subgraph (`FatTreeRailSubgraph`
returns the isolated 3-tier plane: 64 devices, 18 switches, 96 links for
FatTree-64), enumerates equal-cost paths (`CandidatePaths`), and picks one
deterministically via `SelectECMPPath`. Cross-pod flows on FatTree-64 have 8
candidate paths per rail (2 aggs x 2 spines x 2 aggs); intra-ToR flows have 1.
`FatTreePathRail` verifies a path stays on a single rail, and
`FatTreeLinkUtilization` counts active links per tier.

## Placement and locality optimization

`MapMeshRanks(g, mesh)` maps logical `ir.DeviceMesh` ranks to physical
devices. Coordinate encoding is row-major with the **last axis fastest**:
`MeshAxisStrides`, `MeshCoordForRank`, `MeshRankForCoord`, `MeshNeighborPairs`.
Strategies:

| Strategy | Order |
| --- | --- |
| `linear` | declaration order; rank i -> Devices[i] |
| `domain-grouped` | sorted by Domain, Rack, then ID |
| `locality` | output of `OptimizeLocality` |

A `PlacementPlan` holds rank placements (`Rank`, `DeviceID`, `Coords`,
`Rack`, `Domain`, `Tray`, `DeviceIndex`), `ByRank`, `UnusedDevices`, axis names
and sizes. Accessors: `DevicePlacement`, `RankOfDevice`,
`DeviceIDsInRankOrder`, `ValidatePlacementPlan`.

`LocalityOptions` defaults: `CrossRackPenalty = 4.0` per cross-rack/domain mesh
edge, `MaxPasses = 32` hill-climbing passes. `EvaluateLocality(g, mesh, plan,
opts)` scores a plan using `PathFinder` hop distances for each mesh adjacency
edge: `Score = TotalHops + CrossRackPenalty * CrossRackEdges + weighted axis
hops` (optional `AxisWeights`). `OptimizeLocality` seeds from domain-grouped
and greedy-nearest heuristics, then runs deterministic pairwise-swap hill
climbing. `LocalityScoreForStrategy` wraps `MapMeshRanksWithStrategy` /
`OptimizeLocality` with evaluation.

## Link degradation, switch failures, and rerouting

Graph-level API (ignored by routing when down):

- `SetLinkDown`, `FailLink`, `RestoreLink`
- `DegradeLink(g, id, bw)` reduces bandwidth while recording
  `original_bandwidth_gbs` in link labels (must be finite, positive, and not
  above original); `RestoreLinkBandwidth` clears it
- `SetSwitchDown`, `FailSwitch`, `RestoreSwitch`
- `RestoreAllFailures(g)` restores links, bandwidths, and switches
- `ReroutePath(g, src, dst, metric)` finds a shortest path avoiding failures

`FailureEngine` tracks flows (`FlowSpec{ID, Src, Dst, FlowKey, MaxPaths}`):

- `AddFlow` validates ID/endpoints (defaults `MaxPaths = 8` when hashed)
- `ComputeAll()` recomputes every flow, records each flow's first successful
  route as its `Baseline`, counts `Rerouted` when the path fingerprint changes
  or an unreachable flow becomes reachable, and returns a `RouteReport`
  (`TotalFlows`, `Routed`, `Rerouted`, `Unreachable`, sorted `Changed`).
- `FailLink`, `DegradeLink`, `FailSwitch`, `Restore` mutate the graph and
  recompute; `State(id)` / `States()` expose `FlowState` (`Path`, `Baseline`,
  `Routed`, `Unreachable`, `Rerouted`, `RerouteCount`).

## Serialization and scene export

- `LoadTopologyYAML` / `LoadTopologyYAMLFile` parse custom YAML, normalize it
  with `FinalizeTopology`, and validate. Defaults: name `custom-topology`, kind
  `custom`, device `Index` assigned 0..N-1 when all zero (otherwise missing
  zeros get unique indices), device `Name = ID`, switch kind `switch`, link
  kind `ethernet`, link bandwidth 100 GB/s, latency 500 ns, generated link ID
  `link-<src>--<dst>` (with numeric suffix on collision; explicit IDs anywhere
  in the list are reserved first), and profile alias resolution into full
  `ChipSpec` values.
- `ValidateTopology` rejects nil graphs, empty names, zero devices, nil nodes,
  empty/duplicate node or link IDs, device/switch ID clashes, missing or
  unknown profiles, empty switch kinds, non-finite coordinates (NaN/Inf),
  empty link endpoints, self-links, unknown link endpoints, empty link kind,
  non-positive/non-finite bandwidth, and negative/non-finite latency.
- `MarshalTopologyYAML`, `SaveTopologyYAML`, `LoadTopologyJSON`,
  `ExportTopologyJSON(g, indent)` produce deterministic output (encoding/json
  sorts map keys for metadata and labels; exports end with a newline).
- `NewSceneExport(g)` / `ExportSceneJSON(g, indent)` / `WriteSceneJSON(path, g)`
  return a `SceneExport{Name, Kind, Topology, Layout, Metrics}`: the graph,
  `LayoutFor(g)` 3D node positions (devices + switches), and
  `AnalyzeTopology(g)` metrics (`total_devices`, `total_switches`,
  `total_links`, `connected`, `component_count`, `diameter_hops`,
  `average_hops`, `average_latency_ns`, `bisection_bandwidth_gbs`, degrees,
  and the `Bisection` cut details) for the frontend Three.js viewer.

## Built-in presets

`BuildPreset(name)` accepts canonical names and aliases (case-insensitive,
`_` and spaces normalized to `-`); `MustPreset` panics on unknown names.
`PresetNames()` (canonical order), `Presets()`, `PresetInfoByName(name)`, and
`SortedPresetNames()` expose the registry.

| Preset | Kind | Devices | Switches | Links | Profile | Description |
| --- | --- | --- | --- | --- | --- | --- |
| `NVL72` | `nvl72` | 72 | 18 | 1296 | GB300 | Single-rack 72-GPU NVLink 6 domain, 130 TB/s |
| `Ironwood-64` | `ironwood-3d-torus` | 64 | 0 | 192 | Ironwood | 4x4x4 3D torus, 1.2 TB/s bidir ICI per chip |
| `Ironwood-128` | `ironwood-3d-torus` | 128 | 0 | 384 | Ironwood | 4x4x8 3D torus |
| `Torus-64` | `torus-2d` | 64 | 0 | 128 | Trillium | 8x8 2D torus with wrap-around ICI |
| `Dragonfly-64` | `dragonfly` | 64 | 16 | 112 | B200 | 4 groups x 4 routers, all-to-all local + optical global |
| `FatTree-64` | `fat-tree` | 64 | 36 | 192 | B200 | 2-rail fat-tree, 4:1 oversubscription |

All presets validate, are connected, have positive link bandwidth and
non-negative latency, produce deterministic exports across builds, and have
symmetric hop distances and valid 3D layouts.

## Routing quick reference

| API | Description |
| --- | --- |
| `NewPathFinder(g, metric)` | Dijkstra over active links/nodes; metrics `latency` (default), `hops`, `bandwidth` |
| `ShortestPath`, `ShortestPathMetric` | Single shortest path with deterministic tie-breaking |
| `KShortestPaths(src, dst, k, metric)` | Yen's loopless k-shortest paths |
| `ECMPPaths`, `ECMPPathsMetric` | Equal-cost candidate set (up to `maxPaths`) |
| `HashFlowKey(flowKey)` / `SelectECMPPath(paths, key)` | FNV-1a deterministic flow-to-path selection |
| `DistanceMap`, `HopDistanceMap` | Single-source distances to all reachable nodes |
| `Reachable`, `ConnectedComponents`, `IsConnected` | Connectivity helpers |
| `AnalyzeTopology`, `BisectionBandwidth`, `Diameter` | Bisection cut, diameter, average hops/latency, degree stats |
