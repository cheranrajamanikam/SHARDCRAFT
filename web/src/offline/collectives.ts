import type {
  CollectiveAlgorithm,
  CollectiveKind,
  CollectiveOp,
  CollectiveStatus,
  DeviceMesh,
  GanttData,
  GanttTask,
  LinkTelemetry,
  PacketFrame,
  PacketPath,
  PacketPlayback,
  ParetoRun,
  SimulationResult,
  TopologySpec,
  UtilizationPoint,
  WorkloadPreset,
} from '../types';
import { topologyChipName } from './topologies';

export const PROTOCOL_COLORS: Record<CollectiveKind, string> = {
  AllReduce: '#A855F7',
  AllGather: '#38BDF8',
  ReduceScatter: '#38BDF8',
  AllToAll: '#F59E0B',
  CollectivePermute: '#FF2E74',
};

export interface AlgorithmMeta {
  label: string;
  short: string;
  color: string;
  description: string;
  kinds: CollectiveKind[];
}

export const ALGORITHM_META: Record<CollectiveAlgorithm, AlgorithmMeta> = {
  auto: {
    label: 'Auto Heuristic',
    short: 'AUTO',
    color: '#B4F558',
    description: 'Cost-model selector picks the best algorithm per collective and fabric.',
    kinds: ['AllReduce', 'AllGather', 'ReduceScatter', 'AllToAll', 'CollectivePermute'],
  },
  ring: {
    label: 'Ring AllReduce',
    short: 'RING',
    color: '#38BDF8',
    description: 'Bandwidth-optimal 2(P-1)/P pipelined ring across all ranks.',
    kinds: ['AllReduce', 'AllGather', 'ReduceScatter'],
  },
  'halving-doubling': {
    label: 'Halving-Doubling',
    short: 'HD',
    color: '#A855F7',
    description: 'Recursive Rabenseifner halving-doubling, latency-optimal for small tensors.',
    kinds: ['AllReduce'],
  },
  'double-binary-tree': {
    label: 'Double Binary Tree',
    short: 'DBT',
    color: '#F59E0B',
    description: 'Dual binomial trees hiding leaf stalls and saturating full link bandwidth.',
    kinds: ['AllReduce'],
  },
  nvls: {
    label: 'NVLS Multicast',
    short: 'NVLS',
    color: '#B4F558',
    description: 'In-switch NVLink SHARP reduction and multicast inside the NVSwitch domain.',
    kinds: ['AllReduce', 'AllGather', 'ReduceScatter'],
  },
  pat: {
    label: 'PAT AllReduce',
    short: 'PAT',
    color: '#FF2E74',
    description: 'NCCL Parallel Aggregated Trees: logarithmic Bruck-style aggregation for scale.',
    kinds: ['AllReduce', 'AllGather', 'ReduceScatter', 'CollectivePermute'],
  },
  'pairwise-alltoall': {
    label: 'Pairwise All-to-All',
    short: 'A2A',
    color: '#F59E0B',
    description: 'Direct pairwise token exchange optimized for NVLink expert-parallel groups.',
    kinds: ['AllToAll'],
  },
  'hierarchical-alltoall': {
    label: 'Hierarchical All-to-All',
    short: 'H-A2A',
    color: '#FF2E74',
    description: 'Two-level intra-group then inter-group exchange for Dragonfly and Fat-Tree.',
    kinds: ['AllToAll'],
  },
};

export const ALL_ALGORITHMS: CollectiveAlgorithm[] = [
  'auto',
  'ring',
  'halving-doubling',
  'double-binary-tree',
  'nvls',
  'pat',
  'pairwise-alltoall',
  'hierarchical-alltoall',
];

const ALGO_ALIASES: Record<string, CollectiveAlgorithm> = {
  auto: 'auto',
  heuristic: 'auto',
  ring: 'ring',
  'ring-allreduce': 'ring',
  'ring-all-reduce': 'ring',
  'ring-ar': 'ring',
  'halving-doubling': 'halving-doubling',
  hd: 'halving-doubling',
  'halving-doubling-ar': 'halving-doubling',
  'double-binary-tree': 'double-binary-tree',
  'double-tree': 'double-binary-tree',
  dbt: 'double-binary-tree',
  tree: 'double-binary-tree',
  nvls: 'nvls',
  sharp: 'nvls',
  'nvlink-sharp': 'nvls',
  pat: 'pat',
  'pat-allreduce': 'pat',
  'pat-all-reduce': 'pat',
  'pat-ar': 'pat',
  'pairwise-alltoall': 'pairwise-alltoall',
  'pairwise-all-to-all': 'pairwise-alltoall',
  'alltoall': 'pairwise-alltoall',
  'hierarchical-alltoall': 'hierarchical-alltoall',
  'hierarchical-all-to-all': 'hierarchical-alltoall',
  'hier-alltoall': 'hierarchical-alltoall',
};

export function normalizeAlgorithm(input: string | undefined | null): CollectiveAlgorithm {
  const key = (input ?? 'auto').trim().toLowerCase().replace(/[\s_]+/g, '-');
  return ALGO_ALIASES[key] ?? 'auto';
}

export function algorithmSupports(algo: CollectiveAlgorithm, kind: CollectiveKind): boolean {
  return ALGORITHM_META[algo].kinds.includes(kind);
}

export function resolveAlgorithm(
  kind: CollectiveKind,
  requested: CollectiveAlgorithm,
  topo: TopologySpec,
): CollectiveAlgorithm {
  if (requested !== 'auto' && algorithmSupports(requested, kind)) return requested;
  switch (kind) {
    case 'AllToAll':
      return topo.kind === 'dragonfly' || topo.kind === 'fattree'
        ? 'hierarchical-alltoall'
        : 'pairwise-alltoall';
    case 'CollectivePermute':
      return topo.kind === 'torus3d' ? 'pat' : 'ring';
    case 'AllReduce':
      if (topo.hasNVSwitch) return 'nvls';
      if (topo.kind === 'torus3d' || topo.kind === 'torus2d') return 'pat';
      return 'double-binary-tree';
    case 'AllGather':
    case 'ReduceScatter':
      return topo.kind === 'torus3d' ? 'pat' : 'ring';
    default:
      return 'ring';
  }
}

export function primaryCollectiveKind(preset: WorkloadPreset): CollectiveKind {
  const kinds = preset.collectiveSpecs.map((c) => c.kind);
  if (kinds.length > 0 && kinds.every((k) => k === 'AllToAll')) return 'AllToAll';
  if (kinds.includes('AllReduce')) return 'AllReduce';
  if (kinds.includes('AllToAll')) return 'AllToAll';
  if (kinds.includes('AllGather')) return 'AllGather';
  return 'AllReduce';
}

function bandwidthMultiplier(algo: CollectiveAlgorithm, topo: TopologySpec): number {
  switch (algo) {
    case 'ring':
      return 1.0;
    case 'halving-doubling':
      return 1.12;
    case 'double-binary-tree':
      return 1.16;
    case 'nvls':
      return topo.hasNVSwitch ? 2.1 : 0.88;
    case 'pat':
      return 1.24;
    case 'pairwise-alltoall':
      return 1.06;
    case 'hierarchical-alltoall':
      return topo.kind === 'dragonfly' || topo.kind === 'fattree' ? 1.44 : 0.9;
    default:
      return 1.1;
  }
}

function busFactor(algo: CollectiveAlgorithm, topo: TopologySpec, ranks: number): number {
  const r = Math.max(2, ranks);
  switch (algo) {
    case 'ring':
      return (2 * (r - 1)) / r;
    case 'halving-doubling':
      return 0.92;
    case 'double-binary-tree':
      return 0.88;
    case 'nvls':
      return topo.hasNVSwitch ? 0.55 : 1.0;
    case 'pat':
      return 0.82;
    case 'hierarchical-alltoall':
      return topo.kind === 'dragonfly' || topo.kind === 'fattree' ? 0.86 : 1.02;
    case 'pairwise-alltoall':
      return 1.0;
    default:
      return 0.9;
  }
}

function latencyFactor(algo: CollectiveAlgorithm): number {
  switch (algo) {
    case 'nvls':
      return 0.55;
    case 'pat':
      return 0.85;
    case 'double-binary-tree':
      return 0.9;
    case 'hierarchical-alltoall':
      return 0.88;
    case 'halving-doubling':
      return 1.05;
    default:
      return 1.0;
  }
}

/**
 * Relative step-time multiplier used by the deterministic offline simulator
 * and the Pareto sweep. Lower is faster.
 */
export function algorithmCostFactor(
  algo: CollectiveAlgorithm,
  topo: TopologySpec,
  kind: CollectiveKind,
): number {
  const resolved = resolveAlgorithm(kind, algo, topo);
  switch (resolved) {
    case 'nvls':
      return topo.hasNVSwitch ? 0.77 : 1.08;
    case 'pat':
      return topo.kind === 'torus3d' || topo.kind === 'torus2d' ? 0.85 : 0.9;
    case 'double-binary-tree':
      return 0.93;
    case 'halving-doubling':
      return 0.95;
    case 'hierarchical-alltoall':
      return topo.kind === 'dragonfly' || topo.kind === 'fattree' ? 0.85 : 1.09;
    case 'pairwise-alltoall':
      return 1.0;
    case 'ring':
      return 1.02;
    default:
      return 0.95;
  }
}

export function algorithmLabel(algo: CollectiveAlgorithm): string {
  return ALGORITHM_META[algo].label;
}

/* ------------------------------------------------------------------ */
/* Topology routing                                                    */
/* ------------------------------------------------------------------ */

export interface LinkRoute {
  linkIds: string[];
  linkIndices: number[];
  nodeIds: number[];
}

export interface LinkAdjacency {
  neighbors: { to: number; linkIndex: number }[][];
  nodeCount: number;
}

export function buildLinkAdjacency(links: LinkTelemetry[], nodeCount: number): LinkAdjacency {
  const neighbors: { to: number; linkIndex: number }[][] = Array.from({ length: nodeCount }, () => []);
  links.forEach((link, index) => {
    if (link.srcIndex >= nodeCount || link.dstIndex >= nodeCount) return;
    neighbors[link.srcIndex].push({ to: link.dstIndex, linkIndex: index });
    neighbors[link.dstIndex].push({ to: link.srcIndex, linkIndex: index });
  });
  for (const list of neighbors) {
    list.sort((a, b) => a.linkIndex - b.linkIndex);
  }
  return { neighbors, nodeCount };
}

/**
 * Deterministic Dijkstra routing over the physical link graph. Down links are
 * avoided; wrap-around and congested links receive a higher path cost.
 */
export function findRoute(
  links: LinkTelemetry[],
  adjacency: LinkAdjacency,
  src: number,
  dst: number,
): LinkRoute | null {
  const n = adjacency.nodeCount;
  if (src < 0 || dst < 0 || src >= n || dst >= n) return null;
  if (src === dst) return { linkIds: [], linkIndices: [], nodeIds: [src] };
  const dist = new Float64Array(n).fill(Number.POSITIVE_INFINITY);
  const prevNode = new Int32Array(n).fill(-1);
  const prevLink = new Int32Array(n).fill(-1);
  const visited = new Uint8Array(n);
  dist[src] = 0;
  for (let iter = 0; iter < n; iter++) {
    let u = -1;
    let best = Number.POSITIVE_INFINITY;
    for (let i = 0; i < n; i++) {
      if (!visited[i] && dist[i] < best) {
        best = dist[i];
        u = i;
      }
    }
    if (u === -1) break;
    visited[u] = 1;
    if (u === dst) break;
    for (const edge of adjacency.neighbors[u]) {
      const link = links[edge.linkIndex];
      if (!link || link.status === 'down') continue;
      let cost = 1;
      if (link.kind === 'wrap') cost += 0.35;
      if (link.kind === 'ib') cost += 0.15;
      if (link.status === 'throttled') cost += 1.8;
      cost += link.utilization * 0.5 + link.congestion * 0.4;
      const alt = dist[u] + cost;
      if (alt < dist[edge.to]) {
        dist[edge.to] = alt;
        prevNode[edge.to] = u;
        prevLink[edge.to] = edge.linkIndex;
      }
    }
  }
  if (prevNode[dst] === -1) return null;
  const linkIndices: number[] = [];
  const nodeIds: number[] = [];
  let cur = dst;
  nodeIds.push(cur);
  while (cur !== src) {
    const li = prevLink[cur];
    if (li < 0) return null;
    linkIndices.push(li);
    cur = prevNode[cur];
    nodeIds.push(cur);
  }
  linkIndices.reverse();
  nodeIds.reverse();
  return {
    linkIds: linkIndices.map((i) => links[i].id),
    linkIndices,
    nodeIds,
  };
}

/** Spreads active mesh ranks evenly across the physical topology. */
export function mapRankToDevice(rank: number, activeRanks: number, chips: number): number {
  if (activeRanks >= chips) return rank % chips;
  const spread = Math.floor(((rank + 0.5) * chips) / activeRanks);
  return Math.max(0, Math.min(chips - 1, spread));
}

/* ------------------------------------------------------------------ */
/* Collective planning                                                 */
/* ------------------------------------------------------------------ */

export interface CollectivePlanArgs {
  preset: WorkloadPreset;
  mesh: DeviceMesh;
  topo: TopologySpec;
  links: LinkTelemetry[];
  algorithm: CollectiveAlgorithm;
  disabledAxes?: string[];
}

export interface CollectivePlan {
  ops: CollectiveOp[];
  paths: PacketPath[];
  activeRanks: number;
}

function rawDurationMs(
  bytes: number,
  topo: TopologySpec,
  algo: CollectiveAlgorithm,
  ranks: number,
): number {
  const bw = topo.bandwidthGBs * bandwidthMultiplier(algo, topo) * busFactor(algo, topo, ranks);
  const transferMs = ((bytes / 1e9) / Math.max(1, bw)) * 1000;
  const latencyMs = (topo.latencyNs / 1e6) * Math.max(1, Math.log2(Math.max(2, ranks))) * latencyFactor(algo);
  return Math.max(0.004, transferMs + latencyMs);
}

export function buildCollectivePlan(args: CollectivePlanArgs): CollectivePlan {
  const { preset, mesh, topo, links, algorithm } = args;
  const disabled = new Set(args.disabledAxes ?? []);
  const activeRanks = Math.max(1, mesh.devices);
  const nodeCount = topo.chips;
  const adjacency = buildLinkAdjacency(links, nodeCount);
  const ops: CollectiveOp[] = [];
  const paths: PacketPath[] = [];
  const specs = preset.collectiveSpecs.filter((spec) => !spec.axes.every((ax) => disabled.has(ax)));
  let opIndex = 0;
  for (const spec of specs) {
    const kind = spec.kind;
    const requested = algorithm === 'auto' ? normalizeAlgorithm(spec.preferredAlgorithm) : algorithm;
    const resolved = resolveAlgorithm(kind, requested, topo);
    const raw = rawDurationMs(spec.bytes, topo, resolved, activeRanks);
    const id = `coll-${opIndex + 1}-${spec.name}`;
    const op: CollectiveOp = {
      id,
      name: spec.name,
      kind,
      algorithm: resolved,
      tensor: spec.tensor,
      axes: spec.axes.filter((ax) => !disabled.has(ax)),
      bytes: spec.bytes,
      ranks: activeRanks,
      startMs: 0,
      durationMs: raw,
      exposedMs: 0,
      overlapPct: 0,
      bandwidthGBs: topo.bandwidthGBs * bandwidthMultiplier(resolved, topo),
      status: 'optimal',
      linkIds: [],
      criticalPath: false,
    };
    const pathCount = Math.max(1, Math.min(6, Math.ceil(activeRanks / 4)));
    const usedLinkIds = new Set<string>();
    for (let k = 0; k < pathCount; k++) {
      const srcRank = (opIndex * 2 + k * 3) % activeRanks;
      const span = Math.max(1, activeRanks - 1);
      let dstRank = (srcRank + 1 + ((k + 1) * 5 + opIndex * 3) % span) % activeRanks;
      if (dstRank === srcRank) dstRank = (srcRank + 1) % activeRanks;
      const srcDev = mapRankToDevice(srcRank, activeRanks, topo.chips);
      const dstDev = mapRankToDevice(dstRank, activeRanks, topo.chips);
      let route = findRoute(links, adjacency, srcDev, dstDev);
      if (!route && activeRanks > 1) {
        // Try the reverse direction when the forward path hits a failed link.
        route = findRoute(links, adjacency, dstDev, srcDev);
      }
      if (!route || route.linkIds.length === 0) {
        // Degraded fallback: pick the lowest-index healthy link adjacent to src.
        const fallbackIndex = links.findIndex(
          (l) => l.status !== 'down' && (l.srcIndex === srcDev || l.dstIndex === srcDev),
        );
        if (fallbackIndex >= 0) {
          const l = links[fallbackIndex];
          route = {
            linkIds: [l.id],
            linkIndices: [fallbackIndex],
            nodeIds: [l.srcIndex, l.dstIndex],
          };
        }
      }
      if (!route || route.linkIds.length === 0) continue;
      route.linkIds.forEach((lid) => usedLinkIds.add(lid));
      const intensity = Math.max(
        0.42,
        Math.min(1, 0.48 + (spec.bytes / 1e9) * 0.18 + (preset.moeSkew ? 0.16 : 0) + (k === 0 ? 0.12 : 0)),
      );
      paths.push({
        id: `${id}-path-${k + 1}`,
        collectiveId: id,
        kind,
        color: PROTOCOL_COLORS[kind],
        linkIds: route.linkIds,
        nodeIds: route.nodeIds.map((idx) => topologyChipName(topo, idx)),
        startMs: 0,
        durationMs: raw,
        bytes: spec.bytes / pathCount,
        intensity,
      });
    }
    op.linkIds = Array.from(usedLinkIds);
    ops.push(op);
    opIndex++;
  }
  return { ops, paths, activeRanks };
}

/* ------------------------------------------------------------------ */
/* Scheduling                                                          */
/* ------------------------------------------------------------------ */

export interface ScheduleArgs {
  stepMs: number;
  computeMs: number;
  exposedCommMs: number;
  mfu: number;
  chaosActive?: boolean;
  affectedLinkIds?: string[];
}

export function finalizeCollectiveSchedule(
  plan: CollectivePlan,
  args: ScheduleArgs,
): { ops: CollectiveOp[]; paths: PacketPath[]; totalCommMs: number } {
  const { stepMs, computeMs, exposedCommMs, mfu } = args;
  const ops = plan.ops.map((op) => ({ ...op }));
  const paths = plan.paths.map((p) => ({ ...p }));
  if (ops.length === 0) return { ops, paths, totalCommMs: 0 };
  const totalRaw = ops.reduce((sum, op) => sum + op.durationMs, 0);
  const overlapMs = Math.min(computeMs * 0.5, exposedCommMs * (0.6 + mfu * 1.4));
  const totalCommMs = Math.max(0.0001, Math.min(stepMs, exposedCommMs + overlapMs));
  const scale = totalCommMs / Math.max(1e-9, totalRaw);
  const exposureFraction = Math.min(0.95, Math.max(0.05, exposedCommMs / totalCommMs));
  const start0 = Math.max(0, stepMs - totalCommMs);
  const affected = new Set(args.affectedLinkIds ?? []);
  let cursor = start0;
  const byId = new Map<string, CollectiveOp>();
  ops.forEach((op, index) => {
    op.durationMs = op.durationMs * scale;
    op.startMs = cursor;
    cursor += op.durationMs;
    if (index === ops.length - 1) {
      // Snap the final collective to the step boundary to avoid float drift.
      op.durationMs = Math.max(0.0001, stepMs - op.startMs);
      cursor = stepMs;
    }
    op.exposedMs = op.durationMs * exposureFraction;
    op.overlapPct = (1 - exposureFraction) * 100;
    op.criticalPath = index === ops.length - 1 || op.durationMs > totalCommMs / ops.length;
    const touchesAffected = op.linkIds.some((lid) => affected.has(lid));
    let status: CollectiveStatus = 'optimal';
    if (touchesAffected) {
      status = 'congested';
    } else if (exposureFraction > 0.55 || op.durationMs > stepMs * 0.34) {
      status = 'bottleneck';
    } else if (args.chaosActive && op.criticalPath) {
      status = 'bottleneck';
    }
    op.status = status;
    byId.set(op.id, op);
  });
  // Paths follow their collective window and stagger slightly for visual depth.
  const pathCounts = new Map<string, number>();
  paths.forEach((p) => {
    pathCounts.set(p.collectiveId, (pathCounts.get(p.collectiveId) ?? 0) + 1);
  });
  const pathSeen = new Map<string, number>();
  paths.forEach((p) => {
    const op = byId.get(p.collectiveId);
    if (!op) return;
    const idx = pathSeen.get(p.collectiveId) ?? 0;
    pathSeen.set(p.collectiveId, idx + 1);
    const count = pathCounts.get(p.collectiveId) ?? 1;
    const span = Math.max(0.001, op.durationMs * 0.55);
    const offset = count > 1 ? (idx / (count - 1)) * span : 0;
    p.startMs = Math.min(stepMs, op.startMs + offset);
    p.durationMs = Math.max(0.001, Math.min(stepMs - p.startMs, op.durationMs - offset));
  });
  return { ops, paths, totalCommMs };
}

/* ------------------------------------------------------------------ */
/* Link telemetry                                                      */
/* ------------------------------------------------------------------ */

function hashString(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) / 4294967295;
}

export function populateLinkTelemetry(
  links: LinkTelemetry[],
  paths: PacketPath[],
  topo: TopologySpec,
  activeRanks: number,
): LinkTelemetry[] {
  const usage = new Map<string, { count: number; weight: number }>();
  for (const path of paths) {
    for (const lid of path.linkIds) {
      const prev = usage.get(lid) ?? { count: 0, weight: 0 };
      prev.count += 1;
      prev.weight += path.intensity;
      usage.set(lid, prev);
    }
  }
  const activeFraction = Math.max(0.08, Math.min(1, activeRanks / topo.chips));
  return links.map((link) => {
    const next: LinkTelemetry = { ...link };
    if (next.status === 'down') {
      next.utilization = 0;
      next.congestion = 1;
      return next;
    }
    const used = usage.get(next.id);
    const jitter = hashString(next.id + topo.id) * 0.12;
    let util = used
      ? 0.18 + used.count * 0.075 + used.weight * 0.13 + jitter
      : activeFraction * 0.16 + jitter * 0.35;
    if (next.status === 'throttled') {
      util = util * 1.15 + 0.24;
      next.congestion = Math.min(1, Math.max(0.72, util));
      next.utilization = Math.min(1, util);
      return next;
    }
    util = Math.max(0.02, Math.min(1, util));
    next.utilization = util;
    next.congestion = Math.max(0, Math.min(1, (util - 0.7) / 0.3));
    if (next.congestion > 0.42 || (used && used.weight > 2.4 && util > 0.82)) {
      next.status = 'congested';
    } else {
      next.status = 'healthy';
    }
    return next;
  });
}

/* ------------------------------------------------------------------ */
/* Gantt, packets, utilization                                         */
/* ------------------------------------------------------------------ */

export interface GanttArgs {
  preset: WorkloadPreset;
  activeRanks: number;
  stepMs: number;
  computeMs: number;
  exposedCommMs: number;
  bubbleMs: number;
  ops: CollectiveOp[];
  chaosActive?: boolean;
  chaosBubbles?: { rank: number; stallNs: number; cause: string; cascaded: boolean }[];
  stragglerRank?: number;
}

export function buildGantt(args: GanttArgs): GanttData {
  const { preset, activeRanks, stepMs, computeMs, exposedCommMs, bubbleMs, ops } = args;
  const shownRanks = Math.max(1, Math.min(activeRanks, 8));
  const ranks = Array.from({ length: shownRanks }, (_, i) => i);
  const tasks: GanttTask[] = [];
  const totalFlops = Math.max(1, preset.ops.reduce((sum, o) => sum + o.flops, 0));
  const computeOps = preset.ops.slice(0, 5);

  for (const rank of ranks) {
    let cursor = 0;
    const rankSkew = 1 + (rank % 3) * 0.015;
    computeOps.forEach((op, idx) => {
      const share = op.flops / totalFlops;
      const dur = Math.max(0.001, (computeMs / rankSkew) * share);
      const remaining = Math.max(0, computeMs - cursor);
      const finalDur = idx === computeOps.length - 1 ? remaining : Math.min(dur, remaining);
      tasks.push({
        id: `compute-r${rank}-${op.id}`,
        rank,
        label: op.name,
        stream: 'compute',
        startMs: cursor,
        durationMs: Math.max(0.0005, finalDur),
        severity: 'normal',
      });
      cursor += finalDur;
    });
    if (cursor < computeMs) {
      tasks.push({
        id: `compute-r${rank}-tail`,
        rank,
        label: 'epilogue',
        stream: 'compute',
        startMs: cursor,
        durationMs: computeMs - cursor,
        severity: 'normal',
      });
    }

    // Collective stream: sequential, overlapping the tail of compute.
    for (const op of ops) {
      tasks.push({
        id: `coll-r${rank}-${op.id}`,
        rank,
        label: op.name,
        stream: 'collective',
        startMs: op.startMs,
        durationMs: op.durationMs,
        collectiveId: op.id,
        severity: op.status === 'congested' ? 'critical' : op.status === 'bottleneck' ? 'warning' : 'normal',
      });
    }

    // Exposed communication window after compute completes.
    if (exposedCommMs > 0.0005) {
      tasks.push({
        id: `exposed-r${rank}`,
        rank,
        label: args.chaosActive ? 'exposed comm + stall' : 'exposed comm',
        stream: 'exposed',
        startMs: computeMs,
        durationMs: exposedCommMs,
        severity: args.chaosActive ? 'critical' : 'warning',
        exposed: true,
      });
    }
    if (bubbleMs > 0.0005) {
      tasks.push({
        id: `bubble-r${rank}`,
        rank,
        label: 'pipeline bubble',
        stream: 'bubble',
        startMs: computeMs + exposedCommMs,
        durationMs: Math.max(0.0005, stepMs - computeMs - exposedCommMs),
        severity: args.chaosActive ? 'critical' : 'warning',
      });
    }
  }

  // Explicit chaos bubbles: show the straggler stall as a critical bubble.
  const bubbles: GanttData['bubbles'] = [];
  for (const b of args.chaosBubbles ?? []) {
    const stallMs = Math.min(stepMs * 0.75, Math.max(0.004, b.stallNs / 1e6));
    const rank = b.rank % shownRanks;
    const startMs = Math.max(0, Math.min(stepMs - stallMs, computeMs * 0.55));
    tasks.push({
      id: `chaos-bubble-${rank}-${bubbles.length}`,
      rank,
      label: b.cause,
      stream: 'bubble',
      startMs,
      durationMs: stallMs,
      severity: 'critical',
    });
    bubbles.push({ rank, startMs, durationMs: stallMs, cause: b.cause });
  }
  if (bubbles.length === 0 && args.chaosActive && args.stragglerRank !== undefined) {
    const rank = args.stragglerRank % shownRanks;
    const stallMs = Math.min(stepMs * 0.5, Math.max(0.01, exposedCommMs * 0.6));
    const startMs = Math.max(0, computeMs - stallMs * 0.4);
    tasks.push({
      id: `straggler-bubble-${rank}`,
      rank,
      label: 'straggler stall',
      stream: 'bubble',
      startMs,
      durationMs: stallMs,
      severity: 'critical',
    });
    bubbles.push({ rank, startMs, durationMs: stallMs, cause: 'straggler stall' });
  }

  const exposedWindows: GanttData['exposedWindows'] = [];
  const totalExposedWeight = Math.max(1e-9, ops.reduce((sum, op) => sum + op.exposedMs, 0));
  let ecursor = computeMs;
  for (const op of ops) {
    const dur = exposedCommMs * (op.exposedMs / totalExposedWeight);
    exposedWindows.push({ startMs: ecursor, durationMs: dur, collectiveId: op.id });
    ecursor += dur;
  }

  return { ranks, tasks, stepMs, bubbles, exposedWindows };
}

export function buildPlayback(paths: PacketPath[], durationMs: number, frameCount = 36): PacketPlayback {
  const frames: PacketFrame[] = [];
  const count = Math.max(8, frameCount);
  const denom = Math.max(0.0001, durationMs);
  for (let f = 0; f < count; f++) {
    const timeMs = (f / (count - 1)) * durationMs;
    const packets: PacketFrame['packets'] = [];
    for (const path of paths) {
      if (path.linkIds.length === 0) continue;
      const end = path.startMs + path.durationMs;
      if (timeMs < path.startMs || timeMs > end) continue;
      const progress = Math.max(0, Math.min(1, (timeMs - path.startMs) / Math.max(1e-9, path.durationMs)));
      const scaled = progress * path.linkIds.length;
      const linkIndex = Math.min(path.linkIds.length - 1, Math.floor(scaled));
      const tOnLink = Math.min(1, Math.max(0, scaled - linkIndex));
      const srcNode = path.nodeIds[linkIndex] ?? '';
      const dstNode = path.nodeIds[linkIndex + 1] ?? '';
      packets.push({
        pathId: path.id,
        collectiveId: path.collectiveId,
        kind: path.kind,
        color: path.color,
        linkIndex,
        linkId: path.linkIds[linkIndex],
        tOnLink,
        srcNode,
        dstNode,
        progress,
        intensity: path.intensity * (0.72 + 0.28 * Math.sin(progress * Math.PI)),
      });
    }
    frames.push({ timeMs, packets });
  }
  return { paths, frames, durationMs: denom, fps: 48 };
}

export function buildUtilizationSeries(args: {
  stepMs: number;
  mfu: number;
  topo: TopologySpec;
  activeRanks: number;
  exposedCommMs: number;
  chaosActive?: boolean;
}): UtilizationPoint[] {
  const { stepMs, mfu, topo, activeRanks, exposedCommMs, chaosActive } = args;
  const points: UtilizationPoint[] = [];
  const count = 32;
  const bwScale = Math.min(6, Math.max(1, activeRanks / 4));
  for (let i = 0; i < count; i++) {
    const t = i / (count - 1);
    const wave = 0.5 + 0.5 * Math.sin(t * Math.PI);
    const ripple = 0.06 * Math.sin(t * 17 + 0.8) + 0.04 * Math.sin(t * 31 + 2.1);
    const ramp = Math.min(1, 0.55 + t * 0.65);
    let util = 0.24 + mfu * 0.62 * wave * ramp + ripple + (chaosActive ? 0.07 * Math.sin(t * 9) : 0);
    util = Math.max(0.08, Math.min(0.98, util));
    const exposedEnvelope = Math.pow(Math.max(0, (t - 0.35) / 0.65), 1.6);
    const exposed = exposedCommMs * exposedEnvelope * (0.86 + 0.14 * Math.sin(t * 12));
    const overlap = Math.max(0, Math.min(1, (0.35 + mfu * 0.55) * (0.82 + 0.18 * Math.cos(t * 8))));
    points.push({
      timeMs: t * stepMs,
      utilization: util,
      exposedComm: exposed,
      overlap,
      bandwidthGBs: topo.bandwidthGBs * bwScale * util * 0.52,
      peakLinkUtilization: Math.min(1, util * 1.12 + 0.05),
    });
  }
  return points;
}

/* ------------------------------------------------------------------ */
/* Pareto sweep                                                        */
/* ------------------------------------------------------------------ */

const PARETO_CANDIDATES: CollectiveAlgorithm[] = [
  'ring',
  'halving-doubling',
  'double-binary-tree',
  'nvls',
  'pat',
  'pairwise-alltoall',
  'hierarchical-alltoall',
];

export function buildPareto(args: {
  preset: WorkloadPreset;
  topo: TopologySpec;
  baseStepMs: number;
  baseMfu: number;
  currentAlgorithm: CollectiveAlgorithm;
}): ParetoRun[] {
  const { preset, topo, baseStepMs, baseMfu, currentAlgorithm } = args;
  const kind = primaryCollectiveKind(preset);
  const baseFactor = algorithmCostFactor(
    currentAlgorithm === 'auto' ? resolveAlgorithm(kind, 'auto', topo) : currentAlgorithm,
    topo,
    kind,
  );
  const runs: ParetoRun[] = [];
  const seen = new Set<CollectiveAlgorithm>();
  for (const algo of PARETO_CANDIDATES) {
    if (algo === 'pairwise-alltoall' || algo === 'hierarchical-alltoall') {
      if (kind !== 'AllToAll' && kind !== 'AllReduce') continue;
    }
    if (algo === 'pairwise-alltoall' && kind === 'AllReduce') continue;
    if (algo === 'hierarchical-alltoall' && kind === 'AllReduce') continue;
    if (!algorithmSupports(algo, kind)) continue;
    if (seen.has(algo)) continue;
    seen.add(algo);
    const resolved = resolveAlgorithm(kind, algo, topo);
    const factor = algorithmCostFactor(resolved, topo, kind);
    const ratio = Math.max(0.72, Math.min(1.38, factor / Math.max(0.01, baseFactor)));
    const stepMs = baseStepMs * ratio;
    const mfu = Math.max(0.06, Math.min(0.9, baseMfu / ratio));
    const exposed = stepMs * (1 - mfu) * 0.52;
    runs.push({
      name: ALGORITHM_META[algo].label,
      algorithm: algo,
      label: ALGORITHM_META[algo].short,
      stepMs,
      mfu,
      exposedCommMs: exposed,
      collectiveMs: stepMs * (1 - mfu) * 0.8,
      source: algo === currentAlgorithm ? 'measured' : 'projected',
    });
  }
  runs.sort((a, b) => a.stepMs - b.stepMs || b.mfu - a.mfu);
  if (runs.length > 0) {
    const best = runs[0];
    runs.forEach((r) => {
      r.best = r === best;
    });
  }
  return runs;
}

/* ------------------------------------------------------------------ */
/* Perfetto + scorecard                                                */
/* ------------------------------------------------------------------ */

const STREAM_TID: Record<string, number> = {
  compute: 1,
  collective: 2,
  exposed: 3,
  bubble: 4,
};

export function buildPerfetto(result: SimulationResult): Record<string, unknown> {
  const traceEvents: Record<string, unknown>[] = [];
  const shownRanks = Array.from(new Set(result.gantt.tasks.map((t) => t.rank))).sort((a, b) => a - b);
  for (const rank of shownRanks) {
    traceEvents.push({
      ph: 'M',
      name: 'process_name',
      pid: rank + 1,
      tid: 0,
      args: { name: `rank-${rank} · ${result.summary.mesh}` },
    });
    for (const [stream, tid] of Object.entries(STREAM_TID)) {
      traceEvents.push({
        ph: 'M',
        name: 'thread_name',
        pid: rank + 1,
        tid,
        args: { name: stream },
      });
    }
  }
  for (const task of result.gantt.tasks) {
    traceEvents.push({
      ph: 'X',
      name: task.label,
      cat: task.stream,
      pid: task.rank + 1,
      tid: STREAM_TID[task.stream] ?? 1,
      ts: Math.round(task.startMs * 1000 * 1000) / 1000,
      dur: Math.max(0.01, Math.round(task.durationMs * 1000 * 1000) / 1000),
      args: {
        stream: task.stream,
        collective_id: task.collectiveId ?? '',
        severity: task.severity ?? 'normal',
        exposed: Boolean(task.exposed),
      },
    });
  }
  for (const point of result.utilizationSeries) {
    traceEvents.push({
      ph: 'C',
      name: 'link_utilization',
      pid: 999,
      ts: Math.round(point.timeMs * 1000 * 1000) / 1000,
      args: {
        utilization: Number(point.utilization.toFixed(4)),
        bandwidth_gbs: Number(point.bandwidthGBs.toFixed(2)),
        exposed_comm_ms: Number(point.exposedComm.toFixed(4)),
      },
    });
  }
  return {
    traceEvents,
    displayTimeUnit: 'ms',
    otherData: {
      tool: 'SHARDCRAFT',
      preset: result.presetId,
      topology: result.topologyId,
      algorithm: result.algorithm,
      mfu: result.summary.mfu,
      step_ms: result.summary.stepMs,
    },
  };
}

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

export function buildScorecard(result: SimulationResult): string {
  const s = result.summary;
  const b = result.beforeAfter;
  const top = [...result.collectives].sort((a, c) => c.durationMs - a.durationMs).slice(0, 6);
  const lines: string[] = [];
  lines.push(`# SHARDCRAFT Architecture & MFU Scorecard`);
  lines.push('');
  lines.push(`**Workload:** ${result.graph.name} (\`${result.presetId}\`)`);
  lines.push(`**Topology:** ${s.topology} · mesh \`${s.mesh}\` · ${s.ranks} active ranks`);
  lines.push(`**Algorithm:** ${ALGORITHM_META[result.algorithm].label} · mode \`${result.mode}\``);
  lines.push('');
  lines.push(`## Executive Summary`);
  lines.push('');
  lines.push(`| Metric | Naive | SHARDCRAFT | Delta |`);
  lines.push(`| --- | ---: | ---: | ---: |`);
  lines.push(
    `| MFU | ${pct(b.naiveMfu)} | **${pct(b.optimizedMfu)}** | ${((b.optimizedMfu - b.naiveMfu) * 100).toFixed(1)} pp |`,
  );
  lines.push(
    `| Step time | ${b.naiveStepMs.toFixed(3)} ms | **${b.optimizedStepMs.toFixed(3)} ms** | ${(b.optimizedStepMs / Math.max(0.0001, b.naiveStepMs)).toFixed(2)}x |`,
  );
  lines.push(
    `| Exposed comm | ${b.naiveExposedCommMs.toFixed(3)} ms | **${b.optimizedExposedCommMs.toFixed(3)} ms** | -${Math.max(0, (1 - b.optimizedExposedCommMs / Math.max(0.0001, b.naiveExposedCommMs)) * 100).toFixed(0)}% |`,
  );
  lines.push(
    `| Congested links | ${b.naiveCongestedLinks} | **${b.optimizedCongestedLinks}** | -${Math.max(0, b.naiveCongestedLinks - b.optimizedCongestedLinks)} |`,
  );
  lines.push('');
  lines.push(`## Efficiency`);
  lines.push('');
  lines.push(`- **MFU:** ${pct(s.mfu)} (HFU ${pct(s.hfu)})`);
  lines.push(`- **Compute:** ${s.computeMs.toFixed(4)} ms · **Exposed comm:** ${s.exposedCommMs.toFixed(4)} ms · **Overlap:** ${s.overlapMs.toFixed(4)} ms`);
  lines.push(`- **Effective TFLOPS:** ${s.effectiveTflops.toFixed(1)} / ${s.peakTflops.toFixed(0)} peak`);
  lines.push(`- **Compute util:** ${pct(result.breakdown.computeUtil)} · **Comm overlap:** ${pct(result.breakdown.commOverlap)} · **Link headroom:** ${pct(result.breakdown.linkHeadroom)}`);
  lines.push(`- **Peak HBM:** ${result.hbm.peakGB.toFixed(2)} / ${result.hbm.capacityGB.toFixed(0)} GB (${result.hbm.oom ? 'OOM' : 'fits'})`);
  lines.push(`- **Barrier bubble:** ${s.barrierBubbleNs.toFixed(0)} ns · **Chaos faults:** ${s.chaosFaults}`);
  lines.push('');
  lines.push(`## Synthesized Collectives`);
  lines.push('');
  lines.push(`| Collective | Kind | Algorithm | Axes | Volume | Duration | Overlap | Status |`);
  lines.push(`| --- | --- | --- | --- | ---: | ---: | ---: | --- |`);
  for (const c of top) {
    lines.push(
      `| \`${c.name}\` | ${c.kind} | ${ALGORITHM_META[c.algorithm].short} | ${c.axes.join('+') || 'all'} | ${(c.bytes / (1 << 20)).toFixed(1)} MiB | ${c.durationMs.toFixed(4)} ms | ${c.overlapPct.toFixed(0)}% | ${c.status} |`,
    );
  }
  lines.push('');
  lines.push(`## Shardy Priority Rounds`);
  lines.push('');
  for (const r of result.shardy.rounds) {
    lines.push(
      `- **Round ${r.id} · ${r.name}:** ${r.changes} changes across ${r.iterations} iterations on axes [${r.axes.join(', ')}] — ${r.converged ? 'converged' : 'partial'}`,
    );
  }
  lines.push('');
  if (result.chaos.active) {
    lines.push(`## Chaos Injection`);
    lines.push('');
    for (const f of result.chaos.faults) {
      lines.push(`- \`${f.id}\` **${f.kind}** on ${f.target}: ${f.description} (factor ${f.factor})`);
    }
    lines.push(`- MFU impact: ${pct(result.chaos.mfuBefore)} → ${pct(result.chaos.mfuAfter)}; barrier bubble ${result.chaos.barrierBubbleNs.toFixed(0)} ns`);
    lines.push('');
  }
  lines.push(`## Topology`);
  lines.push('');
  lines.push(`- ${result.summary.topology} · ${result.links.length} physical links · ${result.links.filter((l) => l.status === 'congested').length} congested · ${result.links.filter((l) => l.status === 'down').length} down`);
  lines.push('');
  lines.push(`_Generated deterministically by the SHARDCRAFT browser engine. Export Perfetto JSON for the full multi-rank timeline._`);
  lines.push('');
  return lines.join('\n');
}
