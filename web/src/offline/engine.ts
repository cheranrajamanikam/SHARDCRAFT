import type {
  ChaosConfig,
  ChaosImpact,
  CollectiveAlgorithm,
  DeviceMesh,
  HbmBreakdown,
  ShardingDiffEntry,
  ShardyResult,
  ShardyRound,
  ShardyStep,
  SimulationResult,
  TensorSharding,
  WorkloadPreset,
} from '../types';
import {
  algorithmCostFactor,
  buildCollectivePlan,
  buildGantt,
  buildPareto,
  buildPerfetto,
  buildPlayback,
  buildScorecard,
  buildUtilizationSeries,
  finalizeCollectiveSchedule,
  normalizeAlgorithm,
  populateLinkTelemetry,
  primaryCollectiveKind,
  resolveAlgorithm,
} from './collectives';
import { getPreset, resolvePresetId } from './presets';
import { generateTopologyLinks, getTopology, normalizeTopologyId } from './topologies';

export interface OfflineSimOptions {
  topology?: string;
  algorithm?: string;
  disabledAxes?: string[];
  chaos?: Partial<ChaosConfig>;
  frames?: number;
}

export const DEFAULT_CHAOS: ChaosConfig = {
  straggler: false,
  stragglerRank: 17,
  stragglerFactor: 2.5,
  thermalThrottle: false,
  thermalFactor: 0.6,
  linkFailure: false,
  failedLinkId: '',
  degradedLink: false,
  degradedLinkId: '',
  linkThrottle: 0.5,
  killedRail: false,
  moeSkew: 0,
};

const PRIORITY_ORDER: Record<string, number> = {
  data: 0,
  tensor: 1,
  zero: 1,
  context: 1,
  vision: 1,
  prefill: 1,
  decode: 1,
  expert: 2,
  spectral: 2,
  pipeline: 3,
};

const ROUND_NAMES: Record<number, string> = {
  0: 'Data Parallelism',
  1: 'Tensor / Sequence Parallelism',
  2: 'Expert / Spectral Parallelism',
  3: 'Pipeline Parallelism',
};

export function adaptMesh(mesh: DeviceMesh, topo: { chips: number }, disabledAxes: string[] = []): DeviceMesh {
  const disabled = new Set(disabledAxes);
  const axes = mesh.axes.map((ax) => ({
    name: ax.name,
    size: disabled.has(ax.name) ? 1 : Math.max(1, ax.size),
  }));
  const product = () => axes.reduce((acc, ax) => acc * ax.size, 1);
  while (product() > topo.chips) {
    let largest = -1;
    for (let i = 0; i < axes.length; i++) {
      if (axes[i].size <= 1) continue;
      if (largest === -1 || axes[i].size > axes[largest].size) largest = i;
    }
    if (largest === -1) break;
    axes[largest].size = Math.max(1, Math.floor(axes[largest].size / 2));
  }
  return {
    name: mesh.name,
    axes,
    shape: axes.map((a) => a.size),
    devices: product(),
  };
}

function shardingBytes(shape: number[], mesh: DeviceMesh, sharding: TensorSharding): number {
  const full = shape.reduce((a, b) => a * b, 1) * 2;
  let div = 1;
  for (const [dimKey, axes] of Object.entries(sharding.axes)) {
    const dim = Number(dimKey);
    if (!Number.isInteger(dim) || dim < 0 || dim >= shape.length) continue;
    for (const axisName of axes) {
      const ax = mesh.axes.find((a) => a.name === axisName);
      if (!ax || ax.size <= 1) continue;
      if (shape[dim] % ax.size === 0) div *= ax.size;
    }
  }
  return full / Math.max(1, div);
}

function defaultShardy(preset: WorkloadPreset, mesh: DeviceMesh, disabledAxes: string[]): ShardyResult {
  const disabled = new Set(disabledAxes);
  const shardings: Record<string, TensorSharding> = {};
  const roundsByPriority = new Map<number, ShardyRound>();
  const steps: ShardyStep[] = [];
  const diffs: ShardingDiffEntry[] = [];
  const enabledAxes = new Set(mesh.axes.filter((a) => a.size > 1 && !disabled.has(a.name)).map((a) => a.name));
  let stepId = 0;

  for (const t of preset.tensors) {
    const axes: Record<string, string[]> = {};
    for (const [dim, wanted] of Object.entries(t.preferredAxes ?? {})) {
      const kept = wanted.filter((ax) => enabledAxes.has(ax));
      if (kept.length > 0) axes[dim] = kept;
    }
    const sharding: TensorSharding = { axes, unreduced: [] };
    shardings[t.name] = sharding;
    const beforeBytes = shardingBytes(t.shape, mesh, { axes: {} });
    const afterBytes = shardingBytes(t.shape, mesh, sharding);
    diffs.push({
      tensor: t.name,
      role: t.role,
      beforeAxes: [],
      afterAxes: Array.from(new Set(Object.values(axes).flat())),
      beforeBytes,
      afterBytes,
      changed: Object.keys(axes).length > 0,
    });
    for (const [dimKey, wanted] of Object.entries(t.preferredAxes ?? {})) {
      for (const axisName of wanted) {
        if (!enabledAxes.has(axisName)) continue;
        const ax = mesh.axes.find((a) => a.name === axisName);
        if (!ax) continue;
        const priority = PRIORITY_ORDER[axisName] ?? 2;
        let round = roundsByPriority.get(priority);
        if (!round) {
          round = {
            id: priority,
            name: ROUND_NAMES[priority] ?? `${axisName} Parallelism`,
            priority,
            axes: [],
            iterations: 1,
            changes: 0,
            converged: true,
            resolutions: [],
          };
          roundsByPriority.set(priority, round);
        }
        if (!round.axes.includes(axisName)) round.axes.push(axisName);
        const dim = Number(dimKey);
        const reason = `${t.name} prefers ${axisName} on dimension ${dim}; propagated through ${t.role} tensor`;
        round.resolutions.push({ tensor: t.name, dim, axes: [axisName], rule: t.role, reason });
        round.changes += 1;
        steps.push({
          id: ++stepId,
          iteration: 1,
          roundId: priority,
          roundName: round.name,
          tensor: t.name,
          dim,
          from: [],
          to: [axisName],
          direction: 'forward',
          rule: t.role,
          reason,
          barrierBlocked: false,
        });
      }
    }
  }
  const rounds = Array.from(roundsByPriority.values()).sort((a, b) => a.priority - b.priority);
  const totalChanges = rounds.reduce((sum, r) => sum + r.changes, 0);
  return {
    shardings,
    rounds,
    steps,
    diffs,
    iterations: 1,
    converged: true,
    totalChanges,
    barrierBlocked: 0,
    unreduced: [],
  };
}

function buildHbm(preset: WorkloadPreset, mesh: DeviceMesh, topo: { hbmGB: number; chips: number }): HbmBreakdown {
  const perDeviceDiv = Math.max(1, mesh.devices);
  const weightsGB = preset.hbm.weightsGB / Math.min(perDeviceDiv, 4);
  const activationsGB = preset.hbm.activationsGB / Math.max(1, Math.sqrt(perDeviceDiv));
  const kvCacheGB = preset.hbm.kvCacheGB / Math.max(1, Math.min(perDeviceDiv, 4));
  const optimizerGB = preset.hbm.optimizerGB / Math.min(perDeviceDiv, 4);
  const peakGB = weightsGB + activationsGB + kvCacheGB + optimizerGB;
  const perRank = [];
  for (let rank = 0; rank < Math.min(8, mesh.devices); rank++) {
    const wobble = 1 + ((rank % 3) - 1) * 0.025;
    perRank.push({
      rank,
      weightsGB: weightsGB * wobble,
      activationsGB: activationsGB * (1 + ((rank % 2) - 0.5) * 0.04),
      kvCacheGB,
      optimizerGB,
    });
  }
  return {
    weightsGB,
    activationsGB,
    kvCacheGB,
    optimizerGB,
    capacityGB: topo.hbmGB,
    peakGB,
    oom: peakGB > topo.hbmGB,
    perRank,
  };
}

export function simulateOffline(presetInput: string, options: OfflineSimOptions = {}): SimulationResult {
  const presetId = resolvePresetId(presetInput);
  const preset = getPreset(presetId);
  const topo = getTopology(options.topology ?? preset.topology);
  const topologyId = normalizeTopologyId(options.topology ?? preset.topology);
  const algorithm: CollectiveAlgorithm = normalizeAlgorithm(options.algorithm ?? preset.algorithm);
  const mesh = adaptMesh(preset.mesh, topo, options.disabledAxes ?? []);
  const activeRanks = mesh.devices;
  const kind = primaryCollectiveKind(preset);
  const presetAlgo = resolveAlgorithm(kind, normalizeAlgorithm(preset.algorithm), topo);
  const chosenAlgo = resolveAlgorithm(kind, algorithm === 'auto' ? 'auto' : algorithm, topo);
  const ratio = Math.max(
    0.72,
    Math.min(1.4, algorithmCostFactor(chosenAlgo, topo, kind) / Math.max(0.01, algorithmCostFactor(presetAlgo, topo, kind))),
  );
  const baseStep = preset.optimizedStepMs * ratio;
  const baseMfu = Math.max(0.06, Math.min(0.88, preset.optimizedMfu / ratio));
  const stepMs = Math.max(0.05, baseStep);
  const mfu = baseMfu;
  const computeMs = stepMs * mfu;
  const nonCompute = stepMs - computeMs;
  const exposedCommMs = nonCompute * 0.86;
  const bubbleMs = nonCompute * 0.14;

  const links = generateTopologyLinks(topo);
  const plan = buildCollectivePlan({ preset, mesh, topo, links, algorithm, disabledAxes: options.disabledAxes });
  const scheduled = finalizeCollectiveSchedule(plan, { stepMs, computeMs, exposedCommMs, mfu });
  const telemetryLinks = populateLinkTelemetry(links, scheduled.paths, topo, activeRanks);
  const shardy = defaultShardy(preset, mesh, options.disabledAxes ?? []);
  const hbm = buildHbm(preset, mesh, topo);
  const gantt = buildGantt({
    preset,
    activeRanks,
    stepMs,
    computeMs,
    exposedCommMs,
    bubbleMs,
    ops: scheduled.ops,
  });
  const playback = buildPlayback(scheduled.paths, stepMs, 36);
  const utilizationSeries = buildUtilizationSeries({
    stepMs,
    mfu,
    topo,
    activeRanks,
    exposedCommMs,
  });
  const chaos: ChaosImpact = {
    active: false,
    preset: 'none',
    faults: [],
    mfuBefore: mfu,
    mfuAfter: mfu,
    stepBeforeMs: stepMs,
    stepAfterMs: stepMs,
    barrierBubbleNs: 0,
    cascadingRanks: [],
    bubbles: [],
  };
  const beforeAfter = {
    naiveMfu: preset.naiveMfu,
    optimizedMfu: mfu,
    naiveStepMs: preset.naiveStepMs,
    optimizedStepMs: stepMs,
    naiveExposedCommMs: preset.naiveStepMs * (1 - preset.naiveMfu) * 0.86,
    optimizedExposedCommMs: exposedCommMs,
    naiveCongestedLinks: Math.max(2, Math.round(topo.chips * 0.12)),
    optimizedCongestedLinks: telemetryLinks.filter((l) => l.status === 'congested').length,
  };
  const overlapMs = Math.max(0, scheduled.totalCommMs - exposedCommMs);
  const hfu = Math.min(0.99, mfu + overlapMs / Math.max(0.0001, stepMs));
  const breakdown = {
    computeUtil: mfu,
    commOverlap: Math.min(1, scheduled.totalCommMs > 0 ? overlapMs / scheduled.totalCommMs : 0.8),
    linkHeadroom: Math.max(0, 1 - telemetryLinks.reduce((max, l) => Math.max(max, l.utilization), 0)),
    memoryHeadroom: Math.max(0, 1 - hbm.peakGB / Math.max(1, hbm.capacityGB)),
  };
  const pareto = buildPareto({ preset, topo, baseStepMs: stepMs, baseMfu: mfu, currentAlgorithm: algorithm });
  const graph = {
    name: preset.name,
    mesh,
    tensors: Object.fromEntries(
      preset.tensors.map((t) => [
        t.name,
        {
          name: t.name,
          shape: t.shape,
          dtype: t.dtype,
          role: t.role,
          bytes: t.shape.reduce((a, b) => a * b, 1) * 2,
          sharding: shardy.shardings[t.name] ?? { axes: {} },
        },
      ]),
    ),
    ops: preset.ops.map((o) => ({
      id: o.id,
      kind: o.kind,
      name: o.name,
      inputs: o.inputs,
      outputs: o.outputs,
      flops: o.flops,
      bytes: o.bytes,
      stream: o.stream ?? 'compute',
      notes: o.notes,
    })),
    directives: [],
    source: preset.source,
  };
  const result: SimulationResult = {
    id: `${presetId}-${topologyId}-${algorithm}-${Date.now()}`,
    presetId,
    topologyId,
    algorithm,
    timestamp: Date.now(),
    mode: 'offline',
    graph,
    shardy,
    summary: {
      topology: topo.name,
      mesh: mesh.axes.map((a) => `${a.name}=${a.size}`).join(' x '),
      ranks: activeRanks,
      ops: preset.ops.length,
      collectives: scheduled.ops.length,
      stepMs,
      computeMs,
      exposedCommMs,
      overlapMs,
      collectiveTotalNs: scheduled.totalCommMs * 1e6,
      mfu,
      hfu,
      effectiveTflops: topo.peakTflops * mfu,
      peakTflops: topo.peakTflops,
      peakHbmGB: hbm.peakGB,
      hbmCapacityGB: hbm.capacityGB,
      barrierBubbleNs: bubbleMs * 1e6,
      pipelineBubblePct: (bubbleMs / Math.max(0.0001, stepMs)) * 100,
      chaosFaults: 0,
    },
    breakdown,
    beforeAfter,
    hbm,
    links: telemetryLinks,
    collectives: scheduled.ops,
    gantt,
    playback,
    utilizationSeries,
    chaos,
    pareto,
    scorecard: '',
    activeAxes: mesh.axes.filter((a) => a.size > 1).map((a) => a.name),
    disabledAxes: options.disabledAxes ?? [],
  };
  result.perfetto = buildPerfetto(result);
  result.scorecard = buildScorecard(result);
  return result;
}
