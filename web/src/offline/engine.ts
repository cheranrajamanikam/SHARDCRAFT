import type {
  CollectiveAlgorithm,
  DeviceMesh,
  HbmBreakdown,
  LinkTelemetry,
  ShardingDiffEntry,
  ShardyStep,
  SimulationResult,
  TensorSharding,
  WorkloadPreset,
} from '../types';
import {
  applyChaos,
  finalizeChaosImpact,
  type ChaosApplication,
} from './chaos';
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
import {
  applySourceMesh,
  propagateShardy,
  tensorByteSize,
} from './shardy';
import { generateTopologyLinks, getTopology, normalizeTopologyId } from './topologies';

export interface OfflineSimOptions {
  topology?: string;
  algorithm?: string;
  disabledAxes?: string[];
  chaos?: Parameters<typeof applyChaos>[0];
  source?: string;
  frames?: number;
}

export function adaptMesh(
  mesh: DeviceMesh,
  topo: { chips: number },
  disabledAxes: string[] = [],
): DeviceMesh {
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

function buildHbm(
  preset: WorkloadPreset,
  mesh: DeviceMesh,
  topo: { hbmGB: number; chips: number },
): HbmBreakdown {
  const perDeviceDiv = Math.max(1, mesh.devices);
  const weightsGB = preset.hbm.weightsGB / Math.min(perDeviceDiv, 4);
  const activationsGB = preset.hbm.activationsGB / Math.max(1, Math.sqrt(perDeviceDiv));
  const kvCacheGB = preset.hbm.kvCacheGB / Math.max(1, Math.min(perDeviceDiv, 4));
  const optimizerGB = preset.hbm.optimizerGB / Math.min(perDeviceDiv, 4);
  const peakGB = weightsGB + activationsGB + kvCacheGB + optimizerGB;
  const perRank: HbmBreakdown['perRank'] = [];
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

function applyChaosToTelemetry(
  links: LinkTelemetry[],
  chaos: ChaosApplication,
): LinkTelemetry[] {
  if (!chaos.active) return links;
  const faultById = new Map(
    links.filter((l) => l.fault).map((l) => [l.id, l] as const),
  );
  return links.map((l) => {
    const faulty = faultById.get(l.id);
    if (!faulty) return l;
    if (faulty.status === 'down') {
      return { ...l, status: 'down', utilization: 0, congestion: 1, fault: faulty.fault };
    }
    if (faulty.fault === 'hot_expert') {
      return {
        ...l,
        status: 'congested',
        utilization: Math.max(0.86, Math.min(1, l.utilization)),
        congestion: Math.max(0.78, faulty.congestion),
        fault: faulty.fault,
      };
    }
    if (faulty.fault === 'link_throttle' || faulty.fault === 'thermal_throttle') {
      return {
        ...l,
        status: 'throttled',
        utilization: Math.max(faulty.utilization, Math.min(1, l.utilization)),
        congestion: Math.max(faulty.congestion, Math.min(1, l.utilization)),
        fault: faulty.fault,
      };
    }
    return { ...l, fault: faulty.fault };
  });
}

export function simulateOffline(
  presetInput: string,
  options: OfflineSimOptions = {},
): SimulationResult {
  const presetId = resolvePresetId(presetInput);
  const preset = getPreset(presetId);
  const topo = getTopology(options.topology ?? preset.topology);
  const topologyId = normalizeTopologyId(options.topology ?? preset.topology);
  const algorithm: CollectiveAlgorithm = normalizeAlgorithm(options.algorithm ?? preset.algorithm);
  const disabledAxes = options.disabledAxes ?? [];
  const baseMesh = options.source
    ? applySourceMesh(options.source, preset.mesh, disabledAxes)
    : preset.mesh;
  const mesh = adaptMesh(baseMesh, topo, disabledAxes);
  const activeRanks = mesh.devices;
  const kind = primaryCollectiveKind(preset);
  const presetAlgo = resolveAlgorithm(kind, normalizeAlgorithm(preset.algorithm), topo);
  const chosenAlgo = resolveAlgorithm(kind, algorithm === 'auto' ? 'auto' : algorithm, topo);
  const ratio = Math.max(
    0.72,
    Math.min(
      1.4,
      algorithmCostFactor(chosenAlgo, topo, kind) /
        Math.max(0.01, algorithmCostFactor(presetAlgo, topo, kind)),
    ),
  );
  const baseStep = preset.optimizedStepMs * ratio;
  const baseMfu = Math.max(0.06, Math.min(0.88, preset.optimizedMfu / ratio));

  // 1. Build physical links and apply chaos faults to the fabric first, so
  //    collective routes reconverge around failed or throttled links.
  const baseLinks = generateTopologyLinks(topo);
  const chaosApp = applyChaos(options.chaos, {
    topo,
    links: baseLinks,
    ranks: activeRanks,
    preset,
  });
  const chaosImpact = finalizeChaosImpact(chaosApp, { mfu: baseMfu, stepMs: baseStep });

  const stepMs = chaosImpact.stepAfterMs;
  const mfu = chaosImpact.mfuAfter;
  const computeMs = stepMs * mfu;
  const nonCompute = stepMs - computeMs;
  const exposedCommMs = nonCompute * 0.86;
  const bubbleMs = nonCompute * 0.14;

  // 2. Plan and schedule collectives over the (possibly faulted) fabric.
  const plan = buildCollectivePlan({
    preset,
    mesh,
    topo,
    links: chaosApp.links,
    algorithm,
    disabledAxes,
  });
  const scheduled = finalizeCollectiveSchedule(plan, {
    stepMs,
    computeMs,
    exposedCommMs,
    mfu,
    chaosActive: chaosImpact.active,
    affectedLinkIds: chaosApp.affectedLinkIds,
  });
  const telemetryLinks = applyChaosToTelemetry(
    populateLinkTelemetry(chaosApp.links, scheduled.paths, topo, activeRanks),
    chaosApp,
  );

  // 3. Shardy axis-toggle propagation and HBM accounting.
  const shardy = propagateShardy(preset, mesh, disabledAxes);
  const hbm = buildHbm(preset, mesh, topo);

  // 4. Gantt, packet playback, utilization series, Pareto sweep.
  const gantt = buildGantt({
    preset,
    activeRanks,
    stepMs,
    computeMs,
    exposedCommMs,
    bubbleMs,
    ops: scheduled.ops,
    chaosActive: chaosImpact.active,
    chaosBubbles: chaosImpact.bubbles,
  });
  const playback = buildPlayback(scheduled.paths, stepMs, options.frames ?? 36);
  const utilizationSeries = buildUtilizationSeries({
    stepMs,
    mfu,
    topo,
    activeRanks,
    exposedCommMs,
    chaosActive: chaosImpact.active,
  });

  const naiveExposedCommMs = preset.naiveStepMs * (1 - preset.naiveMfu) * 0.86;
  const beforeAfter = {
    naiveMfu: preset.naiveMfu,
    optimizedMfu: mfu,
    naiveStepMs: preset.naiveStepMs,
    optimizedStepMs: stepMs,
    naiveExposedCommMs,
    optimizedExposedCommMs: exposedCommMs,
    naiveCongestedLinks: Math.max(2, Math.round(topo.chips * 0.12)),
    optimizedCongestedLinks: telemetryLinks.filter((l) => l.status === 'congested').length,
  };
  const overlapMs = Math.max(0, scheduled.totalCommMs - exposedCommMs);
  const hfu = Math.min(0.99, mfu + overlapMs / Math.max(0.0001, stepMs));
  const breakdown = {
    computeUtil: mfu,
    commOverlap: Math.min(
      1,
      scheduled.totalCommMs > 0 ? overlapMs / scheduled.totalCommMs : 0.8,
    ),
    linkHeadroom: Math.max(
      0,
      1 - telemetryLinks.reduce((max, l) => Math.max(max, l.utilization), 0),
    ),
    memoryHeadroom: Math.max(0, 1 - hbm.peakGB / Math.max(1, hbm.capacityGB)),
  };
  const pareto = buildPareto({
    preset,
    topo,
    baseStepMs: stepMs,
    baseMfu: mfu,
    currentAlgorithm: algorithm,
  });

  // 5. Graph projection from Shardy-propagated tensor shardings.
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
          bytes: tensorByteSize(t.shape, t.dtype),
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
    source: options.source ?? preset.source,
  };

  const barrierBubbleNs = chaosImpact.active
    ? chaosImpact.barrierBubbleNs + bubbleMs * 1e6
    : bubbleMs * 1e6;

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
      barrierBubbleNs,
      pipelineBubblePct: (bubbleMs / Math.max(0.0001, stepMs)) * 100,
      chaosFaults: chaosImpact.faults.length,
    },
    breakdown,
    beforeAfter,
    hbm,
    links: telemetryLinks,
    collectives: scheduled.ops,
    gantt,
    playback,
    utilizationSeries,
    chaos: chaosImpact,
    pareto,
    scorecard: '',
    activeAxes: mesh.axes.filter((a) => a.size > 1).map((a) => a.name),
    disabledAxes,
  };
  result.perfetto = buildPerfetto(result);
  result.scorecard = buildScorecard(result);
  return result;
}

/** Re-exports used by consumers that only import from the engine entrypoint. */
export { propagateShardy, applyChaos };
export type { ShardyStep, ShardingDiffEntry, TensorSharding };
