import type {
  ChaosConfig,
  ChaosImpact,
  ChaosPresetId,
  FaultSpec,
  LinkTelemetry,
  TopologySpec,
  WorkloadPreset,
} from '../types';

export interface ChaosPresetMeta {
  id: ChaosPresetId;
  name: string;
  description: string;
  accent: string;
}

export const CHAOS_PRESETS: ChaosPresetMeta[] = [
  {
    id: 'none',
    name: 'Healthy Fabric',
    description: 'No faults injected. Baseline deterministic schedule and link telemetry.',
    accent: '#B4F558',
  },
  {
    id: 'straggler',
    name: 'Straggler Rank',
    description: 'One rank slows by 2.5x and drags every barrier window into a cascading bubble.',
    accent: '#FF2E74',
  },
  {
    id: 'thermal-throttle',
    name: 'Thermal Throttle',
    description: 'A throttled chip runs at 60% throughput and degrades one incident fabric link.',
    accent: '#F59E0B',
  },
  {
    id: 'link-failure',
    name: 'Link Failure',
    description: 'One physical optical/NVLink link is killed; routes reconverge around the break.',
    accent: '#FF0F5B',
  },
  {
    id: 'moe-hot-expert',
    name: 'MoE Hot Expert',
    description: 'Zipf-1.3 token skew concentrates dispatch traffic on the hottest expert rank.',
    accent: '#F59E0B',
  },
];

const CHAOS_ALIASES: Record<string, ChaosPresetId> = {
  none: 'none',
  healthy: 'none',
  off: 'none',
  straggler: 'straggler',
  'slow-rank': 'straggler',
  'rank-straggler': 'straggler',
  'thermal-throttle': 'thermal-throttle',
  thermal: 'thermal-throttle',
  throttling: 'thermal-throttle',
  'link-failure': 'link-failure',
  'link-down': 'link-failure',
  'link-kill': 'link-failure',
  'link-throttle': 'link-failure',
  'degraded-link': 'link-failure',
  'moe-hot-expert': 'moe-hot-expert',
  moe: 'moe-hot-expert',
  'hot-expert': 'moe-hot-expert',
  'token-skew': 'moe-hot-expert',
  skew: 'moe-hot-expert',
};

export function normalizeChaosPreset(input: string | undefined | null): ChaosPresetId {
  const key = (input ?? 'none').trim().toLowerCase().replace(/[\s_]+/g, '-');
  return CHAOS_ALIASES[key] ?? 'none';
}

export const DEFAULT_CHAOS_CONFIG: ChaosConfig = {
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

export function mergeChaosConfig(partial?: Partial<ChaosConfig> | null): ChaosConfig {
  return { ...DEFAULT_CHAOS_CONFIG, ...(partial ?? {}) };
}

/** Expands a named chaos preset into a concrete toggle configuration. */
export function chaosConfigFromPreset(
  presetInput: string | undefined | null,
  base?: Partial<ChaosConfig>,
): ChaosConfig {
  const preset = normalizeChaosPreset(presetInput);
  const cfg = mergeChaosConfig(base);
  switch (preset) {
    case 'straggler':
      return { ...cfg, straggler: true, stragglerFactor: 2.5 };
    case 'thermal-throttle':
      return { ...cfg, thermalThrottle: true, thermalFactor: 0.6 };
    case 'link-failure':
      return { ...cfg, linkFailure: true };
    case 'moe-hot-expert':
      return { ...cfg, moeSkew: 1.3 };
    default:
      return cfg;
  }
}

/** Classifies an arbitrary config back to the closest named preset. */
export function classifyChaosPreset(cfg: ChaosConfig): ChaosPresetId {
  if (cfg.moeSkew > 0) return 'moe-hot-expert';
  if (cfg.straggler) return 'straggler';
  if (cfg.thermalThrottle) return 'thermal-throttle';
  if (cfg.linkFailure || cfg.degradedLink || cfg.killedRail) return 'link-failure';
  return 'none';
}

export function isChaosActive(cfg: ChaosConfig): boolean {
  return (
    cfg.straggler ||
    cfg.thermalThrottle ||
    cfg.linkFailure ||
    cfg.degradedLink ||
    cfg.killedRail ||
    cfg.moeSkew > 0
  );
}

export function resolveChaosConfig(
  input: Partial<ChaosConfig> | undefined,
  ctx: { links: LinkTelemetry[]; ranks: number },
): ChaosConfig {
  const cfg = mergeChaosConfig(input);
  const ranks = Math.max(1, ctx.ranks);
  cfg.stragglerRank = Math.max(0, Math.min(ranks - 1, Math.round(cfg.stragglerRank)));
  cfg.stragglerFactor = Math.max(1, Math.min(8, cfg.stragglerFactor));
  cfg.thermalFactor = Math.max(0.1, Math.min(1, cfg.thermalFactor));
  cfg.linkThrottle = Math.max(0.1, Math.min(1, cfg.linkThrottle));
  cfg.moeSkew = Math.max(0, Math.min(2.5, cfg.moeSkew));
  const linkIds = new Set(ctx.links.map((l) => l.id));
  const firstLink = ctx.links[0]?.id ?? '';
  if (!linkIds.has(cfg.failedLinkId)) {
    // Deterministic mid-fabric link pick.
    cfg.failedLinkId = ctx.links[Math.floor(ctx.links.length * 0.37)]?.id ?? firstLink;
  }
  if (!linkIds.has(cfg.degradedLinkId)) {
    cfg.degradedLinkId = ctx.links[Math.floor(ctx.links.length * 0.53)]?.id ?? firstLink;
  }
  return cfg;
}

export interface ChaosContext {
  topo: TopologySpec;
  links: LinkTelemetry[];
  ranks: number;
  preset: WorkloadPreset;
  seed?: number;
}

export interface ChaosApplication {
  config: ChaosConfig;
  preset: ChaosPresetId;
  active: boolean;
  faults: FaultSpec[];
  /** Link list with chaos state (down / throttled / congested) applied. */
  links: LinkTelemetry[];
  affectedLinkIds: string[];
  /** Multiplier applied to the deterministic step time (>1 is slower). */
  stepPenalty: number;
  mfuBefore: number;
  mfuAfter: number;
  stepBeforeMs: number;
  stepAfterMs: number;
  barrierBubbleNs: number;
  cascadingRanks: number[];
  bubbles: ChaosImpact['bubbles'];
  hotExpertPct?: number;
}

function incidentLinks(links: LinkTelemetry[], rank: number, ranks: number, topo: TopologySpec): LinkTelemetry[] {
  const deviceIndex = Math.max(
    0,
    Math.min(topo.chips - 1, Math.floor(((rank + 0.5) * topo.chips) / Math.max(1, ranks))),
  );
  return links.filter((l) => l.srcIndex === deviceIndex || l.dstIndex === deviceIndex);
}

/**
 * Deterministic browser-side chaos fallback. Mirrors the Go chaos presets and
 * manual fault toggles, mutates link telemetry, and returns timing penalties
 * plus barrier bubbles used by the Gantt, 3D scene, and scorecard.
 */
export function applyChaos(
  configInput: Partial<ChaosConfig> | undefined,
  ctx: ChaosContext,
): ChaosApplication {
  const config = resolveChaosConfig(configInput, { links: ctx.links, ranks: ctx.ranks });
  const preset = classifyChaosPreset(config);
  const active = isChaosActive(config);
  const links = ctx.links.map((l) => ({ ...l }));
  const byId = new Map(links.map((l) => [l.id, l]));
  const faults: FaultSpec[] = [];
  const affectedLinkIds = new Set<string>();
  const bubbles: ChaosImpact['bubbles'] = [];
  let stepPenalty = 1;
  let barrierBubbleNs = 0;
  let hotExpertPct: number | undefined;

  if (config.straggler) {
    const factor = config.stragglerFactor;
    const penalty = 1 + (factor - 1) * 0.17;
    stepPenalty *= penalty;
    const stallNs = Math.max(1000, (factor - 1) * 180_000);
    barrierBubbleNs += stallNs;
    faults.push({
      id: 'fault-straggler',
      kind: 'straggler',
      target: `rank-${config.stragglerRank}`,
      rank: config.stragglerRank,
      factor,
      delayNs: stallNs,
      description: `Rank ${config.stragglerRank} runs ${factor.toFixed(1)}x slower; barrier waits propagate to every peer.`,
    });
    bubbles.push({
      rank: config.stragglerRank,
      stallNs,
      cause: `rank ${config.stragglerRank} straggler ${factor.toFixed(1)}x`,
      cascaded: false,
    });
  }

  if (config.thermalThrottle) {
    const factor = config.thermalFactor;
    const penalty = 1 + (1 / Math.max(0.1, factor) - 1) * 0.14;
    stepPenalty *= penalty;
    const stallNs = Math.max(500, (1 / Math.max(0.1, factor) - 1) * 90_000);
    barrierBubbleNs += stallNs;
    const rank = config.straggler ? (config.stragglerRank + 3) % Math.max(1, ctx.ranks) : config.stragglerRank;
    const incident = incidentLinks(links, rank, ctx.ranks, ctx.topo);
    const degraded = incident[Math.min(1, incident.length - 1)];
    if (degraded) {
      degraded.status = 'throttled';
      degraded.utilization = Math.min(1, degraded.utilization * 0.6 + 0.35);
      degraded.congestion = 0.82;
      degraded.fault = 'thermal_throttle';
      degraded.bandwidthGBs = degraded.bandwidthGBs * factor;
      affectedLinkIds.add(degraded.id);
    }
    faults.push({
      id: 'fault-thermal',
      kind: 'thermal_throttle',
      target: `rank-${rank}`,
      rank,
      factor,
      delayNs: stallNs,
      description: `Chip on rank ${rank} thermally throttles to ${(factor * 100).toFixed(0)}% throughput${degraded ? ` and degrades link ${degraded.id}` : ''}.`,
    });
    bubbles.push({
      rank,
      stallNs,
      cause: `thermal throttle ${(factor * 100).toFixed(0)}%`,
      cascaded: false,
    });
  }

  if (config.linkFailure) {
    const link = byId.get(config.failedLinkId);
    if (link) {
      link.status = 'down';
      link.utilization = 0;
      link.congestion = 1;
      link.fault = 'link_failure';
      affectedLinkIds.add(link.id);
      stepPenalty *= 1.13;
      barrierBubbleNs += 48_000;
      faults.push({
        id: 'fault-link-down',
        kind: 'link_failure',
        target: `${link.id} (${link.src} -> ${link.dst})`,
        factor: 0,
        delayNs: 48_000,
        description: `Link ${link.id} between ${link.src} and ${link.dst} is down; collectives reconverge on longer paths.`,
      });
      const rank = Math.max(0, Math.min(ctx.ranks - 1, Math.round(((link.srcIndex + 0.5) * ctx.ranks) / ctx.topo.chips)));
      bubbles.push({ rank, stallNs: 48_000, cause: `link ${link.id} down`, cascaded: true });
    }
  }

  if (config.degradedLink) {
    const link = byId.get(config.degradedLinkId);
    if (link && link.status !== 'down') {
      link.status = 'throttled';
      link.fault = 'link_throttle';
      link.bandwidthGBs = link.bandwidthGBs * config.linkThrottle;
      link.utilization = Math.min(1, Math.max(0.78, link.utilization * 0.55 + 0.42));
      link.congestion = Math.min(1, Math.max(0.7, 1 - config.linkThrottle * 0.35));
      affectedLinkIds.add(link.id);
      stepPenalty *= 1.07;
      barrierBubbleNs += 26_000;
      faults.push({
        id: 'fault-link-throttle',
        kind: 'link_throttle',
        target: `${link.id} (${link.src} -> ${link.dst})`,
        factor: config.linkThrottle,
        delayNs: 26_000,
        description: `Link ${link.id} throttled to ${(config.linkThrottle * 100).toFixed(0)}% bandwidth; queued packets cascade congestion.`,
      });
      const rank = Math.max(0, Math.min(ctx.ranks - 1, Math.round(((link.dstIndex + 0.5) * ctx.ranks) / ctx.topo.chips)));
      bubbles.push({ rank, stallNs: 26_000, cause: `link ${link.id} throttled`, cascaded: true });
    }
  }

  if (config.killedRail) {
    const victim = Math.max(0, Math.min(ctx.ranks - 1, config.stragglerRank));
    const incident = incidentLinks(links, victim, ctx.ranks, ctx.topo);
    for (const l of incident) {
      l.status = 'down';
      l.utilization = 0;
      l.congestion = 1;
      l.fault = 'rail_killed';
      affectedLinkIds.add(l.id);
    }
    if (incident.length > 0) {
      stepPenalty *= 1.16;
      barrierBubbleNs += 62_000;
      faults.push({
        id: 'fault-rail-kill',
        kind: 'link_failure',
        target: `rail@rank-${victim} (${incident.length} links)`,
        rank: victim,
        factor: 0,
        delayNs: 62_000,
        description: `Switch rail for rank ${victim} is killed, taking ${incident.length} incident links offline.`,
      });
      bubbles.push({
        rank: victim,
        stallNs: 62_000,
        cause: `rail kill · ${incident.length} links`,
        cascaded: true,
      });
    }
  }

  if (config.moeSkew > 0) {
    const skew = config.moeSkew;
    const share = Math.min(0.82, 0.3 + (skew / 1.3) * 0.16);
    hotExpertPct = share * 100;
    stepPenalty *= 1 + skew * 0.29;
    barrierBubbleNs += 75_000 * skew;
    const victim = Math.max(0, Math.min(ctx.ranks - 1, config.stragglerRank));
    const incident = incidentLinks(links, victim, ctx.ranks, ctx.topo).slice(0, 3);
    for (const l of incident) {
      if (l.status === 'down') continue;
      l.status = 'congested';
      l.utilization = Math.min(1, Math.max(0.86, l.utilization * 0.5 + 0.48));
      l.congestion = Math.min(1, 0.72 + skew * 0.12);
      l.fault = 'hot_expert';
      affectedLinkIds.add(l.id);
    }
    faults.push({
      id: 'fault-hot-expert',
      kind: 'moe_hot_expert',
      target: `rank-${victim} · top expert`,
      rank: victim,
      factor: 1 + skew,
      delayNs: 75_000 * skew,
      description: `Zipf(${skew.toFixed(1)}) routing concentrates ${share * 100 >= 44 && share * 100 <= 47 ? '46' : (share * 100).toFixed(0)}% of dispatch tokens on the hottest expert rank.`,
    });
    bubbles.push({
      rank: victim,
      stallNs: 75_000 * skew,
      cause: `hot expert ${share * 100 >= 44 && share * 100 <= 47 ? '46' : (share * 100).toFixed(0)}% skew`,
      cascaded: true,
    });
  }

  const cascadingRanks: number[] = [];
  if (active) {
    const shown = Math.min(ctx.ranks, 256);
    for (let r = 0; r < shown; r++) cascadingRanks.push(r);
    // Tag cascading bubbles on two peer ranks so the Gantt shows ripple spread.
    const first = bubbles[0];
    if (first && ctx.ranks > 2) {
      const peerA = (first.rank + 1) % ctx.ranks;
      const peerB = (first.rank + Math.max(1, Math.floor(ctx.ranks / 2))) % ctx.ranks;
      for (const peer of [peerA, peerB]) {
        if (peer === first.rank) continue;
        bubbles.push({
          rank: peer,
          stallNs: Math.max(400, first.stallNs * 0.62),
          cause: `barrier wait on rank ${first.rank}`,
          cascaded: true,
        });
      }
    }
  }

  return {
    config,
    preset,
    active,
    faults,
    links,
    affectedLinkIds: Array.from(affectedLinkIds),
    stepPenalty,
    mfuBefore: 0,
    mfuAfter: 0,
    stepBeforeMs: 0,
    stepAfterMs: 0,
    barrierBubbleNs,
    cascadingRanks,
    bubbles,
    hotExpertPct,
  };
}

/** Computes the human-readable chaos impact once baseline timings are known. */
export function finalizeChaosImpact(
  app: ChaosApplication,
  baseline: { mfu: number; stepMs: number },
): ChaosImpact {
  const active = app.active && app.faults.length > 0;
  const stepAfterMs = active ? baseline.stepMs * app.stepPenalty : baseline.stepMs;
  const mfuAfter = active ? Math.max(0.03, Math.min(0.95, baseline.mfu / app.stepPenalty)) : baseline.mfu;
  return {
    active,
    preset: app.preset,
    faults: app.faults,
    mfuBefore: baseline.mfu,
    mfuAfter,
    stepBeforeMs: baseline.stepMs,
    stepAfterMs,
    barrierBubbleNs: active ? app.barrierBubbleNs : 0,
    cascadingRanks: active ? app.cascadingRanks : [],
    bubbles: active ? app.bubbles : [],
    hotExpertPct: active ? app.hotExpertPct : undefined,
  };
}

export function describeChaosPreset(preset: ChaosPresetId): ChaosPresetMeta {
  return CHAOS_PRESETS.find((p) => p.id === preset) ?? CHAOS_PRESETS[0];
}
