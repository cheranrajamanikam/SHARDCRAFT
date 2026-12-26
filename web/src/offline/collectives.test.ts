import { describe, expect, it } from 'vitest';
import {
  ALL_ALGORITHMS,
  ALGORITHM_META,
  PRESETS,
  TOPOLOGIES,
  algorithmSupports,
  buildCollectivePlan,
  buildLinkAdjacency,
  findRoute,
  generateTopologyLinks,
  getPreset,
  getTopology,
  normalizeAlgorithm,
  normalizeTopologyId,
  resolveAlgorithm,
  simulateOffline,
} from './index';
import { chaosConfigFromPreset } from './chaos';

describe('offline collective routing', () => {
  it('finds deterministic routes that never traverse down links', () => {
    const topo = getTopology('nvl72');
    const links = generateTopologyLinks(topo);
    const adjacency = buildLinkAdjacency(links, topo.chips);
    const route = findRoute(links, adjacency, 0, 17);

    expect(route).not.toBeNull();
    expect(route!.linkIds.length).toBeGreaterThan(0);
    expect(route!.nodeIds[0]).toBe(0);
    expect(route!.nodeIds.at(-1)).toBe(17);
    for (const index of route!.linkIndices) {
      expect(links[index].status).not.toBe('down');
    }
    expect(findRoute(links, adjacency, 4, 4)).toEqual({ linkIds: [], linkIndices: [], nodeIds: [4] });
    expect(findRoute(links, adjacency, -1, 2)).toBeNull();
    expect(findRoute(links, adjacency, 0, topo.chips + 3)).toBeNull();

    const severed = links.map((l) => ({ ...l, status: 'down' as const }));
    expect(findRoute(severed, buildLinkAdjacency(severed, topo.chips), 0, 17)).toBeNull();
  });

  it('resolves algorithms that support each collective kind', () => {
    for (const topo of TOPOLOGIES) {
      for (const kind of ['AllReduce', 'AllGather', 'ReduceScatter', 'AllToAll', 'CollectivePermute'] as const) {
        const auto = resolveAlgorithm(kind, 'auto', topo);
        expect(algorithmSupports(auto, kind)).toBe(true);
        for (const algo of ALL_ALGORITHMS) {
          const resolved = resolveAlgorithm(kind, algo, topo);
          expect(algorithmSupports(resolved, kind)).toBe(true);
        }
      }
    }
    expect(normalizeAlgorithm('pat-allreduce')).toBe('pat');
    expect(normalizeAlgorithm('unknown-algo')).toBe('auto');
    expect(ALGORITHM_META.nvls.kinds).toContain('AllReduce');
  });

  it('plans collectives over generated links and respects disabled axes', () => {
    const preset = getPreset('llama-405b');
    const topo = getTopology('nvl72');
    const links = generateTopologyLinks(topo);
    const full = buildCollectivePlan({
      preset,
      mesh: preset.mesh,
      topo,
      links,
      algorithm: 'pat',
    });
    expect(full.ops.length).toBeGreaterThan(0);
    expect(full.paths.length).toBeGreaterThan(0);
    expect(full.activeRanks).toBe(preset.mesh.devices);
    const linkIds = new Set(links.map((l) => l.id));
    for (const path of full.paths) {
      expect(path.linkIds.length).toBeGreaterThan(0);
      for (const id of path.linkIds) expect(linkIds.has(id)).toBe(true);
      expect(path.nodeIds.length).toBeGreaterThanOrEqual(2);
    }
    for (const op of full.ops) {
      expect(op.ranks).toBe(preset.mesh.devices);
      expect(op.durationMs).toBeGreaterThan(0);
      expect(op.linkIds.length).toBeGreaterThan(0);
    }

    const gated = buildCollectivePlan({
      preset,
      mesh: preset.mesh,
      topo,
      links,
      algorithm: 'pat',
      disabledAxes: ['tensor'],
    });
    expect(gated.ops.length).toBeLessThan(full.ops.length);
    for (const op of gated.ops) {
      expect(op.axes).not.toContain('tensor');
    }
  });
});

describe('offline MFU calculation consistency', () => {
  it('keeps MFU derived metrics coherent across all 12 flagship workloads', () => {
    expect(PRESETS).toHaveLength(12);
    for (const preset of PRESETS) {
      const result = simulateOffline(preset.id, { topology: preset.topology });
      const { summary, breakdown, beforeAfter } = result;
      expect(summary.mfu).toBeGreaterThan(0.05);
      expect(summary.mfu).toBeLessThan(0.9);
      expect(summary.hfu).toBeGreaterThanOrEqual(summary.mfu);
      expect(summary.hfu).toBeLessThanOrEqual(0.99);
      expect(summary.computeMs).toBeCloseTo(summary.stepMs * summary.mfu, 6);
      expect(summary.effectiveTflops).toBeCloseTo(summary.peakTflops * summary.mfu, 4);
      expect(beforeAfter.optimizedMfu).toBeCloseTo(summary.mfu, 9);
      expect(beforeAfter.optimizedStepMs).toBeCloseTo(summary.stepMs, 9);
      expect(summary.exposedCommMs + summary.overlapMs).toBeLessThanOrEqual(summary.stepMs + 1e-6);
      expect(summary.pipelineBubblePct).toBeGreaterThanOrEqual(0);
      expect(summary.pipelineBubblePct).toBeLessThanOrEqual(100);

      expect(breakdown.computeUtil).toBeCloseTo(summary.mfu, 9);
      expect(breakdown.commOverlap).toBeGreaterThanOrEqual(0);
      expect(breakdown.commOverlap).toBeLessThanOrEqual(1);
      expect(breakdown.linkHeadroom).toBeGreaterThanOrEqual(0);
      expect(breakdown.linkHeadroom).toBeLessThanOrEqual(1);
      expect(breakdown.memoryHeadroom).toBeGreaterThanOrEqual(0);
      expect(breakdown.memoryHeadroom).toBeLessThanOrEqual(1);

      expect(result.links.length).toBeGreaterThan(0);
      expect(result.collectives.length).toBeGreaterThan(0);
      expect(result.gantt.ranks.length).toBeGreaterThan(0);
      expect(result.gantt.tasks.length).toBeGreaterThan(0);
      expect(result.playback.frames.length).toBeGreaterThan(0);
      expect(result.utilizationSeries.length).toBeGreaterThan(0);
      expect(result.hbm.peakGB).toBeGreaterThan(0);
      expect(result.scorecard).toContain('Architecture & MFU Scorecard');
      expect(result.perfetto).toBeTruthy();
    }
  });

  it('is deterministic for identical requests and across replay', () => {
    const a = simulateOffline('deepseek-moe', { topology: 'nvl72', algorithm: 'pairwise-alltoall' });
    const b = simulateOffline('deepseek-moe', { topology: 'nvl72', algorithm: 'pairwise-alltoall' });
    expect(b.summary).toEqual(a.summary);
    expect(b.collectives).toEqual(a.collectives);
    expect(b.links).toEqual(a.links);
    expect(b.gantt).toEqual(a.gantt);
    expect(b.breakdown).toEqual(a.breakdown);
  });

  it('normalizes topologies and preserves valid aliases', () => {
    for (const topo of TOPOLOGIES) {
      expect(normalizeTopologyId(topo.id)).toBe(topo.id);
      expect(getTopology(topo.id).chips).toBe(topo.chips);
    }
    const topo = getTopology('nvl72');
    expect(generateTopologyLinks(topo).length).toBeGreaterThan(topo.chips);
  });

  it('re-simulates with axis toggles and chaos, keeping MFU consistency', () => {
    const base = simulateOffline('llama-405b', { topology: 'nvl72', algorithm: 'pat' });
    const gated = simulateOffline('llama-405b', {
      topology: 'nvl72',
      algorithm: 'pat',
      disabledAxes: ['tensor'],
    });
    expect(gated.summary.mesh).not.toBe(base.summary.mesh);
    expect(gated.disabledAxes).toEqual(['tensor']);
    expect(gated.activeAxes).not.toContain('tensor');
    expect(gated.summary.ranks).toBeLessThan(base.summary.ranks);

    const failed = simulateOffline('llama-405b', {
      topology: 'nvl72',
      algorithm: 'pat',
      chaos: chaosConfigFromPreset('link-failure'),
    });
    expect(failed.chaos.active).toBe(true);
    expect(failed.summary.chaosFaults).toBeGreaterThan(0);
    expect(failed.summary.stepMs).toBeGreaterThan(base.summary.stepMs);
    expect(failed.summary.mfu).toBeLessThan(base.summary.mfu);
    expect(failed.links.some((l) => l.status === 'down')).toBe(true);
    expect(failed.summary.computeMs).toBeCloseTo(failed.summary.stepMs * failed.summary.mfu, 6);
  });

  it('builds a sorted Pareto frontier on every simulation', () => {
    const result = simulateOffline('deepseek-moe', {
      topology: 'nvl72',
      algorithm: 'pairwise-alltoall',
    });
    const runs = result.pareto;
    expect(runs.length).toBeGreaterThanOrEqual(2);
    for (let i = 1; i < runs.length; i++) {
      expect(runs[i].stepMs).toBeGreaterThanOrEqual(runs[i - 1].stepMs);
    }
    expect(runs.filter((r) => r.best)).toHaveLength(1);
    expect(runs[0].best).toBe(true);
    expect(runs.every((r) => r.mfu > 0 && r.mfu < 1)).toBe(true);
  });
});
