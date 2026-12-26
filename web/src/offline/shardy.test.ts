import { describe, expect, it } from 'vitest';
import {
  ROUND_NAMES,
  applySourceMesh,
  dtypeBytes,
  extractMeshAxes,
  getPreset,
  propagateShardy,
  roundSummary,
  shardedBytes,
  tensorByteSize,
} from './index';
import type { DeviceMesh } from '../types';

function makeMesh(axes: [string, number][]): DeviceMesh {
  return {
    name: 'test-mesh',
    axes: axes.map(([name, size]) => ({ name, size })),
    shape: axes.map(([, size]) => size),
    devices: axes.reduce((acc, [, size]) => acc * size, 1),
  };
}

describe('offline Shardy propagation', () => {
  it('computes dtype widths and tensor byte sizes', () => {
    expect(dtypeBytes('FP32')).toBe(4);
    expect(dtypeBytes('BF16')).toBe(2);
    expect(dtypeBytes('FP8')).toBe(1);
    expect(dtypeBytes('FP4')).toBe(0.5);
    expect(tensorByteSize([2, 3, 4], 'BF16')).toBe(48);
  });

  it('shards tensor storage only across divisible mesh extents', () => {
    const mesh = makeMesh([
      ['data', 4],
      ['tensor', 8],
    ]);
    const shape = [64, 8192, 16384];
    expect(
      shardedBytes(shape, 'BF16', mesh, { axes: { '0': ['data'], '1': ['tensor'] } }),
    ).toBe(tensorByteSize(shape, 'BF16') / 32);
    // Non-divisible dimension must not divide the local shard.
    expect(
      shardedBytes([6, 8], 'BF16', mesh, { axes: { '0': ['tensor'] } }),
    ).toBe(tensorByteSize([6, 8], 'BF16'));
  });

  it('propagates shardings in deterministic priority order', () => {
    const preset = getPreset('llama-405b');
    const mesh = preset.mesh;
    const first = propagateShardy(preset, mesh);
    const second = propagateShardy(preset, mesh);

    expect(second).toEqual(first);
    expect(first.converged).toBe(true);
    expect(first.rounds.length).toBeGreaterThan(0);
    for (let i = 1; i < first.rounds.length; i++) {
      expect(first.rounds[i].priority).toBeGreaterThanOrEqual(first.rounds[i - 1].priority);
    }
    expect(first.rounds.every((r) => r.id === r.priority)).toBe(true);
    expect(first.rounds.map((r) => r.priority)).toContain(0);
    expect(first.totalChanges).toBe(first.rounds.reduce((sum, r) => sum + r.changes, 0));
    expect(first.diffs.length).toBe(preset.tensors.length);
    expect(first.shardings.hidden?.axes['0']).toContain('data');
    expect(first.shardings.hidden?.axes['1']).toContain('tensor');
  });

  it('treats disabled axes as propagation barriers and removes their sharding', () => {
    const preset = getPreset('llama-405b');
    const mesh = makeMesh([
      ['data', 2],
      ['tensor', 4],
      ['pipeline', 2],
    ]);
    const baseline = propagateShardy(preset, mesh);
    const gated = propagateShardy(preset, mesh, ['data']);

    expect(baseline.barrierBlocked).toBe(0);
    expect(gated.barrierBlocked).toBeGreaterThan(0);
    expect(gated.steps.some((s) => s.barrierBlocked && s.rule === 'propagation_barrier')).toBe(true);
    expect(gated.shardings.hidden?.axes['0'] ?? []).not.toContain('data');
    expect(gated.totalChanges).toBeGreaterThan(0);
    expect(Object.values(gated.shardings).every((s) => !Object.values(s.axes).flat().includes('data'))).toBe(true);

    const zero = getPreset('fsdp-zero3');
    const zeroBaseline = propagateShardy(zero, zero.mesh);
    const zeroGated = propagateShardy(zero, zero.mesh, ['data']);
    expect(zeroBaseline.unreduced).toContain('data');
    expect(zeroGated.unreduced).not.toContain('data');
    expect(zeroGated.barrierBlocked).toBeGreaterThan(zeroBaseline.barrierBlocked);
  });

  it('extracts and applies edited sdy.mesh source with axis overrides', () => {
    const source = 'sdy.mesh @edited_mesh = <["data"=4, "tensor"=8, "pipeline"=2]>';
    expect(extractMeshAxes(source)).toEqual({
      name: 'edited_mesh',
      axes: [
        { name: 'data', size: 4 },
        { name: 'tensor', size: 8 },
        { name: 'pipeline', size: 2 },
      ],
    });
    const fallback = makeMesh([['data', 1]]);
    const edited = applySourceMesh(source, fallback, ['tensor']);
    expect(edited.name).toBe('edited_mesh');
    expect(edited.axes).toEqual([
      { name: 'data', size: 4 },
      { name: 'tensor', size: 1 },
      { name: 'pipeline', size: 2 },
    ]);
    expect(edited.devices).toBe(8);
    expect(applySourceMesh('not mlir', fallback, ['data'])).toBe(fallback);
  });

  it('summarizes priority rounds for the IR stepper', () => {
    const preset = getPreset('deepseek-moe');
    const result = propagateShardy(preset, preset.mesh);
    const summary = roundSummary(result);
    expect(summary.length).toBe(result.rounds.length);
    for (const round of summary) {
      expect(round.name).toBe(ROUND_NAMES[round.id] ?? round.name);
      expect(round.converged).toBe(true);
      expect(round.changes).toBeGreaterThanOrEqual(0);
    }
  });
});
