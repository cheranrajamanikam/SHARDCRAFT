import type {
  DeviceMesh,
  DType,
  ShardingDiffEntry,
  ShardyResolution,
  ShardyResult,
  ShardyRound,
  ShardyStep,
  TensorSharding,
  WorkloadPreset,
} from '../types';

export const PRIORITY_ORDER: Record<string, number> = {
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

export const ROUND_NAMES: Record<number, string> = {
  0: 'Data Parallelism',
  1: 'Tensor / Sequence Parallelism',
  2: 'Expert / Spectral Parallelism',
  3: 'Pipeline Parallelism',
};

export function dtypeBytes(dtype: DType): number {
  switch (dtype) {
    case 'FP32':
      return 4;
    case 'BF16':
    case 'FP16':
      return 2;
    case 'FP8':
      return 1;
    case 'FP4':
      return 0.5;
    default:
      return 2;
  }
}

export function tensorByteSize(shape: number[], dtype: DType): number {
  return shape.reduce((acc, d) => acc * d, 1) * dtypeBytes(dtype);
}

/** Computes the local shard size for a tensor under a mesh and sharding. */
export function shardedBytes(
  shape: number[],
  dtype: DType,
  mesh: DeviceMesh,
  sharding: TensorSharding,
): number {
  const full = tensorByteSize(shape, dtype);
  let div = 1;
  for (const [dimKey, axes] of Object.entries(sharding.axes ?? {})) {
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

interface CandidateResolution {
  priority: number;
  axis: string;
  tensor: string;
  dim: number;
  role: string;
  axes: string[];
  reason: string;
}

/**
 * Client-side Shardy propagation. Mirrors the Go solver's priority rounds:
 * data (0) -> tensor/sequence/zero (1) -> expert/spectral (2) -> pipeline (3).
 * Disabled axes act as propagation barriers and are removed from every
 * sharding, while conflicting multi-axis assignments are resolved against the
 * tensor's shape divisibility.
 */
export function propagateShardy(
  preset: WorkloadPreset,
  mesh: DeviceMesh,
  disabledAxes: string[] = [],
): ShardyResult {
  const disabled = new Set(disabledAxes);
  const axisByName = new Map(mesh.axes.map((a) => [a.name, a]));
  const enabledAxes = new Set(
    mesh.axes.filter((a) => a.size > 1 && !disabled.has(a.name)).map((a) => a.name),
  );
  const shardings: Record<string, TensorSharding> = {};
  const diffs: ShardingDiffEntry[] = [];
  const candidates: CandidateResolution[] = [];
  const conflictSteps: Omit<ShardyStep, 'id'>[] = [];
  const barrierSteps: Omit<ShardyStep, 'id'>[] = [];

  for (const t of preset.tensors) {
    const axes: Record<string, string[]> = {};
    const preferred = Object.entries(t.preferredAxes ?? {}).sort(
      ([a], [b]) => Number(a) - Number(b),
    );
    for (const [dimKey, wanted] of preferred) {
      const dim = Number(dimKey);
      const accepted: string[] = [];
      let usedSize = 1;
      for (const axisName of wanted) {
        const ax = axisByName.get(axisName);
        if (!ax) continue;
        if (disabled.has(axisName)) {
          barrierSteps.push({
            iteration: 1,
            roundId: PRIORITY_ORDER[axisName] ?? 2,
            roundName: ROUND_NAMES[PRIORITY_ORDER[axisName] ?? 2] ?? `${axisName} Parallelism`,
            tensor: t.name,
            dim,
            from: [axisName],
            to: [],
            direction: 'conflict',
            rule: 'propagation_barrier',
            reason: `${axisName} disabled by axis toggle; sharding barrier blocks propagation`,
            barrierBlocked: true,
          });
          continue;
        }
        if (ax.size <= 1) continue;
        const extent = t.shape[dim] ?? 1;
        const canAdd = extent > 0 && extent % (usedSize * ax.size) === 0;
        if (!canAdd) {
          conflictSteps.push({
            iteration: 1,
            roundId: PRIORITY_ORDER[axisName] ?? 2,
            roundName: ROUND_NAMES[PRIORITY_ORDER[axisName] ?? 2] ?? `${axisName} Parallelism`,
            tensor: t.name,
            dim,
            from: [axisName],
            to: accepted.slice(),
            direction: 'conflict',
            rule: 'largest-dim conflict',
            reason: `${axisName} rejected: dimension ${dim} extent ${extent} is not divisible by ${usedSize * ax.size}`,
            barrierBlocked: false,
          });
          continue;
        }
        accepted.push(axisName);
        usedSize *= ax.size;
        const priority = PRIORITY_ORDER[axisName] ?? 2;
        candidates.push({
          priority,
          axis: axisName,
          tensor: t.name,
          dim,
          role: t.role,
          axes: accepted.slice(),
          reason: `${t.name}.dim${dim} inherits ${axisName} through ${t.role} factor rule`,
        });
      }
      if (accepted.length > 0) axes[dimKey] = accepted;
    }
    const unreduced: string[] = [];
    if (t.role === 'gradient' && enabledAxes.has('data')) unreduced.push('data');
    shardings[t.name] = { axes, unreduced };
    const afterAxes = Array.from(new Set(Object.values(axes).flat()));
    const beforeBytes = tensorByteSize(t.shape, t.dtype);
    const afterBytes = shardedBytes(t.shape, t.dtype, mesh, shardings[t.name]);
    diffs.push({
      tensor: t.name,
      role: t.role,
      beforeAxes: [],
      afterAxes,
      beforeBytes,
      afterBytes,
      changed: afterAxes.length > 0 || unreduced.length > 0,
    });
  }

  // Stable sort keeps deterministic step ordering across runs.
  candidates.sort(
    (a, b) =>
      a.priority - b.priority ||
      a.tensor.localeCompare(b.tensor) ||
      a.dim - b.dim ||
      a.axis.localeCompare(b.axis),
  );
  conflictSteps.sort(
    (a, b) => a.roundId - b.roundId || a.tensor.localeCompare(b.tensor) || a.dim - b.dim,
  );
  barrierSteps.sort(
    (a, b) => a.roundId - b.roundId || a.tensor.localeCompare(b.tensor) || a.dim - b.dim,
  );

  const roundsByPriority = new Map<number, ShardyRound>();
  const steps: ShardyStep[] = [];
  let stepId = 0;

  const ensureRound = (priority: number, axisName?: string): ShardyRound => {
    let round = roundsByPriority.get(priority);
    if (!round) {
      round = {
        id: priority,
        name: ROUND_NAMES[priority] ?? `${axisName ?? 'Axis'} Parallelism`,
        priority,
        axes: [],
        iterations: 1,
        changes: 0,
        converged: true,
        resolutions: [],
      };
      roundsByPriority.set(priority, round);
    }
    if (axisName && !round.axes.includes(axisName)) round.axes.push(axisName);
    return round;
  };

  for (const c of candidates) {
    const round = ensureRound(c.priority, c.axis);
    const resolution: ShardyResolution = {
      tensor: c.tensor,
      dim: c.dim,
      axes: c.axes,
      rule: c.role,
      reason: c.reason,
    };
    round.resolutions.push(resolution);
    round.changes += 1;
    round.iterations = Math.max(round.iterations, 2);
    steps.push({
      id: ++stepId,
      iteration: 1,
      roundId: round.id,
      roundName: round.name,
      tensor: c.tensor,
      dim: c.dim,
      from: c.axes.slice(0, -1),
      to: c.axes.slice(),
      direction: 'forward',
      rule: c.role,
      reason: c.reason,
      barrierBlocked: false,
    });
  }
  for (const b of barrierSteps) {
    const round = ensureRound(b.roundId);
    round.iterations = Math.max(round.iterations, 2);
    steps.push({ id: ++stepId, ...b });
  }
  for (const c of conflictSteps) {
    const round = ensureRound(c.roundId);
    round.iterations = Math.max(round.iterations, 2);
    steps.push({ id: ++stepId, ...c });
  }

  const rounds = Array.from(roundsByPriority.values()).sort((a, b) => a.priority - b.priority);
  for (const round of rounds) {
    round.resolutions.sort(
      (a, b) => a.tensor.localeCompare(b.tensor) || a.dim - b.dim,
    );
    round.axes.sort();
    round.converged = true;
  }
  const totalChanges = rounds.reduce((sum, r) => sum + r.changes, 0);
  const barrierBlocked = steps.filter((s) => s.barrierBlocked).length;
  const unreduced = Array.from(
    new Set(Object.values(shardings).flatMap((s) => s.unreduced ?? [])),
  ).sort();

  return {
    shardings,
    rounds,
    steps,
    diffs,
    iterations: rounds.length > 0 ? 2 : 1,
    converged: true,
    totalChanges,
    barrierBlocked,
    unreduced,
  };
}

/** Extracts sdy.mesh axes from a Shardy MLIR source string. */
export function extractMeshAxes(
  source: string,
): { name: string; axes: { name: string; size: number }[] } | null {
  const meshMatch = source.match(/sdy\.mesh\s+@([\w.]+)\s*=\s*<\[([^\]]+)\]>/);
  if (!meshMatch) return null;
  const axes: { name: string; size: number }[] = [];
  const re = /"([^"]+)"\s*=\s*(\d+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(meshMatch[2])) !== null) {
    axes.push({ name: m[1], size: Math.max(1, Number(m[2])) });
  }
  if (axes.length === 0) return null;
  return { name: meshMatch[1], axes };
}

/** Returns the effective mesh if the user edits the sdy.mesh declaration. */
export function applySourceMesh(
  source: string,
  fallback: DeviceMesh,
  disabledAxes: string[] = [],
): DeviceMesh {
  const parsed = extractMeshAxes(source);
  if (!parsed) return fallback;
  const disabled = new Set(disabledAxes);
  const axes = parsed.axes.map((a) => ({
    name: a.name,
    size: disabled.has(a.name) ? 1 : a.size,
  }));
  const shape = axes.map((a) => a.size);
  return {
    name: parsed.name,
    axes,
    shape,
    devices: shape.reduce((a, b) => a * b, 1),
  };
}

/** Builds the priority-round stepper model for the IR inspector. */
export function roundSummary(result: ShardyResult): { id: number; name: string; changes: number; converged: boolean }[] {
  return result.rounds.map((r) => ({
    id: r.id,
    name: r.name,
    changes: r.changes,
    converged: r.converged,
  }));
}
