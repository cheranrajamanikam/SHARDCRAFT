import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { ShardyEditor, buildShardyIr } from './ShardyEditor';
import { ShardyRounds } from './ShardyRounds';
import { HbmBar } from './HbmBar';
import { PRESETS, simulateOffline } from '../offline';
import type { HbmBreakdown, ShardyResult } from '../types';

const result = simulateOffline('llama-405b', { topology: 'nvl72', algorithm: 'pat' });
const shardy = result.shardy;
const llama = PRESETS.find((p) => p.id === 'llama-405b')!;

describe('Shardy IR editor', () => {
  it('builds a StableHLO/Shardy listing from rounds, tensors, and shardings', () => {
    const ir = buildShardyIr(result);
    const lines = ir.split('\n');
    expect(lines[0]).toBe('// SHARDCRAFT - Shardy propagation IR');
    expect(lines[1]).toContain('preset: llama-405b | mesh: data=2 x tensor=4 x pipeline=2');
    expect(lines[2]).toContain(
      `rounds: ${shardy.rounds.length} | changes: ${shardy.totalChanges} | converged: ${shardy.converged} | iterations: ${shardy.iterations}`,
    );
    expect(ir).toContain('sdy.mesh @mesh = <["data"=2, "tensor"=4, "pipeline"=2]>');
    expect(ir).toContain('module @shardcraft {');
    expect(ir).toContain('func.func @forward_step(');
    expect(ir).toContain('return');

    for (const round of shardy.rounds) {
      expect(ir).toContain(
        `// Round ${round.id} - ${round.name} (priority ${round.priority}) | axes: ${
          round.axes.length > 0 ? round.axes.join(', ') : 'none'
        } | ${round.changes} change${round.changes === 1 ? '' : 's'}`,
      );
    }

    expect(ir.match(/sdy\.sharding_constraint/g)).toHaveLength(llama.tensors.length);
    for (const tensor of llama.tensors) {
      const varName = `%${tensor.name.replace(/[^a-zA-Z0-9_]/g, '_')}`;
      expect(ir).toContain(`${varName} = sdy.sharding_constraint`);
      expect(ir).toContain(`tensor<${tensor.shape.join('x')}x${tensor.dtype.toLowerCase()}>`);
    }
    expect(ir).not.toContain('propagation barrier');
    expect(ir).not.toContain('unreduced={');

    const firstTensor = llama.tensors[0];
    const firstSharding = shardy.shardings[firstTensor.name] ?? { axes: {} };
    const custom: ShardyResult = {
      ...shardy,
      barrierBlocked: 2,
      shardings: {
        ...shardy.shardings,
        [firstTensor.name]: { ...firstSharding, unreduced: ['data'] },
      },
    };
    const customIr = buildShardyIr({ ...result, shardy: custom });
    expect(customIr).toContain('// propagation barrier: 2 blocked resolution(s) due to disabled axes');
    expect(customIr).toContain(', unreduced={data}');
  });

  it('renders the synchronized textarea, line-numbered highlight layer, and footer stats', () => {
    const ir = buildShardyIr(result);
    const lineCount = ir.split('\n').length;
    render(<ShardyEditor result={result} />);

    const panel = screen.getByTestId('shardy-editor');
    expect(panel).toHaveAccessibleName('Shardy IR editor');
    expect(within(panel).getByText('Shardy Propagation IR')).toBeInTheDocument();
    expect(within(panel).getByText(/editable/)).toBeInTheDocument();

    const textarea = within(panel).getByTestId('shardy-textarea');
    expect(textarea).toHaveAccessibleName('Shardy sdy.mesh and sharding interactive code editor');
    expect(textarea).toHaveValue(ir);
    expect(textarea).toHaveAttribute('spellcheck', 'false');
    expect(textarea).toHaveAttribute('wrap', 'off');

    const pre = panel.querySelector('pre')!;
    expect(pre).toHaveAttribute('aria-hidden', 'true');
    expect(pre.children).toHaveLength(lineCount);
    expect(pre.children[0].textContent).toContain('1');
    expect(pre.children[0].textContent).toContain('// SHARDCRAFT - Shardy propagation IR');
    expect(pre.children[0].querySelector('span.italic')).toHaveTextContent('// SHARDCRAFT - Shardy propagation IR');
    expect(pre.textContent).toContain(`Round ${shardy.rounds[0].id} - ${shardy.rounds[0].name}`);

    for (const term of [
      `${shardy.rounds.length} priority rounds`,
      `${shardy.steps.length} propagation steps`,
      `${shardy.totalChanges} axis changes`,
      `${shardy.unreduced.length} unreduced dims`,
      `${lineCount} lines`,
    ]) {
      expect(panel.textContent?.replace(/\s+/g, ' ')).toContain(term);
    }
    expect(panel).toHaveTextContent(shardy.converged ? 'converged' : 'iterating');

    const reset = within(panel).getByRole('button', { name: 'Reset IR' });
    expect(reset).toBeDisabled();
    expect(within(panel).getByRole('button', { name: 'Copy IR' })).toBeEnabled();

    const nonConverged = { ...result, shardy: { ...shardy, converged: false } };
    const second = render(<ShardyEditor result={nonConverged} />);
    expect(second.container).toHaveTextContent('iterating');
  });

  it('tracks edits, resets to generated IR, and copies the active buffer to the clipboard', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });

    render(<ShardyEditor result={result} />);
    const panel = screen.getByTestId('shardy-editor');
    const textarea = within(panel).getByTestId('shardy-textarea');
    const generated = buildShardyIr(result);

    expect(within(panel).queryByText('edited')).not.toBeInTheDocument();
    const customIr = `${generated}\n// local experiment`;
    fireEvent.change(textarea, { target: { value: customIr } });
    expect(textarea).toHaveValue(customIr);
    expect(within(panel).getByText('edited')).toBeInTheDocument();
    expect(within(panel).getByRole('button', { name: 'Reset IR' })).toBeEnabled();

    fireEvent.click(within(panel).getByRole('button', { name: 'Copy IR' }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(customIr));
    await waitFor(() => expect(within(panel).getByRole('button', { name: 'Copied' })).toBeEnabled());

    fireEvent.click(within(panel).getByRole('button', { name: 'Reset IR' }));
    expect(textarea).toHaveValue(generated);
    expect(within(panel).queryByText('edited')).not.toBeInTheDocument();
    expect(within(panel).getByRole('button', { name: 'Reset IR' })).toBeDisabled();
    expect(within(panel).getByRole('button', { name: 'Copy IR' })).toBeInTheDocument();

    writeText.mockRejectedValueOnce(new Error('clipboard denied'));
    fireEvent.click(within(panel).getByRole('button', { name: 'Copy IR' }));
    await waitFor(() => expect(writeText).toHaveBeenLastCalledWith(generated));
    await waitFor(() => expect(within(panel).getByText('Copied')).toBeInTheDocument());
  });

  it('re-syncs generated IR and clears dirty state when the simulation changes', () => {
    const { rerender } = render(<ShardyEditor result={result} />);
    const textarea = screen.getByTestId('shardy-textarea');
    fireEvent.change(textarea, { target: { value: 'stale local IR' } });
    expect(screen.getByText('edited')).toBeInTheDocument();

    const deepseek = simulateOffline('deepseek-moe', { topology: 'nvl72', algorithm: 'pat' });
    rerender(<ShardyEditor result={deepseek} />);
    expect(screen.getByTestId('shardy-textarea')).toHaveValue(buildShardyIr(deepseek));
    expect(screen.queryByText('edited')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reset IR' })).toBeDisabled();
  });
});

describe('Shardy priority round stepper', () => {
  const labels = ['Data', 'Tensor', 'Expert', 'Pipeline'];

  it('steps through priorities 0-3, showing axes, resolutions, and footer counters', () => {
    render(<ShardyRounds shardy={shardy} />);
    const panel = screen.getByTestId('shardy-rounds');
    expect(panel).toHaveAccessibleName('Shardy priority rounds');
    expect(within(panel).getByText('Propagation Schedule')).toBeInTheDocument();
    expect(within(panel).getByText('Priority Rounds 0–3')).toBeInTheDocument();
    expect(panel).toHaveTextContent(`${shardy.iterations} iters`);

    const stepper = within(panel).getByRole('list', { name: 'Priority rounds' });
    expect(within(stepper).getAllByRole('listitem')).toHaveLength(4);

    const firstActive = [0, 1, 2, 3].find((priority) =>
      shardy.rounds.some((round) => round.priority === priority && round.axes.length > 0),
    ) ?? shardy.rounds[0]?.priority ?? 0;

    for (const priority of [0, 1, 2, 3]) {
      const round = shardy.rounds.find((entry) => entry.priority === priority);
      const label = round?.name ?? labels[priority];
      const button = within(stepper).getByRole('button', { name: `Round ${priority}: ${label}` });
      expect(button).toHaveAttribute('aria-pressed', String(priority === firstActive));
      expect(button).toHaveTextContent(round ? `${round.changes} chg` : 'idle');
      expect(button).toHaveTextContent(labels[priority]);
    }

    for (const priority of [0, 1, 2, 3]) {
      const round = shardy.rounds.find((entry) => entry.priority === priority) ?? null;
      const label = labels[priority];
      fireEvent.click(
        within(stepper).getByRole('button', {
          name: `Round ${priority}: ${round?.name ?? label}`,
        }),
      );
      expect(
        within(stepper).getByRole('button', {
          name: `Round ${priority}: ${round?.name ?? label}`,
        }),
      ).toHaveAttribute('aria-pressed', 'true');
      expect(within(panel).getByText(`Round ${priority}`)).toBeInTheDocument();

      if (round) {
        expect(panel).toHaveTextContent(round.name);
        if (round.axes.length > 0) {
          for (const axis of round.axes) {
            expect(within(panel).getAllByText(`[${axis}]`).length).toBeGreaterThan(0);
          }
        } else {
          expect(within(panel).getByText('no mesh axes assigned')).toBeInTheDocument();
        }
        if (round.resolutions.length > 0) {
          const list = panel.querySelector('ul')!;
          expect(within(list).getAllByRole('listitem')).toHaveLength(round.resolutions.length);
          for (const res of round.resolutions) {
            const item = within(list).getByText((_content, element) => {
              if (element?.tagName !== 'LI') return false;
              const text = element.textContent ?? '';
              return (
                text.includes(res.tensor) &&
                text.includes(`dim ${res.dim}`) &&
                text.includes(`${res.rule} — ${res.reason}`)
              );
            });
            if (res.axes.length > 0) {
              for (const axis of res.axes) {
                expect(within(item).getAllByText(new RegExp(`\\[${axis}\\]`)).length).toBeGreaterThan(0);
              }
            } else {
              expect(within(item).getByText('replicated')).toBeInTheDocument();
            }
          }
        } else {
          expect(
            within(panel).getByText('No axes resolved in this priority round for the current mesh.'),
          ).toBeInTheDocument();
        }
      } else {
        expect(panel).toHaveTextContent(`${label} Parallelism`);
        expect(within(panel).getByText('no mesh axes assigned')).toBeInTheDocument();
        expect(
          within(panel).getByText('No axes resolved in this priority round for the current mesh.'),
        ).toBeInTheDocument();
      }
    }

    expect(panel).toHaveTextContent(`${shardy.totalChanges} total changes`);
    expect(panel).toHaveTextContent(`${shardy.steps.length} propagation steps`);
    expect(panel).toHaveTextContent(
      shardy.barrierBlocked > 0 ? `${shardy.barrierBlocked} barrier-blocked` : '0 barriers',
    );
  });

  it('renders idle slots, non-converged styling, and barrier warnings for an empty result', () => {
    const empty: ShardyResult = {
      ...shardy,
      rounds: [],
      steps: [],
      totalChanges: 0,
      unreduced: [],
      barrierBlocked: 3,
      iterations: 5,
      converged: false,
    };
    const { rerender } = render(<ShardyRounds shardy={empty} />);
    const panel = screen.getByTestId('shardy-rounds');
    expect(panel).toHaveTextContent('5 iters');
    expect(within(panel).getByText('Data Parallelism')).toBeInTheDocument();
    expect(within(panel).getByText('no mesh axes assigned')).toBeInTheDocument();
    expect(
      within(panel).getByText('No axes resolved in this priority round for the current mesh.'),
    ).toBeInTheDocument();
    expect(panel).toHaveTextContent('0 total changes');
    expect(panel).toHaveTextContent('0 propagation steps');
    expect(panel).toHaveTextContent('3 barrier-blocked');
    expect(within(panel).queryByText('0 barriers')).not.toBeInTheDocument();

    for (const [priority, label] of labels.entries()) {
      const button = within(panel).getByRole('button', { name: `Round ${priority}: ${label}` });
      expect(button).toHaveTextContent('idle');
      expect(button).toHaveAttribute('aria-pressed', String(priority === 0));
    }

    fireEvent.click(within(panel).getByRole('button', { name: 'Round 3: Pipeline' }));
    expect(within(panel).getByRole('button', { name: 'Round 3: Pipeline' })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    expect(within(panel).getByText('Pipeline Parallelism')).toBeInTheDocument();

    rerender(<ShardyRounds shardy={shardy} />);
    expect(within(panel).getByRole('button', { name: /^Round 3:/ })).toHaveAttribute(
      'aria-pressed',
      'false',
    );
    const firstActive = [0, 1, 2, 3].find((priority) =>
      shardy.rounds.some((round) => round.priority === priority && round.axes.length > 0),
    ) ?? 0;
    expect(
      within(panel).getByRole('button', { name: new RegExp(`^Round ${firstActive}:`) }),
    ).toHaveAttribute('aria-pressed', 'true');
  });
});

describe('Per-chip HBM stacked bar', () => {
  const hbm = result.hbm;

  it('renders the stacked allocation, legend rows, OOM threshold, and rank switcher', () => {
    render(<HbmBar hbm={hbm} />);
    const panel = screen.getByTestId('hbm-bar');
    expect(panel).toHaveAccessibleName('Per-chip HBM memory stacked bar');
    expect(within(panel).getByText('Memory Budget')).toBeInTheDocument();
    expect(within(panel).getByText('Per-Chip HBM Stacked Bar')).toBeInTheDocument();

    const chip0 = hbm.perRank[0];
    const chip4 = hbm.perRank[4];
    const values = {
      weights: chip0.weightsGB,
      activations: chip0.activationsGB,
      kv: chip0.kvCacheGB,
      optimizer: chip0.optimizerGB,
    };
    const total = values.weights + values.activations + values.kv + values.optimizer;
    const capacity = hbm.capacityGB;
    const scaleMax = Math.max(capacity * 1.04, total * 1.02);
    const utilization = (total / capacity) * 100;
    const over = total > capacity;

    expect(within(panel).getByText(over || hbm.oom ? 'OOM risk' : 'Fits in HBM')).toBeInTheDocument();
    expect(within(panel).getByText(`Rank ${chip0.rank} allocation`)).toBeInTheDocument();
    expect(panel.textContent).toContain(`${total.toFixed(1)} GB`);
    expect(panel.textContent).toContain(`/ ${capacity.toFixed(0)} GB · ${utilization.toFixed(0)}%`);

    const bar = within(panel).getByRole('img', {
      name: `Stacked HBM usage: weights ${values.weights.toFixed(1)} GB, activations ${values.activations.toFixed(
        1,
      )} GB, KV cache ${values.kv.toFixed(1)} GB, optimizer ${values.optimizer.toFixed(1)} GB, capacity ${capacity.toFixed(0)} GB`,
    });
    for (const [label, value] of [
      ['Weights', values.weights],
      ['Activations', values.activations],
      ['KV-Cache', values.kv],
      ['Optimizer', values.optimizer],
    ] as const) {
      const segment = within(bar).getByTitle(`${label}: ${value.toFixed(2)} GB`);
      expect(segment.style.width).toBe(`${(value / total) * 100}%`);
    }

    const legendShapes = Array.from(panel.querySelectorAll('[data-legend-shape]')).map((el) =>
      el.getAttribute('data-legend-shape'),
    );
    expect(legendShapes).toEqual(['square', 'circle', 'diamond', 'triangle']);

    for (const [label, value] of [
      ['Weights', values.weights],
      ['Activations', values.activations],
      ['KV-Cache', values.kv],
      ['Optimizer', values.optimizer],
    ] as const) {
      expect(within(panel).getAllByText(label).length).toBeGreaterThan(0);
      expect(panel.textContent).toContain(`${value.toFixed(2)} GB`);
      expect(panel.textContent).toContain(`${((value / capacity) * 100).toFixed(0)}%`);
    }

    expect(within(panel).getByText('0 GB')).toBeInTheDocument();
    expect(within(panel).getByText(`OOM threshold ${capacity.toFixed(0)} GB`)).toBeInTheDocument();
    expect(within(panel).getByText(`${scaleMax.toFixed(0)} GB`)).toBeInTheDocument();
    expect(panel).toHaveTextContent(`Peak across ranks: ${hbm.peakGB.toFixed(2)} GB`);
    const headroom = capacity - total;
    expect(panel).toHaveTextContent(
      headroom < 0
        ? `${Math.abs(headroom).toFixed(2)} GB over capacity`
        : `${headroom.toFixed(2)} GB headroom`,
    );

    const rankGroup = within(panel).getByRole('group', { name: 'Select chip rank for HBM breakdown' });
    const rankButtons = within(rankGroup).getAllByRole('button');
    expect(rankButtons).toHaveLength(hbm.perRank.length);
    expect(rankButtons[0]).toHaveTextContent(`Chip ${chip0.rank}`);
    expect(rankButtons[0]).toHaveAttribute('aria-pressed', 'true');

    fireEvent.click(within(rankGroup).getByRole('button', { name: `Chip ${chip4.rank}` }));
    expect(within(rankGroup).getByRole('button', { name: `Chip ${chip4.rank}` })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    expect(within(rankGroup).getByRole('button', { name: `Chip ${chip0.rank}` })).toHaveAttribute(
      'aria-pressed',
      'false',
    );
    expect(within(panel).getByText(`Rank ${chip4.rank} allocation`)).toBeInTheDocument();
    const chip4Total =
      chip4.weightsGB + chip4.activationsGB + chip4.kvCacheGB + chip4.optimizerGB;
    expect(panel.textContent).toContain(`${chip4Total.toFixed(1)} GB`);
    expect(
      within(panel).getByTitle(`Weights: ${chip4.weightsGB.toFixed(2)} GB`),
    ).toBeInTheDocument();
  });

  it('warns and hatches the over-capacity region when the chip exceeds HBM', () => {
    const overHbm: HbmBreakdown = {
      weightsGB: 8,
      activationsGB: 2,
      kvCacheGB: 1,
      optimizerGB: 1,
      capacityGB: 10,
      peakGB: 12,
      oom: true,
      perRank: [],
    };
    render(<HbmBar hbm={overHbm} />);
    const panel = screen.getByTestId('hbm-bar');
    expect(within(panel).getByText('OOM risk')).toBeInTheDocument();
    expect(within(panel).queryByText('Fits in HBM')).not.toBeInTheDocument();
    expect(within(panel).getByText('Per-chip allocation')).toBeInTheDocument();
    expect(within(panel).queryByRole('group', { name: 'Select chip rank for HBM breakdown' })).not.toBeInTheDocument();
    expect(panel).toHaveTextContent('2.00 GB over capacity');
    expect(panel).toHaveTextContent('Peak across ranks: 12.00 GB');

    const total = 12;
    const scaleMax = Math.max(10 * 1.04, total * 1.02);
    const capacityPct = (10 / scaleMax) * 100;
    const bar = within(panel).getByRole('img', {
      name: 'Stacked HBM usage: weights 8.0 GB, activations 2.0 GB, KV cache 1.0 GB, optimizer 1.0 GB, capacity 10 GB',
    });
    expect(within(bar).getByTitle('Weights: 8.00 GB').style.width).toBe(`${(8 / total) * 100}%`);
    expect(within(bar).getByTitle('Optimizer: 1.00 GB').style.width).toBe(`${(1 / total) * 100}%`);
    const overlay = bar.querySelector<HTMLElement>(
      'div[style*="repeating-linear-gradient"][style*="left"]',
    );
    expect(overlay).not.toBeNull();
    expect(overlay?.style.left).toBe(`${capacityPct}%`);
    expect(within(panel).getByText(`${scaleMax.toFixed(0)} GB`)).toBeInTheDocument();
  });

  it('treats hbm.oom as OOM risk even under capacity and handles empty allocations', () => {
    const oomFlag: HbmBreakdown = {
      weightsGB: 2,
      activationsGB: 1,
      kvCacheGB: 0.5,
      optimizerGB: 0.5,
      capacityGB: 10,
      peakGB: 4,
      oom: true,
      perRank: [],
    };
    const { rerender } = render(<HbmBar hbm={oomFlag} />);
    const panel = screen.getByTestId('hbm-bar');
    expect(within(panel).getByText('OOM risk')).toBeInTheDocument();
    expect(panel).toHaveTextContent('6.00 GB headroom');

    const empty: HbmBreakdown = {
      weightsGB: 0,
      activationsGB: 0,
      kvCacheGB: 0,
      optimizerGB: 0,
      capacityGB: 10,
      peakGB: 0,
      oom: false,
      perRank: [],
    };
    rerender(<HbmBar hbm={empty} />);
    expect(within(panel).getByText('Fits in HBM')).toBeInTheDocument();
    const bar = within(panel).getByRole('img', {
      name: 'Stacked HBM usage: weights 0.0 GB, activations 0.0 GB, KV cache 0.0 GB, optimizer 0.0 GB, capacity 10 GB',
    });
    expect(within(bar).queryByTitle(/^Weights:/)).not.toBeInTheDocument();
    expect(panel).toHaveTextContent('0.0 GB');
    expect(panel).toHaveTextContent('10.00 GB headroom');

    rerender(<HbmBar hbm={hbm} />);
    expect(within(panel).getByRole('button', { name: `Chip ${hbm.perRank[0].rank}` })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
  });
});
