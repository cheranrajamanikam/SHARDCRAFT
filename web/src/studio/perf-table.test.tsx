import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen, within } from '@testing-library/react';
import {
  PerfTable,
  STATUS_COLOR,
  STATUS_SHAPE,
  STATUS_TONE,
  formatBytes,
} from './PerfTable';
import { simulateOffline } from '../offline';
import type { CollectiveOp, CollectiveStatus, SimulationResult } from '../types';

const liveResult = simulateOffline('llama-405b', { topology: 'nvl72', algorithm: 'pat' });

function makeOp(
  overrides: Partial<CollectiveOp> & Pick<CollectiveOp, 'id' | 'name'>,
): CollectiveOp {
  return {
    kind: 'AllReduce',
    algorithm: 'pat',
    tensor: 'attn.qkv',
    axes: ['tensor'],
    bytes: 1024,
    ranks: 16,
    startMs: 0,
    durationMs: 1,
    exposedMs: 0.5,
    overlapPct: 50,
    bandwidthGBs: 100,
    status: 'optimal',
    linkIds: ['l0'],
    criticalPath: false,
    ...overrides,
  };
}

const syntheticOps: CollectiveOp[] = [
  makeOp({
    id: 'op-a',
    name: 'Alpha AllReduce',
    kind: 'AllReduce',
    algorithm: 'nvls',
    tensor: 'q_proj',
    axes: ['tensor', 'data'],
    bytes: 2_500_000,
    durationMs: 2.5,
    exposedMs: 0.75,
    overlapPct: 70,
    bandwidthGBs: 450,
    status: 'optimal',
    criticalPath: true,
  }),
  makeOp({
    id: 'op-b',
    name: 'Bravo AllToAll',
    kind: 'AllToAll',
    algorithm: 'pairwise-alltoall',
    tensor: 'experts',
    axes: ['expert'],
    bytes: 3_200_000_000,
    durationMs: 5.25,
    exposedMs: 2.5,
    overlapPct: 40,
    bandwidthGBs: 900,
    status: 'bottleneck',
  }),
  makeOp({
    id: 'op-c',
    name: 'Charlie ReduceScatter',
    kind: 'ReduceScatter',
    algorithm: 'ring',
    tensor: 'mlp.down',
    axes: [],
    bytes: 0,
    durationMs: 0.5,
    exposedMs: 0,
    overlapPct: 0,
    bandwidthGBs: 50,
    status: 'congested',
    criticalPath: true,
  }),
];

const syntheticResult: SimulationResult = { ...liveResult, collectives: syntheticOps };

const allRows = () => screen.queryAllByTestId('perf-row');
const displayedNames = () =>
  allRows().map((row) => within(row).getAllByRole('cell')[0].textContent?.trim() ?? '');

describe('PerfTable helpers', () => {
  it('formats payload byte counts across unit boundaries', () => {
    expect(formatBytes(Number.NaN)).toBe('0 B');
    expect(formatBytes(Number.POSITIVE_INFINITY)).toBe('0 B');
    expect(formatBytes(-4096)).toBe('0 B');
    expect(formatBytes(0)).toBe('0 B');
    expect(formatBytes(999)).toBe('999 B');
    expect(formatBytes(1_000)).toBe('1 KB');
    expect(formatBytes(1_500)).toBe('2 KB');
    expect(formatBytes(1_000_000)).toBe('1.0 MB');
    expect(formatBytes(2_500_000)).toBe('2.5 MB');
    expect(formatBytes(3_200_000_000)).toBe('3.20 GB');
  });

  it('keeps shape and color markers in sync for every status tone', () => {
    const statuses: CollectiveStatus[] = ['optimal', 'bottleneck', 'congested'];
    expect(Object.keys(STATUS_TONE).sort()).toEqual([...statuses].sort());
    expect(Object.keys(STATUS_SHAPE).sort()).toEqual([...statuses].sort());
    expect(Object.keys(STATUS_COLOR).sort()).toEqual([...statuses].sort());
    expect(STATUS_SHAPE).toEqual({ optimal: 'circle', bottleneck: 'triangle', congested: 'diamond' });
    expect(STATUS_COLOR).toEqual({
      optimal: '#B4F558',
      bottleneck: '#FCD34D',
      congested: '#FF8FB3',
    });
    for (const status of statuses) {
      expect(STATUS_TONE[status]).toContain('border-');
      expect(STATUS_TONE[status]).toContain('text-');
    }
  });
});

describe('Collective & Op Performance table', () => {
  it('renders the live llama-405b schedule with aligned columns, rows, markers, and footer totals', () => {
    render(<PerfTable result={liveResult} className="custom-panel" />);
    const panel = screen.getByTestId('perf-table');
    expect(panel).toHaveAccessibleName('Collective and op performance table');
    expect(panel.className).toContain('custom-panel');
    expect(within(panel).getByText('Collective & Op Performance')).toBeInTheDocument();
    expect(
      within(panel).getByText(`${liveResult.collectives.length} collectives · ${liveResult.algorithm}`),
    ).toBeInTheDocument();

    const headers = within(panel).getAllByRole('columnheader');
    expect(headers).toHaveLength(11);
    expect(headers.map((header) => header.textContent?.trim())).toEqual([
      'Collective / Op',
      'Type',
      'Algorithm',
      'Tensor',
      'Axes',
      'Payload',
      'Duration',
      'Exposed',
      'Overlap',
      'BW',
      'Status',
    ]);
    for (const header of headers) {
      expect(header).toHaveAttribute('aria-sort', 'none');
    }

    const rows = within(panel).getAllByTestId('perf-row');
    expect(rows).toHaveLength(liveResult.collectives.length);
    const criticalCount = liveResult.collectives.filter((op) => op.criticalPath).length;
    expect(panel.querySelectorAll('[title="Critical path"]')).toHaveLength(criticalCount);

    for (const [index, op] of liveResult.collectives.entries()) {
      const row = rows[index];
      const cells = within(row).getAllByRole('cell');
      expect(cells[0]).toHaveTextContent(op.name);
      expect(cells[1]).toHaveTextContent(op.kind);
      expect(cells[2]).toHaveTextContent(op.algorithm);
      expect(cells[3]).toHaveTextContent(op.tensor);
      if (op.axes.length > 0) {
        for (const axis of op.axes) expect(cells[4]).toHaveTextContent(`[${axis}]`);
      } else {
        expect(cells[4]).toHaveTextContent('—');
      }
      expect(cells[5]).toHaveTextContent(formatBytes(op.bytes));
      expect(cells[6]).toHaveTextContent(`${op.durationMs.toFixed(2)} ms`);
      expect(cells[7]).toHaveTextContent(`${op.exposedMs.toFixed(2)} ms`);
      expect(cells[8]).toHaveTextContent(`${op.overlapPct.toFixed(0)}%`);
      expect(cells[9]).toHaveTextContent(`${op.bandwidthGBs.toFixed(0)} GB/s`);
      expect(cells[10]).toHaveTextContent(op.status);
      const pill = within(cells[10]).getByText(op.status);
      expect(pill.className).toContain(STATUS_TONE[op.status].split(' ')[0]);
      const marker = pill.querySelector('[data-legend-shape]');
      expect(marker).toHaveAttribute('data-legend-shape', STATUS_SHAPE[op.status]);
      expect(marker?.firstElementChild?.getAttribute('fill')).toBe(STATUS_COLOR[op.status]);
      expect(cells[8].querySelector<HTMLElement>('div > div > div')?.style.width).toBe(
        `${Math.max(0, Math.min(100, op.overlapPct))}%`,
      );
    }

    const counts = {
      optimal: liveResult.collectives.filter((op) => op.status === 'optimal').length,
      bottleneck: liveResult.collectives.filter((op) => op.status === 'bottleneck').length,
      congested: liveResult.collectives.filter((op) => op.status === 'congested').length,
    };
    expect(panel).toHaveTextContent(`${counts.optimal} optimal`);
    expect(panel).toHaveTextContent(`${counts.bottleneck} bottleneck`);
    expect(panel).toHaveTextContent(`${counts.congested} congested`);
    const total = liveResult.collectives.reduce((sum, op) => sum + op.durationMs, 0);
    expect(panel).toHaveTextContent(`total collective time ${total.toFixed(2)} ms`);
    expect(within(panel).getByText('critical path')).toBeInTheDocument();
    expect(within(panel).queryByRole('button', { name: /Clear/ })).not.toBeInTheDocument();
    expect(within(panel).queryByRole('button', { name: 'Reset search & filter' })).not.toBeInTheDocument();
  });

  it('renders synthetic row variants, clamps overlap meters, and handles empty schedules', () => {
    const extremeOps: CollectiveOp[] = [
      makeOp({
        id: 'low',
        name: 'Clamped Low',
        axes: [],
        bytes: 1500,
        durationMs: 1.25,
        exposedMs: 0,
        overlapPct: -20,
        bandwidthGBs: 12.6,
        status: 'congested',
        tensor: 'low.tensor',
      }),
      makeOp({
        id: 'high',
        name: 'Clamped High',
        axes: ['tensor', 'pipeline'],
        bytes: 999,
        durationMs: 2,
        exposedMs: 1.25,
        overlapPct: 140,
        bandwidthGBs: 999.4,
        status: 'bottleneck',
        tensor: 'high.tensor',
        criticalPath: true,
      }),
    ];
    const { rerender } = render(
      <PerfTable result={{ ...liveResult, collectives: extremeOps }} />,
    );

    const rows = allRows();
    expect(rows).toHaveLength(2);
    const lowCells = within(rows[0]).getAllByRole('cell');
    expect(lowCells[0].querySelector('[title="Critical path"]')).toBeNull();
    expect(lowCells[4]).toHaveTextContent('—');
    expect(lowCells[5]).toHaveTextContent('2 KB');
    expect(lowCells[6]).toHaveTextContent('1.25 ms');
    expect(lowCells[7]).toHaveTextContent('0.00 ms');
    expect(lowCells[8]).toHaveTextContent('-20%');
    expect(lowCells[8].querySelector<HTMLElement>('div > div > div')?.style.width).toBe('0%');
    expect(lowCells[9]).toHaveTextContent('13 GB/s');

    const highCells = within(rows[1]).getAllByRole('cell');
    expect(highCells[0].querySelector('[title="Critical path"]')).not.toBeNull();
    expect(highCells[4]).toHaveTextContent('[tensor]');
    expect(highCells[4]).toHaveTextContent('[pipeline]');
    expect(highCells[5]).toHaveTextContent('999 B');
    expect(highCells[8]).toHaveTextContent('140%');
    expect(highCells[8].querySelector<HTMLElement>('div > div > div')?.style.width).toBe('100%');
    expect(highCells[9]).toHaveTextContent('999 GB/s');
    expect(screen.getByTestId('perf-table')).toHaveTextContent('total collective time 3.25 ms');

    rerender(<PerfTable result={{ ...liveResult, collectives: [] }} />);
    expect(screen.queryAllByTestId('perf-row')).toHaveLength(0);
    expect(
      screen.getByText('No collectives scheduled for this workload.'),
    ).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Reset search & filter' })).not.toBeInTheDocument();
    expect(screen.getByTestId('perf-table')).toHaveTextContent('0 collectives');
    expect(screen.getByTestId('perf-table')).toHaveTextContent('total collective time 0.00 ms');
  });

  it('searches case-insensitively across every collective field and clears via toolbar or empty state', () => {
    render(<PerfTable result={syntheticResult} />);
    const panel = screen.getByTestId('perf-table');
    const search = within(panel).getByTestId('perf-search');
    expect(search).toHaveAccessibleName('Search collectives');
    expect(search).toHaveAttribute('placeholder', 'Search collective, tensor, algorithm...');
    expect(displayedNames()).toEqual(['Alpha AllReduce', 'Bravo AllToAll', 'Charlie ReduceScatter']);

    const expectations: { query: string; names: string[] }[] = [
      { query: 'expert', names: ['Bravo AllToAll'] },
      { query: 'ALPHA', names: ['Alpha AllReduce'] },
      { query: 'congested', names: ['Charlie ReduceScatter'] },
      { query: 'q_proj', names: ['Alpha AllReduce'] },
      { query: 'tensor data', names: ['Alpha AllReduce'] },
      { query: 'zzz missing', names: [] },
      { query: 'ring', names: ['Charlie ReduceScatter'] },
      { query: 'allreduce', names: ['Alpha AllReduce'] },
    ];
    for (const { query, names } of expectations) {
      fireEvent.change(search, { target: { value: query } });
      expect(displayedNames()).toEqual(names);
      if (names.length === 0) {
        expect(panel).toHaveTextContent('No collectives match the current filter.');
        expect(within(panel).getByRole('button', { name: 'Reset search & filter' })).toBeEnabled();
      } else {
        expect(within(panel).getByText(`${names.length} of 3 collectives · ${liveResult.algorithm}`)).toBeInTheDocument();
        expect(within(panel).queryByText('No collectives match the current filter.')).not.toBeInTheDocument();
      }
      expect(within(panel).getByRole('button', { name: 'Clear collective search' })).toBeEnabled();
    }

    fireEvent.change(search, { target: { value: 'NOTHING-MATCHES' } });
    expect(displayedNames()).toEqual([]);
    const resetFromEmpty = within(panel).getByRole('button', { name: 'Reset search & filter' });
    fireEvent.click(resetFromEmpty);
    expect(search).toHaveValue('');
    expect(displayedNames()).toEqual([
      'Alpha AllReduce',
      'Bravo AllToAll',
      'Charlie ReduceScatter',
    ]);
    expect(panel).toHaveTextContent('3 collectives');
    expect(within(panel).queryByRole('button', { name: 'Clear filters' })).not.toBeInTheDocument();
    expect(within(panel).queryByRole('button', { name: 'Clear collective search' })).not.toBeInTheDocument();

    fireEvent.change(search, { target: { value: 'Bravo' } });
    expect(displayedNames()).toEqual(['Bravo AllToAll']);
    fireEvent.click(within(panel).getByRole('button', { name: 'Clear collective search' }));
    expect(search).toHaveValue('');
    expect(displayedNames()).toHaveLength(3);
    expect(panel).toHaveTextContent('3 collectives');
  });

  it('filters by collective type options, combines with search, and resets both controls', () => {
    render(<PerfTable result={syntheticResult} />);
    const panel = screen.getByTestId('perf-table');
    const select = within(panel).getByTestId('perf-kind-filter');
    expect(select).toHaveAccessibleName('Filter by collective type');
    const options = within(select).getAllByRole('option') as HTMLOptionElement[];
    expect(options.map((option) => option.textContent)).toEqual([
      'All types',
      'AllReduce',
      'ReduceScatter',
      'AllToAll',
    ]);
    expect(options.map((option) => option.value)).toEqual([
      'all',
      'AllReduce',
      'ReduceScatter',
      'AllToAll',
    ]);

    fireEvent.change(select, { target: { value: 'AllToAll' } });
    expect(select).toHaveValue('AllToAll');
    expect(displayedNames()).toEqual(['Bravo AllToAll']);
    expect(within(panel).getByText(`1 of 3 collectives · ${liveResult.algorithm}`)).toBeInTheDocument();

    const search = within(panel).getByTestId('perf-search');
    fireEvent.change(search, { target: { value: 'alpha' } });
    expect(displayedNames()).toEqual([]);
    expect(panel).toHaveTextContent('No collectives match the current filter.');
    expect(within(panel).getByRole('button', { name: 'Clear filters' })).toBeEnabled();
    expect(within(panel).getByRole('button', { name: 'Reset search & filter' })).toBeEnabled();

    fireEvent.click(within(panel).getByRole('button', { name: 'Reset search & filter' }));
    expect(select).toHaveValue('all');
    expect(search).toHaveValue('');
    expect(displayedNames()).toEqual([
      'Alpha AllReduce',
      'Bravo AllToAll',
      'Charlie ReduceScatter',
    ]);

    fireEvent.change(select, { target: { value: 'ReduceScatter' } });
    expect(displayedNames()).toEqual(['Charlie ReduceScatter']);
    fireEvent.click(within(panel).getByRole('button', { name: 'Clear filters' }));
    expect(select).toHaveValue('all');
    expect(search).toHaveValue('');
    expect(displayedNames()).toHaveLength(3);
    expect(panel).toHaveTextContent('3 collectives');

    fireEvent.change(select, { target: { value: 'AllReduce' } });
    fireEvent.change(search, { target: { value: 'alpha' } });
    expect(displayedNames()).toEqual(['Alpha AllReduce']);
    expect(panel).toHaveTextContent('1 of 3 collectives');
    expect(within(panel).getByRole('button', { name: 'Clear collective search' })).toBeEnabled();
  });

  it('sorts every column, toggles bodies with stable tiebreaks, and reports aria-sort plus summary', () => {
    render(<PerfTable result={syntheticResult} />);
    const panel = screen.getByTestId('perf-table');

    const sorts: {
      id: string;
      label: string;
      initial: 'asc' | 'desc';
      asc: string[];
    }[] = [
      {
        id: 'name',
        label: 'Collective / Op',
        initial: 'asc',
        asc: ['Alpha AllReduce', 'Bravo AllToAll', 'Charlie ReduceScatter'],
      },
      {
        id: 'kind',
        label: 'Type',
        initial: 'asc',
        asc: ['Alpha AllReduce', 'Bravo AllToAll', 'Charlie ReduceScatter'],
      },
      {
        id: 'algorithm',
        label: 'Algorithm',
        initial: 'asc',
        asc: ['Alpha AllReduce', 'Bravo AllToAll', 'Charlie ReduceScatter'],
      },
      {
        id: 'tensor',
        label: 'Tensor',
        initial: 'asc',
        asc: ['Bravo AllToAll', 'Charlie ReduceScatter', 'Alpha AllReduce'],
      },
      {
        id: 'axes',
        label: 'Axes',
        initial: 'desc',
        asc: ['Charlie ReduceScatter', 'Bravo AllToAll', 'Alpha AllReduce'],
      },
      {
        id: 'bytes',
        label: 'Payload',
        initial: 'desc',
        asc: ['Charlie ReduceScatter', 'Alpha AllReduce', 'Bravo AllToAll'],
      },
      {
        id: 'durationMs',
        label: 'Duration',
        initial: 'desc',
        asc: ['Charlie ReduceScatter', 'Alpha AllReduce', 'Bravo AllToAll'],
      },
      {
        id: 'exposedMs',
        label: 'Exposed',
        initial: 'desc',
        asc: ['Charlie ReduceScatter', 'Alpha AllReduce', 'Bravo AllToAll'],
      },
      {
        id: 'overlapPct',
        label: 'Overlap',
        initial: 'desc',
        asc: ['Charlie ReduceScatter', 'Bravo AllToAll', 'Alpha AllReduce'],
      },
      {
        id: 'bandwidthGBs',
        label: 'BW',
        initial: 'desc',
        asc: ['Charlie ReduceScatter', 'Alpha AllReduce', 'Bravo AllToAll'],
      },
      {
        id: 'status',
        label: 'Status',
        initial: 'desc',
        asc: ['Bravo AllToAll', 'Charlie ReduceScatter', 'Alpha AllReduce'],
      },
    ];

    for (const sort of sorts) {
      const button = within(panel).getByTestId(`sort-${sort.id}`);
      expect(button).toHaveTextContent(sort.label);
      const header = button.closest('th')!;
      const expectedFirst = [...sort.asc].reverse();

      fireEvent.click(button);
      expect(header).toHaveAttribute('aria-sort', sort.initial === 'asc' ? 'ascending' : 'descending');
      expect(displayedNames()).toEqual(sort.initial === 'asc' ? sort.asc : expectedFirst);
      expect(panel.textContent?.replace(/\s+/g, ' ')).toContain(`sorted by ${sort.label}`);
      for (const other of panel.querySelectorAll('thead th')) {
        if (other !== header) expect(other).toHaveAttribute('aria-sort', 'none');
      }

      fireEvent.click(button);
      expect(header).toHaveAttribute('aria-sort', sort.initial === 'asc' ? 'descending' : 'ascending');
      expect(displayedNames()).toEqual(sort.initial === 'asc' ? expectedFirst : sort.asc);
      const activeHeaders = panel.querySelectorAll('thead th[aria-sort="ascending"], thead th[aria-sort="descending"]');
      expect(activeHeaders).toHaveLength(1);
    }
  });

  it('sorts tied rows by ascending name and preserves active sort while filtering', () => {
    const tied: CollectiveOp[] = [
      makeOp({ id: 't1', name: 'Zeta', durationMs: 4, kind: 'AllToAll', status: 'optimal' }),
      makeOp({ id: 't2', name: 'Alpha', durationMs: 4, kind: 'AllReduce', status: 'bottleneck' }),
      makeOp({ id: 't3', name: 'Mike', durationMs: 2, kind: 'AllGather', algorithm: 'ring', status: 'congested' }),
    ];
    render(<PerfTable result={{ ...liveResult, collectives: tied }} />);
    const panel = screen.getByTestId('perf-table');

    fireEvent.click(within(panel).getByTestId('sort-durationMs'));
    expect(displayedNames()).toEqual(['Alpha', 'Zeta', 'Mike']);
    expect(within(panel).getByTestId('sort-durationMs').closest('th')).toHaveAttribute(
      'aria-sort',
      'descending',
    );

    const search = within(panel).getByTestId('perf-search');
    fireEvent.change(search, { target: { value: 'a' } });
    // Matches Alpha, Zeta (AllToAll / tensor / algorithm contains "a"), and Mike (algorithm pat).
    expect(displayedNames()).toHaveLength(3);
    fireEvent.change(search, { target: { value: 'mike' } });
    expect(displayedNames()).toEqual(['Mike']);
    fireEvent.change(search, { target: { value: '' } });

    fireEvent.click(within(panel).getByTestId('sort-durationMs'));
    expect(within(panel).getByTestId('sort-durationMs').closest('th')).toHaveAttribute(
      'aria-sort',
      'ascending',
    );
    expect(displayedNames()).toEqual(['Mike', 'Alpha', 'Zeta']);

    fireEvent.change(within(panel).getByTestId('perf-kind-filter'), {
      target: { value: 'AllGather' },
    });
    expect(displayedNames()).toEqual(['Mike']);
    expect(within(panel).getByTestId('sort-durationMs').closest('th')).toHaveAttribute(
      'aria-sort',
      'ascending',
    );
    expect(panel).toHaveTextContent('1 of 3 collectives');
  });
});
