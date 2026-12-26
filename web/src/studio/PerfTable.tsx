import { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, ArrowUpDown, ListFilter, Search, Table2, X } from 'lucide-react';
import type { CollectiveKind, CollectiveOp, CollectiveStatus, SimulationResult } from '../types';
import { LegendMarker } from './LegendMarker';
import type { LegendShape } from './LegendMarker';

export interface PerfTableProps {
  result: SimulationResult;
  className?: string;
}

export const STATUS_TONE: Record<CollectiveStatus, string> = {
  optimal: 'border-[#B4F558]/25 bg-[#0F291E]/60 text-[#B4F558]',
  bottleneck: 'border-[#F59E0B]/28 bg-[#F59E0B]/10 text-[#FCD34D]',
  congested: 'border-[#FF2E74]/30 bg-[#FF0F5B]/12 text-[#FF8FB3]',
};

export const STATUS_SHAPE: Record<CollectiveStatus, LegendShape> = {
  optimal: 'circle',
  bottleneck: 'triangle',
  congested: 'diamond',
};

export const STATUS_COLOR: Record<CollectiveStatus, string> = {
  optimal: '#B4F558',
  bottleneck: '#FCD34D',
  congested: '#FF8FB3',
};

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(0)} KB`;
  return `${bytes.toFixed(0)} B`;
}

type SortKey =
  | 'name'
  | 'kind'
  | 'algorithm'
  | 'tensor'
  | 'axes'
  | 'bytes'
  | 'durationMs'
  | 'exposedMs'
  | 'overlapPct'
  | 'bandwidthGBs'
  | 'status';

type SortDir = 'asc' | 'desc';

const HEADERS: { id: SortKey; label: string; align: 'left' | 'right' }[] = [
  { id: 'name', label: 'Collective / Op', align: 'left' },
  { id: 'kind', label: 'Type', align: 'left' },
  { id: 'algorithm', label: 'Algorithm', align: 'left' },
  { id: 'tensor', label: 'Tensor', align: 'left' },
  { id: 'axes', label: 'Axes', align: 'left' },
  { id: 'bytes', label: 'Payload', align: 'right' },
  { id: 'durationMs', label: 'Duration', align: 'right' },
  { id: 'exposedMs', label: 'Exposed', align: 'right' },
  { id: 'overlapPct', label: 'Overlap', align: 'right' },
  { id: 'bandwidthGBs', label: 'BW', align: 'right' },
  { id: 'status', label: 'Status', align: 'right' },
];

const ALL_KINDS: CollectiveKind[] = ['AllReduce', 'AllGather', 'ReduceScatter', 'AllToAll', 'CollectivePermute'];

function compareRows(a: CollectiveOp, b: CollectiveOp, key: SortKey, dir: SortDir): number {
  const sign = dir === 'asc' ? 1 : -1;
  switch (key) {
    case 'bytes':
    case 'durationMs':
    case 'exposedMs':
    case 'overlapPct':
    case 'bandwidthGBs': {
      const av = a[key] as number;
      const bv = b[key] as number;
      return (av - bv) * sign;
    }
    case 'axes':
      return a.axes.join(',').localeCompare(b.axes.join(',')) * sign;
    case 'name':
    case 'kind':
    case 'algorithm':
    case 'tensor':
    case 'status':
      return String(a[key]).localeCompare(String(b[key])) * sign;
    default:
      return 0;
  }
}

/**
 * Matte Collective & Op Performance Table with tabular mono alignment,
 * status pills, critical-path markers, overlap meters, payload sizes,
 * free-text search, collective-type filter and sortable columns.
 */
export function PerfTable({ result, className = '' }: PerfTableProps) {
  const rows: CollectiveOp[] = result.collectives;
  const [query, setQuery] = useState('');
  const [kindFilter, setKindFilter] = useState<'all' | CollectiveKind>('all');
  const [sortKey, setSortKey] = useState<SortKey | null>(null);
  const [sortDir, setSortDir] = useState<SortDir>('asc');

  const availableKinds = useMemo(() => {
    const set = new Set<CollectiveKind>();
    for (const row of rows) set.add(row.kind);
    return ALL_KINDS.filter((k) => set.has(k));
  }, [rows]);

  const visibleRows = useMemo(() => {
    const q = query.trim().toLowerCase();
    let list = rows.filter((op) => {
      if (kindFilter !== 'all' && op.kind !== kindFilter) return false;
      if (!q) return true;
      const hay = [op.name, op.kind, op.algorithm, op.tensor, op.axes.join(' '), op.status].join(' ').toLowerCase();
      return hay.includes(q);
    });
    if (sortKey) {
      list = [...list].sort((a, b) => compareRows(a, b, sortKey, sortDir) || a.name.localeCompare(b.name));
    }
    return list;
  }, [rows, query, kindFilter, sortKey, sortDir]);

  const toggleSort = (key: SortKey) => {
    if (sortKey !== key) {
      setSortKey(key);
      setSortDir(key === 'name' || key === 'kind' || key === 'algorithm' || key === 'tensor' ? 'asc' : 'desc');
      return;
    }
    setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
  };

  const hasFilters = query.trim().length > 0 || kindFilter !== 'all';
  const clearFilters = () => {
    setQuery('');
    setKindFilter('all');
  };

  return (
    <section
      aria-label="Collective and op performance table"
      data-testid="perf-table"
      className={['studio-panel overflow-hidden rounded-[1.4rem] p-4', className].join(' ')}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="grid size-7 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#38BDF8]">
            <Table2 size={14} strokeWidth={2} />
          </span>
          <div>
            <p className="sc-mono-caps text-[8px] text-white/38">Op Telemetry</p>
            <p className="text-[12.5px] font-semibold leading-tight text-white/86">Collective &amp; Op Performance</p>
          </div>
        </div>
        <span className="sc-mono inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-black/25 px-2.5 py-1 text-[8.5px] text-white/48">
          <ListFilter size={10} />
          {visibleRows.length === rows.length ? `${rows.length} collectives` : `${visibleRows.length} of ${rows.length} collectives`} ·{' '}
          {result.algorithm}
        </span>
      </div>

      {/* Search, type filter, sort summary */}
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <div className="relative min-w-[190px] flex-1 sm:max-w-[300px]">
          <Search size={13} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-white/32" />
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search collective, tensor, algorithm..."
            aria-label="Search collectives"
            data-testid="perf-search"
            className="sc-mono h-8 w-full rounded-xl border border-white/[0.08] bg-[#0b0e11]/85 pl-8 pr-8 text-[10.5px] text-white/82 placeholder:text-white/28 outline-none transition-colors focus:border-[#FF2E74]/45"
          />
          {query ? (
            <button
              type="button"
              aria-label="Clear collective search"
              onClick={() => setQuery('')}
              className="absolute right-2 top-1/2 grid size-5 -translate-y-1/2 place-items-center rounded-md text-white/38 hover:bg-white/[0.06] hover:text-white"
            >
              <X size={11} />
            </button>
          ) : null}
        </div>

        <label className="relative">
          <span className="sr-only">Filter by collective type</span>
          <select
            value={kindFilter}
            onChange={(event) => setKindFilter(event.target.value as 'all' | CollectiveKind)}
            aria-label="Filter by collective type"
            data-testid="perf-kind-filter"
            className="sc-mono h-8 appearance-none rounded-xl border border-white/[0.08] bg-[#0b0e11]/85 pl-3 pr-7 text-[10.5px] text-white/72 outline-none transition-colors focus:border-[#FF2E74]/45"
          >
            <option value="all">All types</option>
            {availableKinds.map((kind) => (
              <option key={kind} value={kind}>
                {kind}
              </option>
            ))}
          </select>
          <span aria-hidden="true" className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-[8px] text-white/36">
            ▾
          </span>
        </label>

        {sortKey ? (
          <span className="sc-mono inline-flex h-8 items-center gap-1.5 rounded-xl border border-white/[0.07] bg-white/[0.025] px-2.5 text-[9px] text-white/48">
            sorted by <span className="text-white/82">{HEADERS.find((h) => h.id === sortKey)?.label}</span>
            {sortDir === 'asc' ? <ArrowUp size={10} /> : <ArrowDown size={10} />}
          </span>
        ) : null}

        {hasFilters ? (
          <button
            type="button"
            onClick={clearFilters}
            className="sc-mono inline-flex h-8 items-center gap-1.5 rounded-xl border border-white/[0.08] bg-white/[0.03] px-2.5 text-[9.5px] text-white/56 transition-colors hover:border-white/20 hover:text-white"
          >
            <X size={10} /> Clear filters
          </button>
        ) : null}
      </div>

      <div className="mt-3 overflow-x-auto rounded-xl border border-white/[0.06]">
        <table className="w-full min-w-[940px] border-collapse text-left">
          <thead>
            <tr className="border-b border-white/[0.07] bg-white/[0.028]">
              {HEADERS.map((header) => {
                const active = sortKey === header.id;
                const ariaSort = active ? (sortDir === 'asc' ? 'ascending' : 'descending') : 'none';
                return (
                  <th
                    key={header.id}
                    scope="col"
                    aria-sort={ariaSort}
                    className={[
                      'sc-mono-caps whitespace-nowrap px-3 py-2 text-[7.5px] font-semibold text-white/40',
                      header.align === 'right' ? 'text-right' : 'text-left',
                    ].join(' ')}
                  >
                    <button
                      type="button"
                      onClick={() => toggleSort(header.id)}
                      data-testid={`sort-${header.id}`}
                      className={[
                        'inline-flex items-center gap-1 rounded-md px-1 py-0.5 uppercase tracking-[inherit] transition-colors hover:text-white',
                        header.align === 'right' ? 'flex-row-reverse' : '',
                        active ? 'text-white' : '',
                      ].join(' ')}
                    >
                      {header.label}
                      {active ? (
                        sortDir === 'asc' ? (
                          <ArrowUp size={9} />
                        ) : (
                          <ArrowDown size={9} />
                        )
                      ) : (
                        <ArrowUpDown size={9} className="opacity-40" />
                      )}
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {visibleRows.map((op) => (
              <tr
                key={op.id}
                data-testid="perf-row"
                className="border-b border-white/[0.045] transition-colors last:border-0 hover:bg-white/[0.032]"
              >
                <td className="px-3 py-2.5">
                  <div className="flex items-center gap-2">
                    {op.criticalPath ? (
                      <span
                        className="grid size-2.5 shrink-0 place-items-center"
                        title="Critical path"
                        aria-label="Critical path"
                      >
                        <LegendMarker shape="ring" color="#FF2E74" size={10} />
                      </span>
                    ) : (
                      <span className="size-1.5 shrink-0 rounded-full bg-white/12" />
                    )}
                    <span className="sc-mono max-w-[190px] truncate text-[10.5px] font-medium text-white/88" title={op.name}>
                      {op.name}
                    </span>
                  </div>
                </td>
                <td className="px-3 py-2.5">
                  <span className="sc-mono whitespace-nowrap rounded-md border border-white/[0.08] bg-white/[0.035] px-1.5 py-0.5 text-[8.5px] text-white/62">
                    {op.kind}
                  </span>
                </td>
                <td className="sc-mono whitespace-nowrap px-3 py-2.5 text-[9.5px] text-[#B4F558]">
                  {op.algorithm}
                </td>
                <td className="sc-mono max-w-[130px] truncate px-3 py-2.5 text-[9.5px] text-white/52" title={op.tensor}>
                  {op.tensor}
                </td>
                <td className="px-3 py-2.5">
                  <div className="flex flex-wrap items-center gap-1">
                    {op.axes.length > 0 ? (
                      op.axes.map((axis) => (
                        <span
                          key={axis}
                          className="sc-mono rounded-md border border-white/[0.07] bg-white/[0.025] px-1.5 py-0.5 text-[8px] text-white/56"
                        >
                          [{axis}]
                        </span>
                      ))
                    ) : (
                      <span className="sc-mono text-[9px] text-white/28">—</span>
                    )}
                  </div>
                </td>
                <td className="sc-mono whitespace-nowrap px-3 py-2.5 text-right text-[9.5px] tabular-nums text-white/62">
                  {formatBytes(op.bytes)}
                </td>
                <td className="sc-mono whitespace-nowrap px-3 py-2.5 text-right text-[10px] tabular-nums text-white/86">
                  {op.durationMs.toFixed(2)} ms
                </td>
                <td
                  className={[
                    'sc-mono whitespace-nowrap px-3 py-2.5 text-right text-[10px] tabular-nums',
                    op.exposedMs > 0.01 ? 'text-[#FF8FB3]' : 'text-white/42',
                  ].join(' ')}
                >
                  {op.exposedMs.toFixed(2)} ms
                </td>
                <td className="px-3 py-2.5">
                  <div className="flex items-center justify-end gap-2">
                    <div className="h-1 w-12 overflow-hidden rounded-full bg-white/[0.06]">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-[#FF2E74] via-[#F59E0B] to-[#B4F558]"
                        style={{ width: `${Math.max(0, Math.min(100, op.overlapPct))}%` }}
                      />
                    </div>
                    <span className="sc-mono w-9 text-right text-[9.5px] tabular-nums text-white/70">
                      {op.overlapPct.toFixed(0)}%
                    </span>
                  </div>
                </td>
                <td className="sc-mono whitespace-nowrap px-3 py-2.5 text-right text-[9.5px] tabular-nums text-white/62">
                  {op.bandwidthGBs.toFixed(0)} GB/s
                </td>
                <td className="px-3 py-2.5 text-right">
                  <span
                    className={[
                      'sc-mono-caps inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[7.5px] font-semibold',
                      STATUS_TONE[op.status],
                    ].join(' ')}
                  >
                    <LegendMarker shape={STATUS_SHAPE[op.status]} color={STATUS_COLOR[op.status]} size={8} />
                    {op.status}
                  </span>
                </td>
              </tr>
            ))}
            {visibleRows.length === 0 ? (
              <tr>
                <td colSpan={HEADERS.length} className="px-3 py-8 text-center">
                  <p className="text-[11px] text-white/40">
                    {rows.length === 0 ? 'No collectives scheduled for this workload.' : 'No collectives match the current filter.'}
                  </p>
                  {hasFilters ? (
                    <button
                      type="button"
                      onClick={clearFilters}
                      className="sc-mono mt-2 rounded-lg border border-white/[0.1] bg-white/[0.04] px-2.5 py-1 text-[9.5px] text-white/62 hover:text-white"
                    >
                      Reset search &amp; filter
                    </button>
                  ) : null}
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>

      <div className="sc-mono mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-white/[0.06] pt-2 text-[8.5px] text-white/36">
        <span className="inline-flex items-center gap-1.5">
          <LegendMarker shape="ring" color="#FF2E74" size={9} /> critical path
        </span>
        <span className="inline-flex flex-wrap items-center gap-x-2 gap-y-0.5">
          <span className="inline-flex items-center gap-1 text-[#B4F558]">
            <LegendMarker shape={STATUS_SHAPE.optimal} color={STATUS_COLOR.optimal} size={8} />
            {visibleRows.filter((r) => r.status === 'optimal').length} optimal
          </span>
          <span className="inline-flex items-center gap-1 text-[#FCD34D]">
            <LegendMarker shape={STATUS_SHAPE.bottleneck} color={STATUS_COLOR.bottleneck} size={8} />
            {visibleRows.filter((r) => r.status === 'bottleneck').length} bottleneck
          </span>
          <span className="inline-flex items-center gap-1 text-[#FF8FB3]">
            <LegendMarker shape={STATUS_SHAPE.congested} color={STATUS_COLOR.congested} size={8} />
            {visibleRows.filter((r) => r.status === 'congested').length} congested
          </span>
        </span>
        <span className="ml-auto text-white/26">
          total collective time {visibleRows.reduce((sum, r) => sum + r.durationMs, 0).toFixed(2)} ms
        </span>
      </div>
    </section>
  );
}

export default PerfTable;
