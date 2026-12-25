import { ListFilter, Table2 } from 'lucide-react';
import type { CollectiveOp, CollectiveStatus, SimulationResult } from '../types';

export interface PerfTableProps {
  result: SimulationResult;
  className?: string;
}

export const STATUS_TONE: Record<CollectiveStatus, string> = {
  optimal: 'border-[#B4F558]/25 bg-[#0F291E]/60 text-[#B4F558]',
  bottleneck: 'border-[#F59E0B]/28 bg-[#F59E0B]/10 text-[#FCD34D]',
  congested: 'border-[#FF2E74]/30 bg-[#FF0F5B]/12 text-[#FF8FB3]',
};

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(0)} KB`;
  return `${bytes.toFixed(0)} B`;
}

const HEADERS = [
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
] as const;

/**
 * Matte Collective & Op Performance Table with tabular mono alignment,
 * status pills, critical-path markers, overlap meters and payload sizes.
 */
export function PerfTable({ result, className = '' }: PerfTableProps) {
  const rows: CollectiveOp[] = result.collectives;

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
          {rows.length} collectives · {result.algorithm}
        </span>
      </div>

      <div className="mt-3 overflow-x-auto rounded-xl border border-white/[0.06]">
        <table className="w-full min-w-[940px] border-collapse text-left">
          <thead>
            <tr className="border-b border-white/[0.07] bg-white/[0.028]">
              {HEADERS.map((header) => (
                <th
                  key={header.id}
                  scope="col"
                  className={[
                    'sc-mono-caps whitespace-nowrap px-3 py-2.5 text-[7.5px] font-semibold text-white/40',
                    header.align === 'right' ? 'text-right' : 'text-left',
                  ].join(' ')}
                >
                  {header.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((op) => (
              <tr
                key={op.id}
                data-testid="perf-row"
                className="border-b border-white/[0.045] transition-colors last:border-0 hover:bg-white/[0.032]"
              >
                <td className="px-3 py-2.5">
                  <div className="flex items-center gap-2">
                    {op.criticalPath ? (
                      <span
                        className="size-1.5 shrink-0 rounded-full bg-[#FF2E74] shadow-[0_0_8px_rgba(255,46,116,0.9)]"
                        title="Critical path"
                      />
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
                      'sc-mono-caps inline-flex rounded-full border px-2 py-0.5 text-[7.5px] font-semibold',
                      STATUS_TONE[op.status],
                    ].join(' ')}
                  >
                    {op.status}
                  </span>
                </td>
              </tr>
            ))}
            {rows.length === 0 ? (
              <tr>
                <td colSpan={HEADERS.length} className="px-3 py-8 text-center text-[11px] text-white/36">
                  No collectives scheduled for this workload.
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>

      <div className="sc-mono mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-white/[0.06] pt-2 text-[8.5px] text-white/36">
        <span className="inline-flex items-center gap-1.5">
          <span className="size-1.5 rounded-full bg-[#FF2E74]" /> critical path
        </span>
        <span>
          {rows.filter((r) => r.status === 'optimal').length} optimal ·{' '}
          <span className="text-[#FCD34D]">{rows.filter((r) => r.status === 'bottleneck').length} bottleneck</span> ·{' '}
          <span className="text-[#FF8FB3]">{rows.filter((r) => r.status === 'congested').length} congested</span>
        </span>
        <span className="ml-auto text-white/26">
          total collective time {rows.reduce((sum, r) => sum + r.durationMs, 0).toFixed(2)} ms
        </span>
      </div>
    </section>
  );
}

export default PerfTable;
