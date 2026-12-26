import { useMemo, useState } from 'react';
import { Check, GitCompareArrows, RefreshCw, Trophy } from 'lucide-react';
import type { ParetoRun } from '../types';
import { LegendMarker } from './LegendMarker';

export interface ParetoSweepProps {
  runs: ParetoRun[];
  currentAlgorithm: string;
  source?: 'offline' | 'live';
  sweeping?: boolean;
  onSweep?: () => void;
  onApplyAlgorithm?: (algorithm: string) => void;
  className?: string;
}

const POINT_COLORS = ['#38BDF8', '#A855F7', '#F59E0B', '#34D399', '#FB7185', '#E2E8F0'];

function paretoFrontier(runs: ParetoRun[]): ParetoRun[] {
  const sorted = [...runs].sort((a, b) => a.stepMs - b.stepMs || b.mfu - a.mfu);
  const frontier: ParetoRun[] = [];
  let bestMfu = -Infinity;
  for (const run of sorted) {
    if (run.mfu > bestMfu + 1e-9) {
      frontier.push(run);
      bestMfu = run.mfu;
    }
  }
  return frontier;
}

/**
 * Multi-Algorithm Pareto Sweep comparator (Ring vs Tree vs NVLS vs PAT).
 * Plots every candidate algorithm on a Step-Time (x) vs MFU (y) scatter with
 * the non-dominated Pareto frontier traced, plus a ranked list with delta
 * step-time bars and one-click apply.
 */
export function ParetoSweep({
  runs,
  currentAlgorithm,
  source = 'offline',
  sweeping = false,
  onSweep,
  onApplyAlgorithm,
  className = '',
}: ParetoSweepProps) {
  const [hovered, setHovered] = useState<string | null>(null);
  const frontier = useMemo(() => paretoFrontier(runs), [runs]);
  const bestRun = useMemo(() => runs.find((r) => r.best) ?? [...runs].sort((a, b) => a.stepMs - b.stepMs)[0], [runs]);
  const slowest = Math.max(...runs.map((r) => r.stepMs), 0.001);

  const bounds = useMemo(() => {
    if (runs.length === 0) {
      return { minX: 0, maxX: 1, minY: 0, maxY: 1 };
    }
    const xs = runs.map((r) => r.stepMs);
    const ys = runs.map((r) => r.mfu * 100);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const padX = Math.max(0.01, (maxX - minX) * 0.16);
    const padY = Math.max(1.5, (maxY - minY) * 0.22);
    return {
      minX: Math.max(0, minX - padX),
      maxX: maxX + padX,
      minY: Math.max(0, minY - padY),
      maxY: Math.min(100, maxY + padY),
    };
  }, [runs]);

  const W = 330;
  const H = 188;
  const PAD = { left: 38, right: 16, top: 16, bottom: 28 };
  const plotW = W - PAD.left - PAD.right;
  const plotH = H - PAD.top - PAD.bottom;
  const xOf = (stepMs: number) =>
    PAD.left + ((stepMs - bounds.minX) / Math.max(1e-9, bounds.maxX - bounds.minX)) * plotW;
  const yOf = (mfu: number) =>
    PAD.top + plotH - ((mfu * 100 - bounds.minY) / Math.max(1e-9, bounds.maxY - bounds.minY)) * plotH;

  const frontierPath = frontier
    .map((run, index) => `${index === 0 ? 'M' : 'L'} ${xOf(run.stepMs).toFixed(1)} ${yOf(run.mfu).toFixed(1)}`)
    .join(' ');

  const colorFor = (run: ParetoRun, index: number) => {
    if (run.algorithm === currentAlgorithm) return '#FF2E74';
    if (run.best) return '#B4F558';
    return POINT_COLORS[index % POINT_COLORS.length];
  };

  return (
    <section
      aria-label="Multi-algorithm Pareto sweep comparator"
      data-testid="pareto-sweep"
      className={['studio-panel overflow-hidden rounded-[1.4rem] p-4', className].join(' ')}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="grid size-7 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#B4F558]">
            <GitCompareArrows size={14} strokeWidth={2} />
          </span>
          <div>
            <p className="sc-mono-caps text-[8px] text-white/38">Algorithm Explorer</p>
            <p className="text-[12.5px] font-semibold leading-tight text-white/86">
              Pareto Sweep · Ring vs Tree vs NVLS vs PAT
            </p>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="sc-mono-caps rounded-full border border-white/[0.08] bg-black/25 px-2 py-1 text-[7.5px] text-white/42">
            {source}
          </span>
          {onSweep ? (
            <button
              type="button"
              onClick={onSweep}
              disabled={sweeping}
              className="sc-mono inline-flex h-7 items-center gap-1.5 rounded-lg border border-white/[0.08] bg-white/[0.035] px-2 text-[9.5px] text-white/62 transition-colors hover:border-white/20 hover:text-white disabled:opacity-45"
            >
              <RefreshCw size={10} className={sweeping ? 'animate-spin' : ''} />
              {sweeping ? 'Sweeping' : 'Re-sweep'}
            </button>
          ) : null}
        </div>
      </div>

      {runs.length === 0 ? (
        <p className="sc-mono mt-6 text-center text-[10px] text-white/36">No algorithm candidates available for this collective.</p>
      ) : (
        <div className="mt-2 grid gap-3 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)]">
          {/* Scatter */}
          <div className="rounded-xl border border-white/[0.06] bg-[#070a0d]/70 p-1.5">
            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="block w-full"
              role="img"
              aria-label={`Pareto scatter of ${runs.length} algorithms; best is ${bestRun?.name ?? 'n/a'} at ${bestRun?.stepMs.toFixed(2) ?? '0'} ms and ${((bestRun?.mfu ?? 0) * 100).toFixed(1)} percent MFU`}
            >
              {/* Grid */}
              {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                const x = PAD.left + plotW * f;
                const y = PAD.top + plotH * f;
                const xVal = bounds.minX + (bounds.maxX - bounds.minX) * f;
                const yVal = bounds.maxY - (bounds.maxY - bounds.minY) * f;
                return (
                  <g key={f}>
                    <line x1={x} y1={PAD.top} x2={x} y2={PAD.top + plotH} stroke="rgba(255,255,255,0.055)" strokeWidth={1} />
                    <line x1={PAD.left} y1={y} x2={PAD.left + plotW} y2={y} stroke="rgba(255,255,255,0.055)" strokeWidth={1} />
                    <text x={x} y={H - 10} textAnchor="middle" fill="rgba(255,255,255,0.34)" fontSize={7.5} fontFamily="JetBrains Mono, monospace">
                      {xVal.toFixed(1)}
                    </text>
                    <text x={PAD.left - 6} y={y + 2.5} textAnchor="end" fill="rgba(255,255,255,0.34)" fontSize={7.5} fontFamily="JetBrains Mono, monospace">
                      {yVal.toFixed(0)}%
                    </text>
                  </g>
                );
              })}
              <text x={PAD.left + plotW / 2} y={H - 1.5} textAnchor="middle" fill="rgba(255,255,255,0.28)" fontSize={7} fontFamily="JetBrains Mono, monospace">
                STEP TIME (ms) - LOWER IS BETTER
              </text>

              {/* Pareto frontier */}
              {frontier.length > 1 ? (
                <path d={frontierPath} fill="none" stroke="#B4F558" strokeOpacity={0.55} strokeWidth={1.5} strokeDasharray="4 3" />
              ) : null}

              {/* Points */}
              {runs.map((run, index) => {
                const cx = xOf(run.stepMs);
                const cy = yOf(run.mfu);
                const isCurrent = run.algorithm === currentAlgorithm;
                const isBest = Boolean(run.best);
                const color = colorFor(run, index);
                const active = hovered === run.algorithm || isCurrent || isBest;
                const labelAbove = cy > PAD.top + 22;
                return (
                  <g
                    key={run.algorithm}
                    className="cursor-pointer"
                    onClick={() => onApplyAlgorithm?.(run.algorithm)}
                    onMouseEnter={() => setHovered(run.algorithm)}
                    onMouseLeave={() => setHovered(null)}
                  >
                    {isBest || isCurrent ? (
                      <circle cx={cx} cy={cy} r={active ? 11 : 8} fill={color} fillOpacity={0.16} />
                    ) : null}
                    <circle cx={cx} cy={cy} r={active ? 5.4 : 4.2} fill={color} stroke="#050607" strokeWidth={1.4} />
                    <text
                      x={cx}
                      y={labelAbove ? cy - 9 : cy + 15}
                      textAnchor="middle"
                      fill={active ? '#FFFFFF' : 'rgba(255,255,255,0.55)'}
                      fontSize={8}
                      fontWeight={isBest || isCurrent ? 700 : 500}
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {run.label}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Ranked list */}
          <div className="flex flex-col gap-1.5">
            {runs.map((run, index) => {
              const isCurrent = run.algorithm === currentAlgorithm;
              const isBest = Boolean(run.best);
              const deltaPct = bestRun && bestRun.stepMs > 0 ? ((run.stepMs - bestRun.stepMs) / bestRun.stepMs) * 100 : 0;
              return (
                <button
                  key={run.algorithm}
                  type="button"
                  data-testid="pareto-row"
                  onClick={() => onApplyAlgorithm?.(run.algorithm)}
                  className={[
                    'group rounded-xl border px-2.5 py-2 text-left transition-all duration-200',
                    isCurrent
                      ? 'border-[#FF2E74]/40 bg-[#FF0F5B]/[0.07]'
                      : isBest
                        ? 'border-[#B4F558]/30 bg-[#0F291E]/40 hover:bg-[#0F291E]/60'
                        : 'border-white/[0.06] bg-white/[0.022] hover:border-white/[0.14] hover:bg-white/[0.045]',
                  ].join(' ')}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex min-w-0 items-center gap-1.5">
                      <span
                        className="size-2 shrink-0 rounded-full"
                        style={{ backgroundColor: colorFor(run, index) }}
                      />
                      <span className="truncate text-[11px] font-semibold text-white/86">{run.name}</span>
                      {isBest ? (
                        <span className="sc-mono inline-flex shrink-0 items-center gap-0.5 rounded-full border border-[#B4F558]/25 bg-[#0F291E]/60 px-1.5 py-0.5 text-[7.5px] text-[#B4F558]">
                          <Trophy size={8} /> best
                        </span>
                      ) : null}
                      {isCurrent ? (
                        <span className="sc-mono inline-flex shrink-0 items-center gap-0.5 rounded-full border border-[#FF2E74]/30 bg-[#FF0F5B]/12 px-1.5 py-0.5 text-[7.5px] text-[#FF8FB3]">
                          <Check size={8} /> active
                        </span>
                      ) : null}
                    </span>
                    <span className="sc-mono shrink-0 text-right text-[10px] tabular-nums text-white/86">
                      {run.stepMs.toFixed(2)} ms
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-center gap-2">
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/[0.055]">
                      <div
                        className="h-full rounded-full transition-[width] duration-500"
                        style={{
                          width: `${Math.max(4, (run.stepMs / slowest) * 100)}%`,
                          backgroundColor: colorFor(run, index),
                          opacity: isCurrent || isBest ? 0.95 : 0.62,
                        }}
                      />
                    </div>
                    <span className="sc-mono w-[74px] shrink-0 text-right text-[8.5px] tabular-nums text-[#B4F558]">
                      {(run.mfu * 100).toFixed(1)}% MFU
                    </span>
                    <span className="sc-mono hidden w-[52px] shrink-0 text-right text-[8.5px] tabular-nums text-white/34 sm:inline">
                      {deltaPct <= 0.05 ? 'baseline' : `+${deltaPct.toFixed(1)}%`}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      <div className="sc-mono mt-2.5 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-white/[0.06] pt-2 text-[8.5px] text-white/38">
        <span className="inline-flex items-center gap-1.5">
          <LegendMarker shape="stripe" color="#FF2E74" size={10} /> active algorithm
        </span>
        <span className="inline-flex items-center gap-1.5">
          <LegendMarker shape="diamond" color="#B4F558" size={10} /> Pareto optimal
        </span>
        <span className="ml-auto hidden text-white/26 sm:inline">click a point or row to apply algorithm</span>
      </div>
    </section>
  );
}

export default ParetoSweep;
