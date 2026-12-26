import { useState } from 'react';
import { AlertTriangle, MemoryStick, ShieldCheck } from 'lucide-react';
import type { HbmBreakdown } from '../types';
import { LegendMarker } from './LegendMarker';
import type { LegendShape } from './LegendMarker';

export interface HbmBarProps {
  hbm: HbmBreakdown;
  className?: string;
}

interface SegmentDef {
  id: 'weights' | 'activations' | 'kv' | 'optimizer';
  label: string;
  color: string;
  shape: LegendShape;
  pattern: string;
}

const SEGMENTS: SegmentDef[] = [
  { id: 'weights', label: 'Weights', color: '#B4F558', shape: 'square', pattern: 'none' },
  {
    id: 'activations',
    label: 'Activations',
    color: '#38BDF8',
    shape: 'circle',
    pattern: 'repeating-linear-gradient(135deg, rgba(5,6,7,0.34) 0 2px, transparent 2px 6px)',
  },
  {
    id: 'kv',
    label: 'KV-Cache',
    color: '#A855F7',
    shape: 'diamond',
    pattern: 'repeating-linear-gradient(45deg, rgba(5,6,7,0.36) 0 2px, transparent 2px 7px)',
  },
  {
    id: 'optimizer',
    label: 'Optimizer',
    color: '#F59E0B',
    shape: 'triangle',
    pattern: 'repeating-linear-gradient(0deg, rgba(5,6,7,0.38) 0 1.5px, transparent 1.5px 4.5px)',
  },
];

/**
 * Per-chip HBM memory stacked bar. Displays Weights, Activations, KV-Cache
 * and Optimizer allocations for a selectable rank against the device HBM
 * capacity with a crimson OOM threshold marker and over-threshold warning.
 */
export function HbmBar({ hbm, className = '' }: HbmBarProps) {
  const ranks = hbm.perRank.length > 0 ? hbm.perRank : null;
  const [rankIndex, setRankIndex] = useState(0);
  const [lastKey, setLastKey] = useState(`${hbm.capacityGB}:${hbm.peakGB}:${ranks?.length ?? 0}`);
  const currentKey = `${hbm.capacityGB}:${hbm.peakGB}:${ranks?.length ?? 0}`;
  if (currentKey !== lastKey) {
    setLastKey(currentKey);
    setRankIndex(0);
  }

  const chip = ranks ? ranks[Math.min(rankIndex, ranks.length - 1)] : null;
  const values = {
    weights: chip?.weightsGB ?? hbm.weightsGB,
    activations: chip?.activationsGB ?? hbm.activationsGB,
    kv: chip?.kvCacheGB ?? hbm.kvCacheGB,
    optimizer: chip?.optimizerGB ?? hbm.optimizerGB,
  };
  const total = values.weights + values.activations + values.kv + values.optimizer;
  const capacity = Math.max(0.001, hbm.capacityGB);
  const scaleMax = Math.max(capacity * 1.04, total * 1.02);
  const capacityPct = (capacity / scaleMax) * 100;
  const overCapacity = total > capacity;
  const utilizationPct = (total / capacity) * 100;
  const headroomGB = capacity - total;

  return (
    <section
      aria-label="Per-chip HBM memory stacked bar"
      data-testid="hbm-bar"
      className={['studio-panel rounded-[1.4rem] p-4', className].join(' ')}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="grid size-7 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#A855F7]">
            <MemoryStick size={14} strokeWidth={2} />
          </span>
          <div>
            <p className="sc-mono-caps text-[8px] text-white/38">Memory Budget</p>
            <p className="text-[12.5px] font-semibold leading-tight text-white/86">Per-Chip HBM Stacked Bar</p>
          </div>
        </div>
        <span
          className={[
            'sc-mono inline-flex items-center gap-1 rounded-full border px-2 py-1 text-[8.5px] font-semibold',
            overCapacity || hbm.oom
              ? 'border-[#FF2E74]/30 bg-[#FF0F5B]/12 text-[#FF8FB3]'
              : 'border-[#B4F558]/25 bg-[#0F291E]/55 text-[#B4F558]',
          ].join(' ')}
        >
          {overCapacity || hbm.oom ? <AlertTriangle size={10} /> : <ShieldCheck size={10} />}
          {overCapacity || hbm.oom ? 'OOM risk' : 'Fits in HBM'}
        </span>
      </div>

      {/* Rank selector */}
      {ranks && ranks.length > 1 ? (
        <div className="mt-3 flex flex-wrap items-center gap-1" role="group" aria-label="Select chip rank for HBM breakdown">
          {ranks.map((r, idx) => (
            <button
              key={r.rank}
              type="button"
              onClick={() => setRankIndex(idx)}
              aria-pressed={idx === rankIndex}
              className={[
                'sc-mono rounded-lg border px-2 py-1 text-[9px] transition-colors',
                idx === rankIndex
                  ? 'border-[#A855F7]/45 bg-[#A855F7]/15 text-white'
                  : 'border-white/[0.06] bg-white/[0.02] text-white/42 hover:text-white/78',
              ].join(' ')}
            >
              Chip {r.rank}
            </button>
          ))}
        </div>
      ) : null}

      {/* Stacked bar */}
      <div className="mt-3.5">
        <div className="flex items-center justify-between text-[9.5px]">
          <span className="sc-mono-caps text-white/34">
            {chip ? `Rank ${chip.rank} allocation` : 'Per-chip allocation'}
          </span>
          <span className="sc-mono text-white/48">
            <span className={overCapacity ? 'font-semibold text-[#FF8FB3]' : 'font-semibold text-white/88'}>
              {total.toFixed(1)} GB
            </span>{' '}
            / {capacity.toFixed(0)} GB · {utilizationPct.toFixed(0)}%
          </span>
        </div>

        <div
          className="relative mt-2 h-8 w-full overflow-hidden rounded-xl border border-white/[0.07] bg-[#0b0f13]"
          role="img"
          aria-label={`Stacked HBM usage: weights ${values.weights.toFixed(1)} GB, activations ${values.activations.toFixed(
            1,
          )} GB, KV cache ${values.kv.toFixed(1)} GB, optimizer ${values.optimizer.toFixed(1)} GB, capacity ${capacity.toFixed(
            0,
          )} GB`}
        >
          {/* Capacity shaded region */}
          <div
            className="absolute inset-y-0 left-0 bg-white/[0.025]"
            style={{ width: `${capacityPct}%` }}
            aria-hidden="true"
          />
          {/* Stacked segments */}
          <div className="absolute inset-y-0 left-0 flex" style={{ width: `${(total / scaleMax) * 100}%` }}>
            {SEGMENTS.map((seg) => {
              const value = values[seg.id];
              const widthPct = total > 0 ? (value / total) * 100 : 0;
              if (widthPct <= 0) return null;
              return (
                <div
                  key={seg.id}
                  className="h-full transition-[width] duration-500 ease-out"
                  style={{
                    width: `${widthPct}%`,
                    background: `linear-gradient(180deg, ${seg.color}, ${seg.color}cc)`,
                    backgroundImage: seg.pattern === 'none' ? undefined : seg.pattern,
                    boxShadow: 'inset -1px 0 0 rgba(5,6,7,0.65)',
                  }}
                  title={`${seg.label}: ${value.toFixed(2)} GB`}
                />
              );
            })}
          </div>
          {/* OOM threshold marker */}
          <div
            className="absolute inset-y-0 z-10 w-[2px] bg-[#FF2E74] shadow-[0_0_10px_rgba(255,46,116,0.9)]"
            style={{ left: `calc(${capacityPct}% - 1px)` }}
            aria-hidden="true"
          />
          {overCapacity ? (
            <div
              className="absolute inset-y-0 right-0 z-0 opacity-60"
              style={{
                left: `${capacityPct}%`,
                backgroundImage:
                  'repeating-linear-gradient(135deg, rgba(255,46,116,0.34) 0 5px, rgba(255,46,116,0.08) 5px 10px)',
              }}
              aria-hidden="true"
            />
          ) : null}
        </div>

        <div className="sc-mono mt-1 flex justify-between text-[7.5px] uppercase tracking-[0.1em] text-white/26">
          <span>0 GB</span>
          <span className="text-[#FF8FB3]">OOM threshold {capacity.toFixed(0)} GB</span>
          <span>{scaleMax.toFixed(0)} GB</span>
        </div>
      </div>

      {/* Legend rows */}
      <div className="mt-3 grid grid-cols-2 gap-1.5">
        {SEGMENTS.map((seg) => {
          const value = values[seg.id];
          const share = capacity > 0 ? (value / capacity) * 100 : 0;
          return (
            <div
              key={seg.id}
              className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.05] bg-white/[0.022] px-2 py-1.5"
            >
              <span className="sc-mono flex items-center gap-1.5 text-[9px] text-white/58">
                <LegendMarker shape={seg.shape} color={seg.color} size={10} />
                {seg.label}
              </span>
              <span className="sc-mono text-[9px] tabular-nums text-white/82">
                {value.toFixed(2)} GB
                <span className="ml-1 text-white/30">{share.toFixed(0)}%</span>
              </span>
            </div>
          );
        })}
      </div>

      <div className="sc-mono mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-2 text-[8.5px]">
        <span className="text-white/38">
          Peak across ranks: <span className="text-white/78">{hbm.peakGB.toFixed(2)} GB</span>
        </span>
        <span className={headroomGB < 0 ? 'text-[#FF8FB3]' : 'text-[#B4F558]'}>
          {headroomGB < 0
            ? `${Math.abs(headroomGB).toFixed(2)} GB over capacity`
            : `${headroomGB.toFixed(2)} GB headroom`}
        </span>
      </div>
    </section>
  );
}

export default HbmBar;
