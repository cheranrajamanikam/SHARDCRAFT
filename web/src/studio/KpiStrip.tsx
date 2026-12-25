import { Activity, Gauge, MemoryStick, Timer, TrendingDown, TrendingUp } from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import type { SimulationResult } from '../types';

export interface KpiStripProps {
  result: SimulationResult;
}

interface KpiCardModel {
  id: string;
  label: string;
  value: string;
  unit: string;
  sub: string;
  delta?: string;
  deltaTone?: 'good' | 'bad' | 'neutral';
  icon: LucideIcon;
  accent: string;
  bars: number[];
}

function buildBars(seed: number, trend: 'up' | 'down' | 'wave'): number[] {
  const out: number[] = [];
  for (let i = 0; i < 14; i++) {
    const base = trend === 'up' ? 0.28 + (i / 13) * 0.58 : trend === 'down' ? 0.86 - (i / 13) * 0.52 : 0.5;
    const wave = 0.12 * Math.sin(i * 1.3 + seed);
    out.push(Math.max(0.14, Math.min(0.96, base + wave)));
  }
  return out;
}

/**
 * Four-card top KPI strip: Step Time, Exposed Comm, Aggregate BW, Peak HBM.
 * Uses tabular mono figures, before/after deltas and compact meter strips for
 * instant cockpit legibility.
 */
export function KpiStrip({ result }: KpiStripProps) {
  const { summary, beforeAfter, hbm, links, topologyId, activeAxes } = result;
  const topo = result.graph.mesh;
  const activeLinks = links.filter((l) => l.status !== 'down');
  const aggBandwidthGBs = Math.max(
    0,
    activeLinks.reduce((acc, link) => acc + link.bandwidthGBs, 0) / 2,
  );

  const exposedPct = summary.stepMs > 0 ? (summary.exposedCommMs / summary.stepMs) * 100 : 0;
  const naiveExposedPct =
    beforeAfter.naiveStepMs > 0
      ? (beforeAfter.naiveExposedCommMs / beforeAfter.naiveStepMs) * 100
      : 0;
  const stepDelta = beforeAfter.optimizedStepMs - beforeAfter.naiveStepMs;
  const hbmPct = Math.min(120, (hbm.peakGB / Math.max(0.001, hbm.capacityGB)) * 100);

  const cards: KpiCardModel[] = [
    {
      id: 'step-time',
      label: 'Step Time',
      value: summary.stepMs.toFixed(2),
      unit: 'ms',
      sub: `${(summary.peakTflops * summary.mfu / 1000).toFixed(1)} PF effective · ${summary.ranks} ranks`,
      delta: `${stepDelta <= 0 ? '−' : '+'}${Math.abs(stepDelta).toFixed(2)} ms vs naive`,
      deltaTone: stepDelta <= 0 ? 'good' : 'bad',
      icon: Timer,
      accent: '#38BDF8',
      bars: buildBars(1.2, 'down'),
    },
    {
      id: 'exposed-comm',
      label: 'Exposed Comm',
      value: exposedPct.toFixed(1),
      unit: '%',
      sub: `${summary.exposedCommMs.toFixed(2)} ms exposed · ${summary.overlapMs.toFixed(2)} ms overlapped`,
      delta: `${naiveExposedPct > 0 ? (exposedPct - naiveExposedPct).toFixed(1) : '0.0'} pts vs naive`,
      deltaTone: exposedPct <= naiveExposedPct ? 'good' : 'bad',
      icon: Activity,
      accent: '#FF2E74',
      bars: buildBars(2.6, 'down'),
    },
    {
      id: 'aggregate-bw',
      label: 'Aggregate BW',
      value: (aggBandwidthGBs / 1000).toFixed(2),
      unit: 'TB/s',
      sub: `${activeLinks.length} active links · ${topo.axes.map((a) => `${a.name}=${a.size}`).join(' × ')}`,
      delta: `${(summary.mfu * 100).toFixed(1)}% MFU · ${activeAxes.length} axes`,
      deltaTone: 'neutral',
      icon: Gauge,
      accent: '#B4F558',
      bars: buildBars(0.7, 'up'),
    },
    {
      id: 'peak-hbm',
      label: 'Peak HBM',
      value: hbm.peakGB.toFixed(1),
      unit: 'GB',
      sub: `${hbmPct.toFixed(0)}% of ${hbm.capacityGB.toFixed(0)} GB capacity per rank`,
      delta: hbm.oom ? 'OOM threshold exceeded' : 'Within safe headroom',
      deltaTone: hbm.oom ? 'bad' : 'good',
      icon: MemoryStick,
      accent: hbm.oom ? '#FF0F5B' : '#A855F7',
      bars: buildBars(4.1, 'wave'),
    },
  ];

  return (
    <section aria-label="Cluster KPI strip" className="mt-3 grid gap-2.5 sm:grid-cols-2 xl:grid-cols-4">
      {cards.map((card) => {
        const Icon = card.icon;
        const toneClass =
          card.deltaTone === 'good'
            ? 'border-[#B4F558]/22 bg-[#0F291E]/55 text-[#B4F558]'
            : card.deltaTone === 'bad'
              ? 'border-[#FF0F5B]/28 bg-[#FF0F5B]/10 text-[#FF8FB3]'
              : 'border-white/[0.08] bg-white/[0.035] text-white/48';
        return (
          <article
            key={card.id}
            data-kpi={card.id}
            className="studio-panel group relative overflow-hidden rounded-[1.25rem] px-4 py-3.5"
          >
            <span
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-0 top-0 h-px opacity-70"
              style={{ background: `linear-gradient(90deg, transparent, ${card.accent}88, transparent)` }}
            />
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <Icon size={12} strokeWidth={2} style={{ color: card.accent }} />
                  <span className="sc-mono-caps text-[8.5px] text-white/40">{card.label}</span>
                </div>
                <div className="mt-2 flex items-baseline gap-1.5">
                  <span className="sc-mono text-[1.72rem] font-bold leading-none tracking-[-0.055em] text-white">
                    {card.value}
                  </span>
                  <span className="sc-mono text-[11px] font-medium text-white/42">{card.unit}</span>
                </div>
                <p className="sc-mono mt-2 truncate text-[9.5px] text-white/36" title={card.sub}>
                  {card.sub}
                </p>
              </div>

              {/* Mini meter bars */}
              <div className="flex h-11 shrink-0 items-end gap-[2.5px]" aria-hidden="true">
                {card.bars.map((b, i) => (
                  <span
                    key={i}
                    className="w-[3px] rounded-full transition-all duration-500 group-hover:opacity-100"
                    style={{
                      height: `${Math.round(b * 100)}%`,
                      backgroundColor: card.accent,
                      opacity: 0.24 + (i / card.bars.length) * 0.6,
                    }}
                  />
                ))}
              </div>
            </div>

            <div className="mt-3 flex items-center justify-between gap-2 border-t border-white/[0.055] pt-2">
              <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[9px] font-medium ${toneClass}`}>
                {card.deltaTone === 'good' ? (
                  <TrendingDown size={10} />
                ) : card.deltaTone === 'bad' ? (
                  <TrendingUp size={10} />
                ) : null}
                {card.delta}
              </span>
              <span className="sc-mono text-[8.5px] uppercase tracking-[0.14em] text-white/22">
                {result.algorithm.replace(/-/g, ' ')}
              </span>
            </div>
          </article>
        );
      })}
      <span className="sr-only">
        Topology {topologyId}, mesh {summary.mesh}, {summary.collectives} collectives, {summary.ops} ops.
      </span>
    </section>
  );
}

export default KpiStrip;
