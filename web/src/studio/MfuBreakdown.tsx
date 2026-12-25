import { Cpu, Layers3, ShieldCheck } from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import type { EfficiencyBreakdown } from '../types';

export interface MfuBreakdownProps {
  breakdown: EfficiencyBreakdown;
  className?: string;
}

interface RowModel {
  id: string;
  label: string;
  value: number;
  sub: string;
  color: string;
  icon: LucideIcon;
}

function CircularProgress({
  value,
  color,
  label,
}: {
  value: number;
  color: string;
  label: string;
}) {
  const pct = Math.max(0, Math.min(1, value));
  const r = 15;
  const circumference = 2 * Math.PI * r;
  const dashOffset = circumference * (1 - pct);
  return (
    <svg
      viewBox="0 0 38 38"
      className="size-[38px] shrink-0 -rotate-90"
      role="img"
      aria-label={`${label} ${(pct * 100).toFixed(1)} percent`}
    >
      <circle cx="19" cy="19" r={r} fill="none" stroke="#161C21" strokeWidth="4" />
      <circle
        cx="19"
        cy="19"
        r={r}
        fill="none"
        stroke={color}
        strokeWidth="4"
        strokeLinecap="round"
        strokeDasharray={circumference}
        strokeDashoffset={dashOffset}
        style={{ transition: 'stroke-dashoffset 650ms cubic-bezier(0.22, 1, 0.36, 1)' }}
      />
    </svg>
  );
}

/**
 * Three compact circular-progress breakdown rows docked under the MFU gauge:
 * Compute Utilization, Collective Overlap and Link/Memory Headroom. Each row
 * combines a donut ring, icon chip, tabular percentage and explanatory subline.
 */
export function MfuBreakdown({ breakdown, className = '' }: MfuBreakdownProps) {
  const linkHeadroom = Math.max(0, Math.min(1, breakdown.linkHeadroom));
  const memHeadroom = Math.max(0, Math.min(1, breakdown.memoryHeadroom));
  const headroom = Math.min(linkHeadroom, memHeadroom);

  const rows: RowModel[] = [
    {
      id: 'compute',
      label: 'Compute',
      value: breakdown.computeUtil,
      sub: `${(breakdown.computeUtil * 100).toFixed(1)}% of peak FLOPs sustained`,
      color: '#B4F558',
      icon: Cpu,
    },
    {
      id: 'overlap',
      label: 'Overlap',
      value: breakdown.commOverlap,
      sub: `${(breakdown.commOverlap * 100).toFixed(1)}% of collectives hidden behind compute`,
      color: '#38BDF8',
      icon: Layers3,
    },
    {
      id: 'headroom',
      label: 'Headroom',
      value: headroom,
      sub: `link ${(linkHeadroom * 100).toFixed(0)}% · HBM ${(memHeadroom * 100).toFixed(0)}% spare`,
      color: headroom < 0.15 ? '#FF2E74' : '#F59E0B',
      icon: ShieldCheck,
    },
  ];

  return (
    <section
      aria-label="Efficiency breakdown"
      data-testid="mfu-breakdown"
      className={['studio-panel rounded-[1.4rem] p-3.5', className].join(' ')}
    >
      <div className="flex items-center justify-between">
        <p className="sc-mono-caps text-[8px] text-white/38">Efficiency Breakdown</p>
        <span className="sc-mono text-[8px] text-white/28">Compute · Overlap · Headroom</span>
      </div>

      <ul className="mt-2.5 space-y-1.5">
        {rows.map((row) => {
          const Icon = row.icon;
          const pct = Math.max(0, Math.min(1, row.value));
          return (
            <li
              key={row.id}
              data-testid={`breakdown-row-${row.id}`}
              className="flex items-center gap-3 rounded-xl border border-white/[0.055] bg-white/[0.022] px-2.5 py-2"
            >
              <div className="relative grid place-items-center">
                <CircularProgress value={pct} color={row.color} label={row.label} />
                <span className="absolute grid place-items-center" style={{ color: row.color }}>
                  <Icon size={12} strokeWidth={2} />
                </span>
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-[11.5px] font-semibold text-white/84">{row.label}</span>
                  <span className="sc-mono text-[12px] font-semibold tabular-nums" style={{ color: row.color }}>
                    {(pct * 100).toFixed(1)}%
                  </span>
                </div>
                <p className="sc-mono mt-0.5 truncate text-[8.5px] text-white/34" title={row.sub}>
                  {row.sub}
                </p>
                <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-white/[0.05]">
                  <span
                    className="block h-full rounded-full transition-[width] duration-700 ease-out"
                    style={{ width: `${pct * 100}%`, backgroundColor: row.color }}
                  />
                </div>
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

export default MfuBreakdown;
