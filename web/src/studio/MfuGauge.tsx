import { useId } from 'react';
import { Gauge, TrendingUp } from 'lucide-react';
import { PRESETS } from '../offline';
import type { SimulationResult } from '../types';

export interface MfuGaugeProps {
  result: SimulationResult;
  className?: string;
}

const CX = 130;
const CY = 132;
const RADIUS = 96;
const ARC_LENGTH = Math.PI * RADIUS;

function pointOnArc(fraction: number, radius: number): { x: number; y: number } {
  const f = Math.max(0, Math.min(1, fraction));
  const theta = Math.PI * (1 - f);
  return { x: CX + Math.cos(theta) * radius, y: CY - Math.sin(theta) * radius };
}

function arcPath(from: number, to: number, radius: number): string {
  const a = pointOnArc(from, radius);
  const b = pointOnArc(to, radius);
  return `M ${a.x.toFixed(2)} ${a.y.toFixed(2)} A ${radius} ${radius} 0 0 1 ${b.x.toFixed(2)} ${b.y.toFixed(2)}`;
}

function mfuTone(mfu: number): { color: string; label: string } {
  if (mfu >= 0.58) return { color: '#B4F558', label: 'Excellent' };
  if (mfu >= 0.44) return { color: '#F59E0B', label: 'Balanced' };
  return { color: '#FF2E74', label: 'Comm-bound' };
}

/**
 * Signature right-side semi-circular radial MFU efficiency gauge (Ref 2).
 * Renders a 180° arc with tick ladder, lime→crimson gradient progress, a
 * target-range bracket, a needle and a bold tabular readout with HFU + delta
 * vs the naive baseline.
 */
export function MfuGauge({ result, className = '' }: MfuGaugeProps) {
  const gradientId = useId();
  const mfu = Math.max(0, Math.min(1, result.summary.mfu));
  const hfu = Math.max(0, Math.min(1, result.summary.hfu));
  const preset = PRESETS.find((p) => p.id === result.presetId) ?? PRESETS[0];
  const [targetLo, targetHi] = preset.targetMfuRange;
  const tone = mfuTone(mfu);
  const needleAngle = 180 - mfu * 180; // 0deg points right; rotate from left
  const needleTip = pointOnArc(mfu, 70);
  const deltaPts = (mfu - result.beforeAfter.naiveMfu) * 100;
  const withinTarget = mfu >= targetLo && mfu <= targetHi;

  const ticks = Array.from({ length: 21 }, (_, i) => i / 20);

  return (
    <section
      aria-label="MFU efficiency gauge"
      data-testid="mfu-gauge"
      className={['studio-panel relative overflow-hidden rounded-[1.4rem] p-4', className].join(' ')}
    >
      <span
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-6 top-0 h-px"
        style={{ background: `linear-gradient(90deg, transparent, ${tone.color}99, transparent)` }}
      />

      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="grid size-7 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.04]" style={{ color: tone.color }}>
            <Gauge size={14} strokeWidth={2} />
          </span>
          <div>
            <p className="sc-mono-caps text-[8px] text-white/38">MFU Efficiency</p>
            <p className="text-[11.5px] font-semibold leading-tight text-white/86">Model FLOP Utilization</p>
          </div>
        </div>
        <span className="sc-mono-caps rounded-full border border-white/[0.08] bg-black/25 px-2 py-0.5 text-[7.5px] text-white/42">
          Ref 2
        </span>
      </div>

      <div className="relative mt-2">
        <svg
          viewBox="0 0 260 150"
          className="mx-auto block w-full max-w-[292px] overflow-visible"
          role="img"
          aria-label={`MFU ${(mfu * 100).toFixed(1)} percent, HFU ${(hfu * 100).toFixed(1)} percent, target range ${(targetLo * 100).toFixed(0)} to ${(targetHi * 100).toFixed(0)} percent`}
        >
          <defs>
            <linearGradient id={gradientId} x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#FF2E74" />
              <stop offset="52%" stopColor="#F59E0B" />
              <stop offset="100%" stopColor="#B4F558" />
            </linearGradient>
            <filter id={`${gradientId}-glow`} x="-30%" y="-30%" width="160%" height="160%">
              <feGaussianBlur stdDeviation="2.6" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Target bracket */}
          <path
            d={arcPath(targetLo, targetHi, 111)}
            fill="none"
            stroke="#B4F558"
            strokeOpacity={withinTarget ? 0.75 : 0.32}
            strokeWidth={3}
            strokeLinecap="round"
          />
          {[targetLo, targetHi].map((f) => {
            const p = pointOnArc(f, 111);
            return <circle key={f} cx={p.x} cy={p.y} r={2.2} fill="#B4F558" fillOpacity={0.85} />;
          })}

          {/* Tick ladder */}
          {ticks.map((f) => {
            const major = Math.round(f * 20) % 2 === 0;
            const inner = pointOnArc(f, major ? RADIUS - 18 : RADIUS - 12);
            const outer = pointOnArc(f, RADIUS - 8);
            const passed = f <= mfu;
            return (
              <line
                key={f}
                x1={inner.x}
                y1={inner.y}
                x2={outer.x}
                y2={outer.y}
                stroke={passed ? tone.color : '#FFFFFF'}
                strokeOpacity={passed ? 0.7 : major ? 0.28 : 0.14}
                strokeWidth={major ? 1.4 : 0.9}
                strokeLinecap="round"
              />
            );
          })}

          {/* Track */}
          <path
            d={arcPath(0, 1, RADIUS)}
            fill="none"
            stroke="#161C21"
            strokeWidth={13}
            strokeLinecap="round"
          />
          <path
            d={arcPath(0, 1, RADIUS)}
            fill="none"
            stroke="#FFFFFF"
            strokeOpacity={0.06}
            strokeWidth={1}
            strokeLinecap="round"
          />

          {/* Value arc */}
          <path
            d={arcPath(0, 1, RADIUS)}
            fill="none"
            stroke={`url(#${gradientId})`}
            strokeWidth={13}
            strokeLinecap="round"
            strokeDasharray={ARC_LENGTH}
            strokeDashoffset={ARC_LENGTH * (1 - mfu)}
            filter={`url(#${gradientId}-glow)`}
            style={{ transition: 'stroke-dashoffset 700ms cubic-bezier(0.22, 1, 0.36, 1)' }}
            data-testid="mfu-arc"
          />

          {/* Needle */}
          <g
            style={{
              transform: `rotate(${needleAngle}deg)`,
              transformOrigin: `${CX}px ${CY}px`,
              transition: 'transform 700ms cubic-bezier(0.22, 1, 0.36, 1)',
            }}
          >
            <line
              x1={CX}
              y1={CY}
              x2={needleTip.x + 16}
              y2={needleTip.y}
              stroke="#FFFFFF"
              strokeOpacity={0.82}
              strokeWidth={2}
              strokeLinecap="round"
            />
            <circle cx={CX + 74} cy={CY} r={3.4} fill={tone.color} stroke="#07090B" strokeWidth={1.4} />
          </g>
          <circle cx={CX} cy={CY} r={8} fill="#0B0E11" stroke="#FFFFFF" strokeOpacity={0.22} strokeWidth={1.2} />
          <circle cx={CX} cy={CY} r={2.8} fill={tone.color} />
        </svg>

        {/* Center readout */}
        <div className="pointer-events-none absolute inset-x-0 bottom-0 flex flex-col items-center pb-0.5">
          <div className="flex items-baseline gap-0.5">
            <span
              className="sc-mono text-[2.35rem] font-bold leading-none tracking-[-0.06em]"
              style={{ color: tone.color }}
              data-testid="mfu-value"
            >
              {(mfu * 100).toFixed(1)}
            </span>
            <span className="sc-mono text-[13px] font-semibold text-white/45">%</span>
          </div>
          <span className="sc-mono-caps mt-1 text-[7.5px] text-white/36">{tone.label}</span>
        </div>
      </div>

      <div className="mt-3 grid grid-cols-3 gap-1.5 border-t border-white/[0.06] pt-2.5">
        <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-2 py-1.5">
          <p className="sc-mono-caps text-[7px] text-white/32">HFU</p>
          <p className="sc-mono mt-0.5 text-[12px] font-semibold text-white/86">{(hfu * 100).toFixed(1)}%</p>
        </div>
        <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-2 py-1.5">
          <p className="sc-mono-caps text-[7px] text-white/32">Target</p>
          <p className="sc-mono mt-0.5 text-[12px] font-semibold text-white/86">
            {(targetLo * 100).toFixed(0)}–{(targetHi * 100).toFixed(0)}%
          </p>
        </div>
        <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-2 py-1.5">
          <p className="sc-mono-caps text-[7px] text-white/32">vs Naive</p>
          <p
            className="sc-mono mt-0.5 inline-flex items-center gap-1 text-[12px] font-semibold"
            style={{ color: deltaPts >= 0 ? '#B4F558' : '#FF8FB3' }}
          >
            <TrendingUp size={10} />
            {deltaPts >= 0 ? '+' : ''}
            {deltaPts.toFixed(1)} pts
          </p>
        </div>
      </div>
    </section>
  );
}

export default MfuGauge;
