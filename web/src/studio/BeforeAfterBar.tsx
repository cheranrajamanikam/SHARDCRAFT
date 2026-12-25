import { ArrowRight, Sparkles } from 'lucide-react';
import type { BeforeAfterMetrics } from '../types';

export interface BeforeAfterBarProps {
  beforeAfter: BeforeAfterMetrics;
  className?: string;
}

function clampPct(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(4, Math.min(100, value));
}

/**
 * Before-vs-After MFU & Step-Time comparison pill bar. Compares the naive
 * baseline (unfused, exposed communication) against the Shardy-optimized
 * schedule with proportional pill fills and tabular delta badges.
 */
export function BeforeAfterBar({ beforeAfter, className = '' }: BeforeAfterBarProps) {
  const stepDeltaPct =
    beforeAfter.naiveStepMs > 0
      ? ((beforeAfter.optimizedStepMs - beforeAfter.naiveStepMs) / beforeAfter.naiveStepMs) * 100
      : 0;
  const mfuDeltaPts = (beforeAfter.optimizedMfu - beforeAfter.naiveMfu) * 100;
  const stepScale = Math.max(beforeAfter.naiveStepMs, beforeAfter.optimizedStepMs, 0.001);
  const mfuScale = Math.max(beforeAfter.naiveMfu, beforeAfter.optimizedMfu, 0.001);
  const faster = stepDeltaPct <= 0;

  return (
    <section
      aria-label="Before versus after comparison"
      data-testid="before-after"
      className={['studio-panel rounded-[1.4rem] p-3.5', className].join(' ')}
    >
      <div className="flex items-center justify-between gap-2">
        <p className="sc-mono-caps flex items-center gap-1.5 text-[8px] text-white/38">
          <Sparkles size={10} className="text-[#B4F558]" /> Before vs After
        </p>
        <span
          className={[
            'sc-mono rounded-full border px-2 py-0.5 text-[8.5px] font-semibold',
            faster
              ? 'border-[#B4F558]/28 bg-[#0F291E]/60 text-[#B4F558]'
              : 'border-[#FF2E74]/28 bg-[#FF0F5B]/10 text-[#FF8FB3]',
          ].join(' ')}
        >
          {stepDeltaPct >= 0 ? '+' : '−'}
          {Math.abs(stepDeltaPct).toFixed(1)}% step
        </span>
      </div>

      {/* Step-time pill comparison */}
      <div className="mt-3">
        <div className="flex items-center justify-between text-[9.5px]">
          <span className="sc-mono-caps text-white/34">Step Time</span>
          <span className="sc-mono text-white/44">
            {beforeAfter.naiveStepMs.toFixed(2)} ms <ArrowRight size={9} className="inline" />{' '}
            <span className="font-semibold text-white/88">{beforeAfter.optimizedStepMs.toFixed(2)} ms</span>
          </span>
        </div>
        <div className="mt-1.5 flex h-2.5 items-center gap-1.5" role="img" aria-label={`Step time improved from ${beforeAfter.naiveStepMs.toFixed(2)} to ${beforeAfter.optimizedStepMs.toFixed(2)} milliseconds`}>
          <div className="h-2 flex-1 overflow-hidden rounded-full bg-white/[0.045]">
            <div
              className="h-full rounded-full bg-white/22"
              style={{ width: `${clampPct((beforeAfter.naiveStepMs / stepScale) * 100)}%` }}
            />
          </div>
          <div className="h-2 flex-1 overflow-hidden rounded-full bg-white/[0.045]">
            <div
              className="h-full rounded-full bg-gradient-to-r from-[#FF2E74] via-[#F59E0B] to-[#B4F558]"
              style={{ width: `${clampPct((beforeAfter.optimizedStepMs / stepScale) * 100)}%` }}
            />
          </div>
        </div>
        <div className="sc-mono mt-1 flex justify-between text-[7.5px] uppercase tracking-[0.12em] text-white/26">
          <span>Naive</span>
          <span>Shardy-optimized</span>
        </div>
      </div>

      {/* MFU pill comparison */}
      <div className="mt-3 border-t border-white/[0.06] pt-2.5">
        <div className="flex items-center justify-between text-[9.5px]">
          <span className="sc-mono-caps text-white/34">MFU</span>
          <span className="sc-mono text-white/44">
            {(beforeAfter.naiveMfu * 100).toFixed(1)}% <ArrowRight size={9} className="inline" />{' '}
            <span className="font-semibold text-[#B4F558]">{(beforeAfter.optimizedMfu * 100).toFixed(1)}%</span>
            <span className="ml-1.5 rounded-md border border-[#B4F558]/22 bg-[#0F291E]/55 px-1.5 py-0.5 text-[8px] text-[#B4F558]">
              {mfuDeltaPts >= 0 ? '+' : ''}
              {mfuDeltaPts.toFixed(1)} pts
            </span>
          </span>
        </div>
        <div className="mt-1.5 flex h-2.5 items-center gap-1.5" role="img" aria-label={`MFU improved from ${(beforeAfter.naiveMfu * 100).toFixed(1)} to ${(beforeAfter.optimizedMfu * 100).toFixed(1)} percent`}>
          <div className="h-2 flex-1 overflow-hidden rounded-full bg-white/[0.045]">
            <div
              className="h-full rounded-full bg-[#FF2E74]/70"
              style={{ width: `${clampPct((beforeAfter.naiveMfu / mfuScale) * 100)}%` }}
            />
          </div>
          <div className="h-2 flex-1 overflow-hidden rounded-full bg-white/[0.045]">
            <div
              className="h-full rounded-full bg-[#B4F558]"
              style={{ width: `${clampPct((beforeAfter.optimizedMfu / mfuScale) * 100)}%` }}
            />
          </div>
        </div>
      </div>

      <div className="sc-mono mt-2.5 flex items-center justify-between border-t border-white/[0.06] pt-2 text-[8px] text-white/32">
        <span>
          Exposed comm: {beforeAfter.naiveExposedCommMs.toFixed(2)} →{' '}
          <span className="text-white/62">{beforeAfter.optimizedExposedCommMs.toFixed(2)} ms</span>
        </span>
        <span>
          Congested: {beforeAfter.naiveCongestedLinks} →{' '}
          <span className={beforeAfter.optimizedCongestedLinks > beforeAfter.naiveCongestedLinks ? 'text-[#FF8FB3]' : 'text-[#B4F558]'}>
            {beforeAfter.optimizedCongestedLinks}
          </span>
        </span>
      </div>
    </section>
  );
}

export default BeforeAfterBar;
