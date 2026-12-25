import { motion } from 'framer-motion';
import { CircleCheck, Crown, Layers, Timer, TriangleAlert, Waypoints } from 'lucide-react';
import { TiltCard } from '../motion/TiltCard';

export const HERO_FROM_METRICS = {
  label: 'From this',
  mfu: '31.4%',
  commBubble: '41%',
  congestedLinks: '18',
  step: '1.84s',
} as const;

export const HERO_TO_METRICS = {
  label: 'To this',
  mfu: '68.2%',
  commBubble: '3.1%',
  congestedLinks: '0',
  step: '0.85s',
} as const;

const FROM_BARS = [18, 26, 14, 30, 22, 34, 19, 28, 16, 32, 24, 21];
const TO_BARS = [58, 66, 62, 74, 68, 80, 72, 84, 76, 86, 81, 88];

function MfuSpark({ bars, tone }: { bars: number[]; tone: 'crimson' | 'lime' }) {
  const stroke = tone === 'lime' ? '#B4F558' : '#FF5C8D';
  const points = bars
    .map((v, i) => {
      const x = (i / (bars.length - 1)) * 96 + 2;
      const y = 40 - (v / 100) * 36;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  return (
    <svg viewBox="0 0 100 44" className="h-12 w-24 shrink-0 overflow-visible" aria-hidden="true">
      <defs>
        <linearGradient id={`spark-${tone}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor={stroke} stopOpacity="0.35" />
          <stop offset="1" stopColor={stroke} stopOpacity="0" />
        </linearGradient>
      </defs>
      <polygon points={`2,42 ${points} 98,42`} fill={`url(#spark-${tone})`} />
      <polyline points={points} fill="none" stroke={stroke} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      <circle
        cx={98}
        cy={40 - (bars[bars.length - 1] / 100) * 36}
        r="2.4"
        fill={stroke}
        stroke="#07090b"
        strokeWidth="1"
      />
    </svg>
  );
}

interface MetricRow {
  icon: typeof Timer;
  label: string;
  value: string;
  valueClass: string;
}

/**
 * Twin pointer-tracked 3D tilted dark-glass "From this → To this" stat cards
 * (Reference 1 hero craft). The naive card is matte obsidian; the optimized
 * card wears a glowing crimson crown.
 */
export function HeroStatCards() {
  const fromRows: MetricRow[] = [
    { icon: Waypoints, label: 'Comm Bubble', value: HERO_FROM_METRICS.commBubble, valueClass: 'text-[#FF5C8D]' },
    { icon: Layers, label: 'Congested Links', value: HERO_FROM_METRICS.congestedLinks, valueClass: 'text-[#FF5C8D]' },
    { icon: Timer, label: 'Step Time', value: HERO_FROM_METRICS.step, valueClass: 'text-white/80' },
  ];
  const toRows: MetricRow[] = [
    { icon: Waypoints, label: 'Comm Bubble', value: HERO_TO_METRICS.commBubble, valueClass: 'text-[#B4F558]' },
    { icon: Layers, label: 'Congested Links', value: HERO_TO_METRICS.congestedLinks, valueClass: 'text-[#B4F558]' },
    { icon: Timer, label: 'Step Time', value: HERO_TO_METRICS.step, valueClass: 'text-white' },
  ];

  return (
    <div className="relative mx-auto w-full max-w-[520px] lg:max-w-none" data-testid="hero-stat-cards">
      <div className="pointer-events-none absolute left-1/2 top-1/2 -z-10 h-[440px] w-[440px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#FF0F5B]/[0.14] blur-[120px]" />

      {/* FROM THIS — matte obsidian */}
      <motion.div
        initial={{ opacity: 0, y: 26 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.85, delay: 0.15, ease: [0.16, 1, 0.3, 1] }}
        className="relative z-10 lg:-mr-12 lg:rotate-[-1.4deg]"
      >
        <TiltCard rim="neutral" intensity={8} lift={5} cardClassName="p-5 sm:p-6">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <span className="size-2 rounded-full bg-white/30" />
              <span className="sc-mono-caps text-white/65">{HERO_FROM_METRICS.label}</span>
            </div>
            <span className="sc-mono-caps text-[9.5px] text-white/32">Naive · unsharded</span>
          </div>

          <div className="mt-4 flex items-end justify-between gap-4">
            <div>
              <div className="sc-mono-caps text-[10px] text-white/35">Cluster MFU</div>
              <div className="sc-num-xl mt-1 text-[2.55rem] leading-none text-white/65">
                {HERO_FROM_METRICS.mfu.replace('%', '')}
                <span className="text-[1.35rem] text-white/45">%</span>
              </div>
            </div>
            <MfuSpark bars={FROM_BARS} tone="crimson" />
          </div>

          <div className="mt-4 divide-y divide-white/[0.06] border-t border-white/[0.06]">
            {fromRows.map((row) => (
              <div key={row.label} className="flex items-center justify-between py-2.5">
                <span className="flex items-center gap-2 text-[12.5px] text-white/48">
                  <row.icon size={13.5} strokeWidth={1.9} className="text-white/32" />
                  {row.label}
                </span>
                <span className={['sc-mono text-[13.5px] font-semibold', row.valueClass].join(' ')}>{row.value}</span>
              </div>
            ))}
          </div>

          <div className="mt-3.5 flex items-center gap-2 rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2">
            <TriangleAlert size={13} className="shrink-0 text-[#FF5C8D]" />
            <span className="text-[11.5px] leading-snug text-white/45">
              Unsharded SPMD · exposed comm and barrier bubbles dominate
            </span>
          </div>
        </TiltCard>
      </motion.div>

      {/* TO THIS — crimson-crowned */}
      <motion.div
        initial={{ opacity: 0, y: 30 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.85, delay: 0.32, ease: [0.16, 1, 0.3, 1] }}
        className="relative z-20 -mt-3 lg:-mt-5 lg:ml-14 lg:rotate-[1.2deg]"
      >
        <TiltCard rim="crimson" intensity={11} lift={7} cardClassName="p-5 sm:p-6">
          {/* Crimson crown */}
          <span
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-10 top-0 h-[2px] rounded-full bg-gradient-to-r from-transparent via-[#FF0F5B] to-transparent"
          />
          <span
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-16 -top-1.5 h-4 rounded-full bg-[#FF0F5B]/50 blur-lg"
          />

          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <span className="relative flex size-2">
                <span className="absolute inline-flex size-full animate-ping rounded-full bg-[#FF0F5B] opacity-60" />
                <span className="relative inline-flex size-2 rounded-full bg-[#FF0F5B]" />
              </span>
              <span className="sc-mono-caps text-white">{HERO_TO_METRICS.label}</span>
            </div>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[#FF0F5B]/35 bg-[#FF0F5B]/12 px-2.5 py-1">
              <Crown size={11} className="text-[#FF2E74]" />
              <span className="sc-mono-caps text-[9.5px] text-[#FF8FB3]">Auto-sharded</span>
            </span>
          </div>

          <div className="mt-4 flex items-end justify-between gap-4">
            <div>
              <div className="sc-mono-caps text-[10px] text-white/40">Cluster MFU</div>
              <div className="sc-num-xl mt-1 text-[2.85rem] leading-none text-[#B4F558] [text-shadow:0_0_36px_rgba(180,245,88,0.35)]">
                {HERO_TO_METRICS.mfu.replace('%', '')}
                <span className="text-[1.45rem] text-[#B4F558]/70">%</span>
              </div>
            </div>
            <MfuSpark bars={TO_BARS} tone="lime" />
          </div>

          <div className="mt-4 divide-y divide-white/[0.06] border-t border-white/[0.06]">
            {toRows.map((row) => (
              <div key={row.label} className="flex items-center justify-between py-2.5">
                <span className="flex items-center gap-2 text-[12.5px] text-white/55">
                  <row.icon size={13.5} strokeWidth={1.9} className="text-white/38" />
                  {row.label}
                </span>
                <span className={['sc-mono text-[13.5px] font-semibold', row.valueClass].join(' ')}>{row.value}</span>
              </div>
            ))}
          </div>

          <div className="mt-3.5 flex items-center gap-2 rounded-xl border border-[#B4F558]/20 bg-[#0F291E]/60 px-3 py-2">
            <CircleCheck size={13} className="shrink-0 text-[#B4F558]" />
            <span className="text-[11.5px] leading-snug text-white/60">
              Shardy propagation + PAT / NVLS · overlap hides every collective
            </span>
          </div>
        </TiltCard>
      </motion.div>

      {/* Seam connector badge */}
      <div className="pointer-events-none absolute left-1/2 top-1/2 z-30 hidden -translate-x-[188%] -translate-y-1/2 lg:block">
        <span className="grid size-9 place-items-center rounded-full border border-white/15 bg-[#0A0D0E] shadow-[0_0_30px_-6px_rgba(255,15,91,0.8)]">
          <span className="sc-mono text-[9px] font-bold tracking-[0.08em] text-[#FF2E74]">→</span>
        </span>
      </div>
    </div>
  );
}

export default HeroStatCards;
