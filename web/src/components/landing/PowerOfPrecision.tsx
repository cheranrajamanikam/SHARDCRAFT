import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  CircleCheck,
  Gauge,
  Network,
  Timer,
  TrendingUp,
} from 'lucide-react';
import { PRESETS } from '../../offline';
import { studioHref } from '../../lib/routes';

const df = (v: number) => v.toFixed(2);

/**
 * "The Power of Precision" 3-column data-viz. Sticky editorial copy on the
 * left anchors three matte obsidian cards: an animated MFU bar comparison, a
 * From/To step-time widget, and a Link Bottleneck alert card.
 */
export function PowerOfPrecision() {
  const preset = PRESETS.find((p) => p.id === 'llama-405b') ?? PRESETS[0];
  const naiveMfu = preset.naiveMfu * 100;
  const optMfu = preset.optimizedMfu * 100;
  const delta = optMfu - naiveMfu;
  const naiveStep = preset.naiveStepMs;
  const optStep = preset.optimizedStepMs;
  const speedup = naiveStep / Math.max(1e-6, optStep);

  return (
    <section
      id="precision"
      className="relative isolate overflow-hidden border-b border-white/[0.06] bg-[#050507] py-24 sm:py-32"
      aria-labelledby="precision-title"
    >
      <div className="pointer-events-none absolute inset-0 -z-10" aria-hidden="true">
        <div className="absolute -left-40 top-1/4 h-[480px] w-[480px] rounded-full bg-[#4C0519]/45 blur-[140px]" />
        <div className="absolute -right-32 bottom-10 h-[420px] w-[420px] rounded-full bg-[#0F291E]/70 blur-[130px]" />
        <div className="absolute inset-0 opacity-[0.045] [background-image:linear-gradient(to_right,white_1px,transparent_1px),linear-gradient(to_bottom,white_1px,transparent_1px)] [background-size:64px_64px] [mask-image:radial-gradient(ellipse_at_center,black,transparent_78%)]" />
      </div>

      <div className="mx-auto max-w-[1320px] px-5 sm:px-8">
        <div className="grid gap-12 lg:grid-cols-12 lg:gap-10">
          {/* Sticky editorial copy */}
          <div className="lg:col-span-4">
            <div className="lg:sticky lg:top-28">
              <p className="sc-eyebrow text-[#FF5C8D]">The Power of Precision</p>
              <h2 id="precision-title" className="sc-display mt-4 text-[clamp(2.4rem,4.6vw,4.1rem)] font-extrabold leading-[0.94] tracking-[-0.052em] text-white">
                Every cycle
                <br />
                accounted for.
                <br />
                <span className="text-white/36">Nothing guessed.</span>
              </h2>
              <p className="sc-prose mt-6 max-w-[400px] text-[14.5px] leading-relaxed text-white/48">
                SHARDCRAFT replaces rules of thumb with an explicit cost model. Axis propagation,
                collective synthesis, link contention, and compute overlap all resolve against the
                same cycle clock — so the MFU you see is the MFU you ship.
              </p>

              <div className="mt-8 grid max-w-[380px] grid-cols-2 gap-3">
                <div className="rounded-2xl border border-white/[0.075] bg-white/[0.025] p-4">
                  <div className="sc-mono text-[1.6rem] font-bold leading-none tracking-[-0.05em] text-[#B4F558]">
                    +{delta.toFixed(1)}%
                  </div>
                  <div className="mt-1.5 text-[11.5px] leading-snug text-white/40">MFU lift vs naive SPMD</div>
                </div>
                <div className="rounded-2xl border border-white/[0.075] bg-white/[0.025] p-4">
                  <div className="sc-mono text-[1.6rem] font-bold leading-none tracking-[-0.05em] text-white">
                    {speedup.toFixed(2)}×
                  </div>
                  <div className="mt-1.5 text-[11.5px] leading-snug text-white/40">Faster step time</div>
                </div>
              </div>

              <Link
                to={studioHref({ preset: preset.id, topology: preset.topology, algorithm: preset.algorithm, view: 'gantt' })}
                className="group mt-8 inline-flex items-center gap-2 rounded-full border border-white/[0.12] bg-white/[0.04] px-5 py-2.5 text-[13px] font-semibold text-white/85 backdrop-blur-xl transition-all duration-300 hover:border-[#FF2E74]/45 hover:bg-white/[0.08] hover:text-white"
              >
                Verify the numbers in Studio
                <ArrowUpRight size={15} strokeWidth={2.3} className="transition-transform duration-300 group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
              </Link>
            </div>
          </div>

          {/* 3 matte obsidian cards */}
          <div className="grid gap-4 sm:grid-cols-2 lg:col-span-8 xl:grid-cols-3">
            {/* Card 1 — animated vertical bar comparison */}
            <motion.article
              initial={{ opacity: 0, y: 24 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.25 }}
              transition={{ duration: 0.65, ease: [0.16, 1, 0.3, 1] }}
              className="relative flex flex-col overflow-hidden rounded-[1.75rem] border border-white/[0.075] bg-[linear-gradient(160deg,rgba(18,22,25,0.94),rgba(7,9,11,0.97))] p-5 shadow-[0_34px_80px_-48px_rgba(0,0,0,0.95)] sm:p-6"
              aria-label="MFU comparison from naive 31 percent to optimized 68 percent"
            >
              <div className="flex items-start justify-between gap-3">
                <div>
                  <span className="sc-mono-caps text-[9px] text-white/35">Cluster MFU</span>
                  <h3 className="mt-1 text-[15px] font-semibold tracking-[-0.015em] text-white">Sharding impact</h3>
                </div>
                <span className="grid size-9 place-items-center rounded-xl border border-[#B4F558]/25 bg-[#B4F558]/10 text-[#B4F558]">
                  <Gauge size={16} strokeWidth={1.9} />
                </span>
              </div>

              <div className="relative mt-6 flex flex-1 items-end gap-6 px-2 pb-2">
                {/* Y grid */}
                <div className="pointer-events-none absolute inset-x-0 bottom-2 top-0" aria-hidden="true">
                  {[0, 25, 50, 75, 100].map((v) => (
                    <div key={v} className="absolute inset-x-0 flex items-center gap-2" style={{ bottom: `${v}%` }}>
                      <span className="sc-mono w-7 shrink-0 text-right text-[8px] text-white/22">{v}</span>
                      <span className="h-px flex-1 bg-white/[0.055]" />
                    </div>
                  ))}
                </div>

                <div className="relative z-10 flex flex-1 items-end justify-center gap-5 pl-8">
                  {/* Naive bar */}
                  <div className="flex h-[210px] w-full max-w-[84px] flex-col justify-end">
                    <motion.div
                      initial={{ height: 0 }}
                      whileInView={{ height: `${naiveMfu}%` }}
                      viewport={{ once: true, amount: 0.4 }}
                      transition={{ duration: 1.05, delay: 0.12, ease: [0.16, 1, 0.3, 1] }}
                      className="relative w-full rounded-t-xl border border-[#FF2E74]/25 border-b-0 bg-[linear-gradient(180deg,rgba(255,46,116,0.62),rgba(76,5,25,0.65))]"
                    >
                      <span className="sc-mono absolute inset-x-0 top-2 text-center text-[11px] font-semibold text-[#FFD0DF]">
                        {naiveMfu.toFixed(1)}%
                      </span>
                    </motion.div>
                  </div>

                  {/* Optimized bar */}
                  <div className="flex h-[210px] w-full max-w-[84px] flex-col justify-end">
                    <motion.div
                      initial={{ height: 0 }}
                      whileInView={{ height: `${optMfu}%` }}
                      viewport={{ once: true, amount: 0.4 }}
                      transition={{ duration: 1.25, delay: 0.24, ease: [0.16, 1, 0.3, 1] }}
                      className="relative w-full rounded-t-xl border border-[#B4F558]/35 border-b-0 bg-[linear-gradient(180deg,#B4F558_0%,#22C55E_48%,#0F291E_100%)] shadow-[0_-12px_36px_-10px_rgba(180,245,88,0.55)]"
                    >
                      <span className="sc-mono absolute inset-x-0 top-2 text-center text-[12px] font-bold text-[#07130d]">
                        {optMfu.toFixed(1)}%
                      </span>
                      <span className="sc-mono-caps absolute -top-7 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-full border border-[#B4F558]/30 bg-[#0F291E]/90 px-2 py-0.5 text-[8px] text-[#B4F558]">
                        Optimal
                      </span>
                    </motion.div>
                  </div>
                </div>
              </div>

              <div className="mt-4 flex items-center justify-between border-t border-white/[0.06] pt-4">
                <span className="sc-mono-caps text-[9px] text-white/35">Naive SPMD</span>
                <span className="inline-flex items-center gap-1 rounded-full border border-[#B4F558]/25 bg-[#0F291E]/70 px-2.5 py-1 text-[10.5px] font-semibold text-[#B4F558]">
                  <TrendingUp size={11} /> +{delta.toFixed(1)}% vs naive
                </span>
                <span className="sc-mono-caps text-[9px] text-white/35">Auto-sharded</span>
              </div>
            </motion.article>

            {/* Card 2 — mini From/To step-time widget */}
            <motion.article
              initial={{ opacity: 0, y: 24 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.25 }}
              transition={{ duration: 0.65, delay: 0.08, ease: [0.16, 1, 0.3, 1] }}
              className="relative flex flex-col overflow-hidden rounded-[1.75rem] border border-white/[0.075] bg-[linear-gradient(160deg,rgba(18,22,25,0.94),rgba(7,9,11,0.97))] p-5 shadow-[0_34px_80px_-48px_rgba(0,0,0,0.95)] sm:p-6"
              aria-label="Step time reduced from 1.84 seconds to 0.85 seconds"
            >
              <div className="flex items-start justify-between gap-3">
                <div>
                  <span className="sc-mono-caps text-[9px] text-white/35">Step latency</span>
                  <h3 className="mt-1 text-[15px] font-semibold tracking-[-0.015em] text-white">From → To</h3>
                </div>
                <span className="grid size-9 place-items-center rounded-xl border border-[#38BDF8]/25 bg-[#38BDF8]/10 text-[#38BDF8]">
                  <Timer size={16} strokeWidth={1.9} />
                </span>
              </div>

              <div className="mt-7 space-y-5">
                {/* From */}
                <div>
                  <div className="flex items-baseline justify-between">
                    <span className="sc-mono-caps text-[9px] text-white/35">From this</span>
                    <span className="sc-mono text-[1.5rem] font-bold leading-none tracking-[-0.045em] text-white/55">
                      {df(naiveStep)}<span className="ml-1 text-[11px] font-medium text-white/35">s</span>
                    </span>
                  </div>
                  <div className="mt-2.5 h-2.5 overflow-hidden rounded-full bg-white/[0.055]">
                    <motion.div
                      initial={{ width: 0 }}
                      whileInView={{ width: '100%' }}
                      viewport={{ once: true, amount: 0.5 }}
                      transition={{ duration: 1, delay: 0.15, ease: [0.16, 1, 0.3, 1] }}
                      className="h-full rounded-full bg-[linear-gradient(90deg,#4C0519,#FF0F5B)]"
                    />
                  </div>
                  <div className="mt-2 flex items-center justify-between text-[10px] text-white/35">
                    <span>41% exposed comm</span>
                    <span className="text-[#FF6B9C]">18 congested links</span>
                  </div>
                </div>

                {/* Connector */}
                <div className="flex items-center gap-3">
                  <span className="h-px flex-1 bg-white/[0.07]" />
                  <span className="sc-mono-caps inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.035] px-2.5 py-1 text-[8.5px] text-white/55">
                    {speedup.toFixed(2)}× faster
                    <ArrowRight size={10} className="text-[#B4F558]" />
                  </span>
                  <span className="h-px flex-1 bg-white/[0.07]" />
                </div>

                {/* To */}
                <div>
                  <div className="flex items-baseline justify-between">
                    <span className="sc-mono-caps text-[9px] text-[#B4F558]">To this</span>
                    <span className="sc-mono text-[1.85rem] font-bold leading-none tracking-[-0.05em] text-[#B4F558]">
                      {df(optStep)}<span className="ml-1 text-[11px] font-medium text-[#B4F558]/65">s</span>
                    </span>
                  </div>
                  <div className="mt-2.5 h-2.5 overflow-hidden rounded-full bg-white/[0.055]">
                    <motion.div
                      initial={{ width: 0 }}
                      whileInView={{ width: `${(optStep / naiveStep) * 100}%` }}
                      viewport={{ once: true, amount: 0.5 }}
                      transition={{ duration: 1.1, delay: 0.32, ease: [0.16, 1, 0.3, 1] }}
                      className="h-full rounded-full bg-[linear-gradient(90deg,#22C55E,#B4F558)] shadow-[0_0_18px_rgba(180,245,88,0.55)]"
                    />
                  </div>
                  <div className="mt-2 flex items-center justify-between text-[10px] text-white/35">
                    <span>3.1% exposed comm</span>
                    <span className="text-[#B4F558]">0 congested links</span>
                  </div>
                </div>
              </div>

              <div className="mt-auto flex items-center gap-2 rounded-xl border border-[#B4F558]/15 bg-[#0F291E]/45 px-3 py-2.5 pt-2.5 text-[11px] leading-snug text-white/50">
                <CircleCheck size={13} className="shrink-0 text-[#B4F558]" />
                Overlap hides every collective behind compute.
              </div>
            </motion.article>

            {/* Card 3 — Link Bottleneck alert */}
            <motion.article
              initial={{ opacity: 0, y: 24 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.25 }}
              transition={{ duration: 0.65, delay: 0.16, ease: [0.16, 1, 0.3, 1] }}
              className="relative flex flex-col overflow-hidden rounded-[1.75rem] border border-white/[0.075] bg-[linear-gradient(160deg,rgba(18,22,25,0.94),rgba(7,9,11,0.97))] p-5 shadow-[0_34px_80px_-48px_rgba(0,0,0,0.95)] sm:col-span-2 sm:p-6 xl:col-span-1"
              aria-label="Link bottleneck alert resolved by PAT routing"
            >
              <span
                aria-hidden="true"
                className="pointer-events-none absolute -right-16 -top-16 size-48 rounded-full bg-[#FF0F5B]/[0.12] blur-[60px]"
              />
              <div className="flex items-start justify-between gap-3">
                <div>
                  <span className="sc-mono-caps text-[9px] text-[#FF6B9C]">Link bottleneck</span>
                  <h3 className="mt-1 text-[15px] font-semibold tracking-[-0.015em] text-white">Congestion radar</h3>
                </div>
                <span className="grid size-9 place-items-center rounded-xl border border-[#FF0F5B]/35 bg-[#FF0F5B]/12 text-[#FF5C8D]">
                  <AlertTriangle size={16} strokeWidth={1.9} />
                </span>
              </div>

              {/* Mini fabric alert visual */}
              <div className="relative mt-6 overflow-hidden rounded-2xl border border-white/[0.07] bg-[#050608] p-4">
                <div className="flex items-center justify-between">
                  <span className="sc-mono text-[9.5px] text-white/38">NVL72 · rail 3</span>
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-[#FF0F5B]/30 bg-[#FF0F5B]/10 px-2 py-0.5">
                    <span className="size-1.5 animate-pulse rounded-full bg-[#FF0F5B]" />
                    <span className="sc-mono-caps text-[8px] text-[#FF8FB3]">Congested</span>
                  </span>
                </div>
                <svg viewBox="0 0 260 92" className="mt-3 h-[92px] w-full" fill="none" aria-hidden="true">
                  <defs>
                    <linearGradient id="hot-link" x1="0" x2="1">
                      <stop offset="0" stopColor="#FF0F5B" stopOpacity="0.15" />
                      <stop offset="0.5" stopColor="#FF2E74" />
                      <stop offset="1" stopColor="#FF0F5B" stopOpacity="0.15" />
                    </linearGradient>
                  </defs>
                  {[
                    'M20 28 H100 L118 46 H240',
                    'M20 46 H240',
                    'M20 64 H100 L118 46 H240',
                    'M64 12 V80',
                    'M180 12 V80',
                  ].map((d, i) => (
                    <path key={i} d={d} stroke="rgba(255,255,255,0.1)" strokeWidth="1.1" strokeLinecap="round" />
                  ))}
                  <path d="M20 46 H240" stroke="url(#hot-link)" strokeWidth="2.2" strokeLinecap="round" />
                  <path d="M118 46 H180" stroke="#FF2E74" strokeWidth="5" strokeLinecap="round" opacity="0.2" />
                  {[20, 64, 100, 118, 180, 240].map((x, i) => (
                    <g key={x}>
                      <rect
                        x={x - 4}
                        y={i === 3 ? 42 : 40}
                        width="8"
                        height="8"
                        rx="2"
                        fill={i === 3 || i === 3 ? '#FF0F5B' : '#0c0f12'}
                        stroke={i >= 2 ? '#FF2E74' : 'rgba(255,255,255,0.22)'}
                        strokeWidth="1"
                      />
                    </g>
                  ))}
                  <circle r="2.2" fill="#FFE3EC">
                    <animateMotion dur="1.5s" repeatCount="indefinite" path="M20 46 H240" />
                  </circle>
                </svg>
                <div className="mt-2 flex items-center justify-between text-[10px]">
                  <span className="text-white/35">Peak link utilization</span>
                  <span className="sc-mono font-semibold text-[#FF6B9C]">98% → 54%</span>
                </div>
              </div>

              <div className="mt-5 space-y-2.5">
                <div className="flex items-center justify-between gap-2 text-[12px]">
                  <span className="flex items-center gap-2 text-white/48">
                    <Network size={13} className="text-white/35" /> Rail routing
                  </span>
                  <span className="sc-mono text-[11px] text-[#B4F558]">PAT · 4 planes</span>
                </div>
                <div className="flex items-center justify-between gap-2 text-[12px]">
                  <span className="flex items-center gap-2 text-white/48">
                    <Gauge size={13} className="text-white/35" /> Exposed comm
                  </span>
                  <span className="sc-mono text-[11px] text-white/70">41% → 3.1%</span>
                </div>
                <div className="flex items-center justify-between gap-2 text-[12px]">
                  <span className="flex items-center gap-2 text-white/48">
                    <AlertTriangle size={13} className="text-white/35" /> Straggler beacons
                  </span>
                  <span className="sc-mono text-[11px] text-[#B4F558]">0 active</span>
                </div>
              </div>

              <div className="mt-auto pt-5">
                <Link
                  to={studioHref({ preset: preset.id, topology: preset.topology, algorithm: preset.algorithm, view: 'collectives' })}
                  className="group flex w-full items-center justify-center gap-2 rounded-full border border-[#FF2E74]/30 bg-[#FF0F5B]/10 px-4 py-2.5 text-[12.5px] font-semibold text-[#FFB3CB] transition-all duration-300 hover:bg-[#FF0F5B] hover:text-white"
                >
                  Inspect link telemetry
                  <ArrowRight size={14} strokeWidth={2.3} className="transition-transform duration-300 group-hover:translate-x-0.5" />
                </Link>
              </div>
            </motion.article>
          </div>
        </div>
      </div>
    </section>
  );
}

export default PowerOfPrecision;
