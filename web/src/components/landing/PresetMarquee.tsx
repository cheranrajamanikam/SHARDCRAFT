import { Link } from 'react-router-dom';
import {
  ArrowUpRight,
  Boxes,
  Cpu,
  Database,
  FlaskConical,
  Sparkles,
  Waves,
  Zap,
} from 'lucide-react';
import { ALGORITHM_META, PRESETS, getTopology } from '../../offline';
import type { PresetCategory, WorkloadPreset } from '../../types';
import { studioHref } from '../../lib/routes';

const CATEGORY_STYLE: Record<PresetCategory, { icon: typeof Cpu; text: string; bg: string; border: string }> = {
  Training: { icon: Cpu, text: 'text-[#FF6B9C]', bg: 'bg-[#FF0F5B]/10', border: 'border-[#FF0F5B]/25' },
  MoE: { icon: Boxes, text: 'text-[#F59E0B]', bg: 'bg-[#F59E0B]/10', border: 'border-[#F59E0B]/25' },
  'Long Context': { icon: Waves, text: 'text-[#38BDF8]', bg: 'bg-[#38BDF8]/10', border: 'border-[#38BDF8]/25' },
  'Memory Bound': { icon: Database, text: 'text-[#A855F7]', bg: 'bg-[#A855F7]/10', border: 'border-[#A855F7]/25' },
  Inference: { icon: Zap, text: 'text-[#B4F558]', bg: 'bg-[#B4F558]/10', border: 'border-[#B4F558]/25' },
  Scientific: { icon: FlaskConical, text: 'text-[#22D3EE]', bg: 'bg-[#22D3EE]/10', border: 'border-[#22D3EE]/25' },
  Playground: { icon: Sparkles, text: 'text-white/75', bg: 'bg-white/[0.06]', border: 'border-white/15' },
};

const SPARKS = [
  [34, 48, 42, 58, 54, 68, 72],
  [40, 36, 52, 46, 60, 66, 62],
  [28, 44, 40, 52, 50, 58, 61],
  [30, 38, 42, 44, 48, 52, 55],
  [42, 50, 58, 54, 62, 68, 66],
  [38, 46, 50, 56, 58, 62, 64],
];

function MarqueeCard({ preset, rowIndex, cardIndex }: { preset: WorkloadPreset; rowIndex: number; cardIndex: number }) {
  const category = CATEGORY_STYLE[preset.category] ?? CATEGORY_STYLE.Playground;
  const topo = getTopology(preset.topology);
  const meshLabel = preset.mesh.axes.map((a) => `${a.name}=${a.size}`).join(' × ');
  const mfu = (preset.optimizedMfu * 100).toFixed(1);
  const spark = SPARKS[(rowIndex * 6 + cardIndex) % SPARKS.length];
  const points = spark
    .map((v, i) => `${(i / (spark.length - 1)) * 64 + 2},${26 - (v / 100) * 22}`)
    .join(' ');
  const Icon = category.icon;

  return (
    <Link
      to={studioHref({ preset: preset.id, topology: preset.topology, algorithm: preset.algorithm })}
      data-preset-id={preset.id}
      aria-label={`Open ${preset.name} in Studio`}
      className="group relative flex w-[302px] shrink-0 flex-col overflow-hidden rounded-[1.4rem] border border-white/[0.075] bg-[linear-gradient(155deg,rgba(19,23,26,0.95),rgba(7,9,11,0.98))] p-4 text-left shadow-[0_26px_60px_-38px_rgba(0,0,0,0.95)] transition-all duration-400 hover:-translate-y-1 hover:border-[#FF2E74]/45 hover:shadow-[0_30px_70px_-38px_rgba(255,15,91,0.55)] sm:w-[336px] sm:p-5"
    >
      <span
        aria-hidden="true"
        className="pointer-events-none absolute -right-12 -top-12 size-32 rounded-full bg-[#FF0F5B]/[0.08] blur-2xl opacity-0 transition-opacity duration-500 group-hover:opacity-100"
      />
      <div className="flex items-center justify-between gap-2">
        <span className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 ${category.border} ${category.bg} ${category.text}`}>
          <Icon size={10} strokeWidth={2.1} />
          <span className="sc-mono-caps text-[8.5px]">{preset.category}</span>
        </span>
        <span className="sc-mono inline-flex items-center gap-1 rounded-full border border-[#B4F558]/20 bg-[#0F291E]/60 px-2 py-0.5 text-[9.5px] text-[#B4F558]">
          <span className="size-1 rounded-full bg-[#B4F558]" />
          {mfu}% MFU
        </span>
      </div>

      <div className="mt-4 flex items-end justify-between gap-3">
        <div className="min-w-0">
          <h3 className="sc-display truncate text-[1.12rem] font-extrabold leading-tight tracking-[-0.035em] text-white">
            {preset.shortName}
          </h3>
          <p className="mt-1.5 line-clamp-2 text-[11.5px] leading-snug text-white/45">{preset.tagline}</p>
        </div>
        <svg viewBox="0 0 68 30" className="h-8 w-[68px] shrink-0 overflow-visible" fill="none" aria-hidden="true">
          <polyline
            points={points}
            stroke="rgba(255,92,141,0.62)"
            strokeWidth="1.4"
            strokeLinecap="round"
            strokeLinejoin="round"
            className="transition-colors duration-300 group-hover:stroke-[#B4F558]"
          />
        </svg>
      </div>

      <div className="mt-4 flex items-center justify-between gap-3 border-t border-white/[0.055] pt-3">
        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
          <span className="sc-mono rounded-md border border-white/[0.075] bg-white/[0.03] px-1.5 py-0.5 text-[9px] text-white/52">
            {topo.shortName}
          </span>
          <span className="sc-mono hidden truncate rounded-md border border-white/[0.075] bg-white/[0.03] px-1.5 py-0.5 text-[9px] text-white/38 sm:inline">
            {ALGORITHM_META[preset.algorithm].short}
          </span>
        </div>
        <span
          aria-hidden="true"
          className="grid size-7 shrink-0 place-items-center rounded-full border border-white/10 bg-white/[0.04] text-white/55 transition-all duration-300 group-hover:border-[#FF0F5B] group-hover:bg-[#FF0F5B] group-hover:text-white"
        >
          <ArrowUpRight size={13} strokeWidth={2.3} />
        </span>
      </div>
      <span className="sr-only">Mesh: {meshLabel}</span>
    </Link>
  );
}

function MarqueeRow({ presets, direction, rowIndex, duration }: { presets: WorkloadPreset[]; direction: 'left' | 'right'; rowIndex: number; duration: number }) {
  const groupClass = 'flex shrink-0 gap-4 pr-4';
  return (
    <div
      className="relative flex overflow-hidden [mask-image:linear-gradient(to_right,transparent,black_7%,black_93%,transparent)]"
      data-marquee-direction={direction}
    >
      <div
        className="sc-marquee-track flex w-max hover:[animation-play-state:paused]"
        style={{
          animation: `marquee-${direction} ${duration}s linear infinite`,
        }}
      >
        {[0, 1].map((copy) => (
          <div key={copy} className={groupClass} aria-hidden={copy === 1 ? true : undefined}>
            {presets.map((preset, i) => (
              <MarqueeCard key={`${copy}-${preset.id}`} preset={preset} rowIndex={rowIndex} cardIndex={i} />
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}

/**
 * Opposing dual-row infinite marquee showcasing all 12 workload presets.
 * Every card is a deep link straight into `/studio?preset=<id>` with the
 * workload's topology and algorithm pre-loaded. Rows pause on hover.
 */
export function PresetMarquee() {
  const rowA = PRESETS.slice(0, 6);
  const rowB = PRESETS.slice(6, 12);

  return (
    <section
      id="topologies"
      className="relative isolate overflow-hidden border-b border-white/[0.06] bg-[#050507] py-24 sm:py-28"
      aria-labelledby="marquee-title"
    >
      <div className="pointer-events-none absolute inset-x-0 top-0 -z-10 h-64 bg-[radial-gradient(ellipse_at_top,rgba(255,15,91,0.1),transparent_70%)]" aria-hidden="true" />

      <div className="mx-auto max-w-[1320px] px-5 sm:px-8">
        <div className="flex flex-col gap-6 md:flex-row md:items-end md:justify-between">
          <div className="max-w-[680px]">
            <p className="sc-eyebrow text-[#FF5C8D]">Workload library</p>
            <h2 id="marquee-title" className="sc-display-lg mt-3 text-white">
              Twelve frontier workloads.
              <br />
              <span className="text-white/40">One click from your studio.</span>
            </h2>
          </div>
          <div className="flex shrink-0 flex-wrap items-center gap-x-5 gap-y-2 text-[12px] text-white/40">
            <span className="flex items-center gap-2">
              <span className="size-1.5 rounded-full bg-[#FF0F5B]" /> 12 presets
            </span>
            <span className="flex items-center gap-2">
              <span className="size-1.5 rounded-full bg-[#B4F558]" /> 7 topologies
            </span>
            <span className="flex items-center gap-2">
              <span className="size-1.5 rounded-full bg-[#38BDF8]" /> 8 collective algos
            </span>
          </div>
        </div>
        <p className="sc-prose mt-4 max-w-[560px] text-[13.5px] leading-relaxed text-white/42">
          From 671B MoE expert parallelism and 1M-token ring attention to DualPipe and Ironwood
          torus runs — every card opens pre-configured. Hover to pause, click to launch.
        </p>
      </div>

      <div className="relative mt-12 flex flex-col gap-4">
        <MarqueeRow presets={rowA} direction="left" rowIndex={0} duration={46} />
        <MarqueeRow presets={rowB} direction="right" rowIndex={1} duration={54} />
      </div>

      <div className="mx-auto mt-10 flex max-w-[1320px] items-center justify-center gap-3 px-5 sm:px-8">
        <span className="h-px w-10 bg-white/10" />
        <span className="sc-mono-caps text-center text-[9.5px] text-white/30">
          Every card deep-links into /studio?preset=…
        </span>
        <span className="h-px w-10 bg-white/10" />
      </div>
    </section>
  );
}

export default PresetMarquee;
