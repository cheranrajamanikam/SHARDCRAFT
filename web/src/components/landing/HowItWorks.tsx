import { useCallback, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, ArrowRight, ArrowUpRight, Check } from 'lucide-react';
import { studioHref } from '../../lib/routes';

interface JourneyStep {
  index: number;
  number: string;
  title: string;
  kicker: string;
  body: string;
  bullets: string[];
  tags: string[];
  accent: 'crimson' | 'lime' | 'cyan';
  studioQuery: Parameters<typeof studioHref>[0];
  previewLabel: string;
}

export const JOURNEY_STEPS: JourneyStep[] = [
  {
    index: 0,
    number: '01',
    title: 'Parse & Propagate',
    kicker: 'From IR to sharded tensors',
    body: 'Drop in StableHLO and a 3D device mesh. SHARDCRAFT runs priority-ordered propagation rounds, resolving every tensor axis and surfacing conflict barriers before a single byte moves.',
    bullets: [
      'StableHLO op graph + tensor shape inference',
      'sdy.mesh axes: data × tensor × expert × pipeline',
      'Live sdy.sharding diff with round stepper',
    ],
    tags: ['Shardy', 'StableHLO', 'sdy.mesh'],
    accent: 'crimson',
    studioQuery: { preset: 'llama-405b', topology: 'nvl72', algorithm: 'pat', view: 'shardy' },
    previewLabel: 'Live sdy.sharding preview',
  },
  {
    index: 1,
    number: '02',
    title: 'Route 3D Collectives',
    kicker: 'Every collective has a physical path',
    body: 'AllGather, ReduceScatter, AllReduce, and MoE All-to-All lowering picks PAT, NVLS, ring, or tree based on the real fabric. Packets race along NVLink rails and torus links with per-link utilization.',
    bullets: [
      'PAT / NVLS / Ring / Halving-Doubling synthesis',
      'Per-link bandwidth, congestion and throttle cost',
      '3D mesh + packet playback synced to the trace',
    ],
    tags: ['PAT', 'NVLS', 'All-to-All', 'NVLink 5'],
    accent: 'lime',
    studioQuery: { preset: 'deepseek-v3', topology: 'nvl72', algorithm: 'auto', view: 'collectives' },
    previewLabel: 'Live collective flow preview',
  },
  {
    index: 2,
    number: '03',
    title: 'Overlap & Debug',
    kicker: 'See the bubble before you ship',
    body: 'A cycle-exact schedule exposes exposed communication, overlap, and barrier bubbles. Inject stragglers or hot experts to watch MFU drop in real time, then export Perfetto or a Markdown scorecard.',
    bullets: [
      'Compute-communication overlap Gantt + scrubber',
      'Chaos lab: straggler, thermal, rail kill, MoE skew',
      'Perfetto trace + shareable scorecard export',
    ],
    tags: ['Gantt', 'Chaos Lab', 'Perfetto'],
    accent: 'cyan',
    studioQuery: { preset: 'llama-405b', topology: 'nvl72', algorithm: 'pat', view: 'gantt' },
    previewLabel: 'Live overlap Gantt preview',
  },
];

const ACCENTS = {
  crimson: { text: 'text-[#FF5C8D]', border: 'border-[#FF0F5B]/35', bg: 'bg-[#FF0F5B]/12', glow: 'bg-[#FF0F5B]/25' },
  lime: { text: 'text-[#B4F558]', border: 'border-[#B4F558]/30', bg: 'bg-[#B4F558]/10', glow: 'bg-[#B4F558]/20' },
  cyan: { text: 'text-[#38BDF8]', border: 'border-[#38BDF8]/30', bg: 'bg-[#38BDF8]/10', glow: 'bg-[#38BDF8]/20' },
} as const;

export interface HowItWorksProps {
  /** Optional renderer for the mini live preview inside each card. */
  renderPreview?: (step: JourneyStep) => ReactNode;
}

function DefaultPreview({ label }: { label: string }) {
  return (
    <div className="flex h-[220px] items-center justify-center rounded-2xl border border-white/[0.08] bg-[#060709]">
      <span className="sc-mono-caps text-white/30">{label}</span>
    </div>
  );
}

/**
 * Gallery-white "How It Works" journey carousel. Three oversized obsidian
 * cards glide horizontally with snap scrolling, prev/next controls, and
 * step indicators. Every card deep-links into the matching Studio view.
 */
export function HowItWorks({ renderPreview }: HowItWorksProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [active, setActive] = useState(0);

  const scrollToIndex = useCallback((index: number) => {
    const clamped = Math.max(0, Math.min(JOURNEY_STEPS.length - 1, index));
    setActive(clamped);
    const track = trackRef.current;
    if (!track) return;
    const card = track.children[clamped] as HTMLElement | undefined;
    if (!card) return;
    try {
      track.scrollTo({ left: card.offsetLeft - track.offsetLeft, behavior: 'smooth' });
    } catch {
      // jsdom and legacy browsers may not implement smooth scrollTo.
    }
  }, []);

  const onScroll = useCallback(() => {
    const track = trackRef.current;
    if (!track) return;
    const cards = Array.from(track.children) as HTMLElement[];
    if (cards.length === 0) return;
    const trackLeft = track.getBoundingClientRect().left;
    let nearest = 0;
    let nearestDist = Number.POSITIVE_INFINITY;
    cards.forEach((card, i) => {
      const dist = Math.abs(card.getBoundingClientRect().left - trackLeft);
      if (dist < nearestDist) {
        nearestDist = dist;
        nearest = i;
      }
    });
    setActive((prev) => (prev === nearest ? prev : nearest));
  }, []);

  return (
    <section
      id="how-it-works"
      className="relative overflow-hidden border-b border-[#E2E6EE] bg-white py-24 text-[#09090C] sm:py-32"
      aria-labelledby="how-title"
    >
      {/* Editorial gallery grid */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 opacity-70 [background-image:linear-gradient(to_right,#EFF1F5_1px,transparent_1px),linear-gradient(to_bottom,#EFF1F5_1px,transparent_1px)] [background-size:64px_64px] [mask-image:radial-gradient(ellipse_at_top,black,transparent_78%)]"
      />

      <div className="relative mx-auto max-w-[1320px] px-5 sm:px-8">
        <div className="flex flex-col gap-8 md:flex-row md:items-end md:justify-between">
          <div className="max-w-[680px]">
            <div className="inline-flex items-center gap-2 rounded-full border border-[#E2E6EE] bg-white px-3.5 py-1.5 shadow-[0_4px_18px_-10px_rgba(9,9,12,0.25)]">
              <span className="size-1.5 rounded-full bg-[#FF0F5B]" />
              <span className="sc-mono-caps text-[#3F4450]">How it works</span>
            </div>
            <h2 id="how-title" className="sc-display mt-5 text-[clamp(2.2rem,4.8vw,4.2rem)] font-extrabold leading-[0.95] tracking-[-0.05em] text-[#09090C]">
              From MLIR to MFU
              <br />
              in <span className="text-[#FF0F5B]">three moves.</span>
            </h2>
            <p className="sc-prose mt-5 max-w-[540px] text-[15.5px] leading-relaxed text-[#3F4450]">
              A complete compiler loop — no black boxes, no cluster reservation. Every stage is
              visible, inspectable, and deterministic in your browser.
            </p>
          </div>

          <div className="flex items-center gap-3">
            <div className="sc-mono mr-1 text-[12px] tabular-nums text-[#6B7280]">
              <span className="font-semibold text-[#09090C]">0{active + 1}</span> / 03
            </div>
            <button
              type="button"
              onClick={() => scrollToIndex(active - 1)}
              disabled={active === 0}
              aria-label="Previous step"
              className="grid size-11 place-items-center rounded-full border border-[#E2E6EE] bg-white text-[#09090C] shadow-[0_10px_28px_-18px_rgba(9,9,12,0.45)] transition-all duration-300 hover:border-[#09090C] hover:bg-[#09090C] hover:text-white disabled:cursor-not-allowed disabled:opacity-35 disabled:hover:bg-white disabled:hover:text-[#09090C]"
            >
              <ArrowLeft size={17} strokeWidth={2.1} />
            </button>
            <button
              type="button"
              onClick={() => scrollToIndex(active + 1)}
              disabled={active === JOURNEY_STEPS.length - 1}
              aria-label="Next step"
              className="grid size-11 place-items-center rounded-full border border-[#09090C] bg-[#09090C] text-white shadow-[0_12px_30px_-16px_rgba(9,9,12,0.7)] transition-all duration-300 hover:border-[#FF0F5B] hover:bg-[#FF0F5B] disabled:cursor-not-allowed disabled:opacity-35 disabled:hover:border-[#09090C] disabled:hover:bg-[#09090C]"
            >
              <ArrowRight size={17} strokeWidth={2.1} />
            </button>
          </div>
        </div>
      </div>

      <div
        ref={trackRef}
        onScroll={onScroll}
        role="region"
        aria-roledescription="carousel"
        aria-label="SHARDCRAFT three-step workflow"
        className="relative mt-12 flex snap-x snap-mandatory gap-5 overflow-x-auto scroll-smooth px-5 pb-6 sm:px-8 lg:px-[max(2rem,calc((100vw-1320px)/2+2rem))] [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
      >
        {JOURNEY_STEPS.map((step) => {
          const tone = ACCENTS[step.accent];
          return (
            <article
              key={step.number}
              aria-label={`Step ${step.number}: ${step.title}`}
              className={[
                'group relative flex w-[86vw] max-w-[560px] shrink-0 snap-start flex-col overflow-hidden rounded-[2rem] border border-white/[0.08] bg-[#08090C] p-6 text-white shadow-[0_36px_90px_-46px_rgba(9,9,12,0.75)] transition-all duration-500 sm:w-[520px] sm:p-8 lg:w-[500px]',
                active === step.index ? 'lg:-translate-y-1' : 'lg:opacity-88',
              ].join(' ')}
            >
              <div className={`pointer-events-none absolute -right-20 -top-20 size-56 rounded-full blur-[90px] ${tone.glow}`} />
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 opacity-[0.06] [background-image:linear-gradient(to_right,white_1px,transparent_1px),linear-gradient(to_bottom,white_1px,transparent_1px)] [background-size:36px_36px] [mask-image:linear-gradient(to_bottom,black,transparent_75%)]"
              />

              <div className="relative flex items-start justify-between gap-4">
                <div>
                  <span className={`sc-mono-caps inline-flex items-center gap-2 rounded-full border px-2.5 py-1 ${tone.border} ${tone.bg} ${tone.text}`}>
                    Step {step.number}
                  </span>
                  <h3 className="sc-display mt-4 text-[2rem] font-extrabold leading-none tracking-[-0.045em] text-white sm:text-[2.3rem]">
                    {step.title}
                  </h3>
                  <p className="mt-2 text-[12.5px] font-medium text-white/45">{step.kicker}</p>
                </div>
                <span className="sc-display select-none text-[4.4rem] font-extrabold leading-none tracking-[-0.07em] text-white/[0.07]">
                  {step.number}
                </span>
              </div>

              <p className="relative mt-4 text-[13.5px] leading-relaxed text-white/58">{step.body}</p>

              <div className="relative mt-6" data-preview-slot={step.index}>
                {renderPreview ? renderPreview(step) : <DefaultPreview label={step.previewLabel} />}
              </div>

              <ul className="relative mt-6 space-y-2">
                {step.bullets.map((bullet) => (
                  <li key={bullet} className="flex items-start gap-2.5 text-[12.5px] leading-snug text-white/62">
                    <span className={`mt-0.5 grid size-4 shrink-0 place-items-center rounded-full ${tone.bg} ${tone.text}`}>
                      <Check size={10} strokeWidth={2.8} />
                    </span>
                    {bullet}
                  </li>
                ))}
              </ul>

              <div className="relative mt-7 flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.07] pt-5">
                <div className="flex flex-wrap gap-1.5">
                  {step.tags.map((tag) => (
                    <span
                      key={tag}
                      className="sc-mono rounded-full border border-white/[0.09] bg-white/[0.035] px-2.5 py-1 text-[10px] text-white/52"
                    >
                      {tag}
                    </span>
                  ))}
                </div>
                <Link
                  to={studioHref(step.studioQuery)}
                  className="group/link inline-flex shrink-0 items-center gap-2 rounded-full bg-white px-4 py-2 text-[12.5px] font-semibold text-[#09090C] transition-all duration-300 hover:bg-[#FF0F5B] hover:text-white"
                >
                  Try in Studio
                  <ArrowUpRight size={14} strokeWidth={2.3} className="transition-transform duration-300 group-hover/link:translate-x-0.5 group-hover/link:-translate-y-0.5" />
                </Link>
              </div>
            </article>
          );
        })}
      </div>

      <div className="relative mx-auto mt-3 flex max-w-[1320px] items-center justify-center gap-2 px-5 sm:px-8">
        {JOURNEY_STEPS.map((step) => (
          <button
            key={step.number}
            type="button"
            onClick={() => scrollToIndex(step.index)}
            aria-label={`Go to step ${step.number}: ${step.title}`}
            aria-current={active === step.index}
            className={[
              'h-1.5 rounded-full transition-all duration-300',
              active === step.index ? 'w-8 bg-[#FF0F5B]' : 'w-3 bg-[#D7DCE5] hover:bg-[#9AA2B1]',
            ].join(' ')}
          />
        ))}
      </div>
    </section>
  );
}

export default HowItWorks;
