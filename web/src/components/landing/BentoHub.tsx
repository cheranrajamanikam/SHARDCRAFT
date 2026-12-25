import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  ArrowUpRight,
  GitBranch,
  Layers,
  Route,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { studioHref } from '../../lib/routes';
import IsoChipBadge from './IsoChipBadge';

interface BentoCard {
  id: string;
  number: string;
  title: string;
  body: string;
  icon: typeof GitBranch;
  accent: 'crimson' | 'lime' | 'cyan' | 'amber';
  positionClass: string;
  visual: 'mesh' | 'protocols' | 'overlap' | 'chaos';
}

const CARDS: BentoCard[] = [
  {
    id: 'propagate',
    number: '01',
    title: 'Propagate',
    body: 'Axis inference across priority rounds — every tensor lands on the mesh with a visible diff.',
    icon: GitBranch,
    accent: 'crimson',
    positionClass: 'lg:col-start-1 lg:row-start-1',
    visual: 'mesh',
  },
  {
    id: 'route',
    number: '02',
    title: 'Route',
    body: 'Lower collectives to PAT, NVLS, ring or tree using the real fabric graph.',
    icon: Route,
    accent: 'lime',
    positionClass: 'lg:col-start-3 lg:row-start-1',
    visual: 'protocols',
  },
  {
    id: 'overlap',
    number: '03',
    title: 'Overlap',
    body: 'Hide communication behind compute and expose the bubbles that remain.',
    icon: Layers,
    accent: 'cyan',
    positionClass: 'lg:col-start-1 lg:row-start-2',
    visual: 'overlap',
  },
  {
    id: 'stress',
    number: '04',
    title: 'Stress',
    body: 'Break a rail, throttle a rank, skew an expert — watch MFU respond instantly.',
    icon: ShieldAlert,
    accent: 'amber',
    positionClass: 'lg:col-start-3 lg:row-start-2',
    visual: 'chaos',
  },
];

const ACCENTS = {
  crimson: { text: 'text-[#FF5C8D]', border: 'border-[#FF0F5B]/30', bg: 'bg-[#FF0F5B]/10', bar: 'bg-[#FF0F5B]' },
  lime: { text: 'text-[#B4F558]', border: 'border-[#B4F558]/25', bg: 'bg-[#B4F558]/10', bar: 'bg-[#B4F558]' },
  cyan: { text: 'text-[#38BDF8]', border: 'border-[#38BDF8]/25', bg: 'bg-[#38BDF8]/10', bar: 'bg-[#38BDF8]' },
  amber: { text: 'text-[#F59E0B]', border: 'border-[#F59E0B]/25', bg: 'bg-[#F59E0B]/10', bar: 'bg-[#F59E0B]' },
} as const;

function CardVisual({ visual }: { visual: BentoCard['visual'] }) {
  if (visual === 'mesh') {
    return (
      <div className="flex items-center gap-1.5" aria-hidden="true">
        {['data=2', 'tensor=4', 'pipe=2'].map((axis, i) => (
          <span
            key={axis}
            className={[
              'sc-mono rounded-md border px-1.5 py-0.5 text-[9px]',
              i === 0
                ? 'border-[#FF0F5B]/35 bg-[#FF0F5B]/10 text-[#FF8FB3]'
                : 'border-white/[0.08] bg-white/[0.03] text-white/48',
            ].join(' ')}
          >
            {axis}
          </span>
        ))}
      </div>
    );
  }
  if (visual === 'protocols') {
    return (
      <div className="flex items-center gap-1.5" aria-hidden="true">
        {[
          ['AG', 'bg-[#38BDF8]'],
          ['AR', 'bg-[#A855F7]'],
          ['A2A', 'bg-[#F59E0B]'],
          ['RS', 'bg-[#38BDF8]'],
        ].map(([label, dot]) => (
          <span
            key={label}
            className="sc-mono inline-flex items-center gap-1 rounded-full border border-white/[0.08] bg-white/[0.03] px-1.5 py-0.5 text-[8.5px] text-white/55"
          >
            <span className={`size-1.5 rounded-full ${dot}`} />
            {label}
          </span>
        ))}
      </div>
    );
  }
  if (visual === 'overlap') {
    return (
      <div className="space-y-1.5" aria-hidden="true">
        {[0, 1].map((row) => (
          <div key={row} className="relative h-2 overflow-hidden rounded-full bg-white/[0.05]">
            <span
              className="absolute inset-y-0 left-0 rounded-full bg-[#B4F558]/75"
              style={{ width: row === 0 ? '86%' : '72%' }}
            />
            <span
              className="absolute inset-y-0 rounded-full bg-[#38BDF8]/85"
              style={{ left: row === 0 ? '22%' : '34%', width: row === 0 ? '26%' : '18%' }}
            />
            {row === 1 ? (
              <span className="absolute inset-y-0 right-[8%] w-[7%] rounded-full bg-[#FF0F5B]" />
            ) : null}
          </div>
        ))}
      </div>
    );
  }
  return (
    <div className="flex items-center gap-2" aria-hidden="true">
      {[
        { label: 'Link', state: 'throttled', width: '58%', color: 'bg-[#FF0F5B]' },
        { label: 'Rank 17', state: '2.5×', width: '74%', color: 'bg-[#F59E0B]' },
      ].map((item) => (
        <div key={item.label} className="min-w-0 flex-1">
          <div className="flex items-center justify-between text-[8.5px] text-white/38">
            <span className="sc-mono">{item.label}</span>
            <span className="sc-mono text-white/55">{item.state}</span>
          </div>
          <div className="mt-1 h-1 overflow-hidden rounded-full bg-white/[0.06]">
            <div className={`h-full rounded-full ${item.color}`} style={{ width: item.width }} />
          </div>
        </div>
      ))}
    </div>
  );
}

/**
 * 4-corner obsidian bento framing an elevated 3D crimson core hub. Four
 * numbered capability cards (01-04) orbit a glowing central SHARDCRAFT Engine
 * card with a floating ruby core, orbital rings, and hard-number telemetry.
 */
export function BentoHub() {
  return (
    <section
      id="bento"
      className="relative isolate overflow-hidden border-b border-white/[0.06] bg-[#050507] py-24 sm:py-32"
      aria-labelledby="bento-title"
    >
      <div className="pointer-events-none absolute inset-0 -z-10" aria-hidden="true">
        <div className="absolute left-1/2 top-1/2 h-[620px] w-[760px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#4C0519]/55 blur-[160px]" />
        <div className="absolute left-1/2 top-1/2 h-[360px] w-[520px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#FF0F5B]/[0.12] blur-[120px]" />
        <div className="absolute inset-0 opacity-[0.055] [background-image:linear-gradient(to_right,white_1px,transparent_1px),linear-gradient(to_bottom,white_1px,transparent_1px)] [background-size:68px_68px] [mask-image:radial-gradient(ellipse_at_center,black,transparent_74%)]" />
      </div>

      <div className="relative mx-auto max-w-[1320px] px-5 sm:px-8">
        <div className="mx-auto max-w-3xl text-center">
          <p className="sc-eyebrow text-[#FF5C8D]">The whole loop</p>
          <h2 id="bento-title" className="sc-display-lg mt-3 text-white">
            Four moves. <span className="text-white/42">One core engine.</span>
          </h2>
          <p className="sc-prose sc-body-md mx-auto mt-4 max-w-2xl">
            Each corner is a real stage in the compiler pipeline, wrapped around the deterministic
            core that keeps sharding, routing, and traces in exact agreement.
          </p>
        </div>

        <div className="relative mt-14 grid grid-cols-1 gap-4 sm:gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.18fr)_minmax(0,1fr)] lg:grid-rows-[minmax(0,1fr)_minmax(0,1fr)]">
          {/* Central 3D crimson core hub */}
          <motion.div
            initial={{ opacity: 0, y: 24, scale: 0.98 }}
            whileInView={{ opacity: 1, y: 0, scale: 1 }}
            viewport={{ once: true, amount: 0.25 }}
            transition={{ duration: 0.75, ease: [0.16, 1, 0.3, 1] }}
            className="relative order-first overflow-hidden rounded-[2rem] border border-[#FF2E74]/35 bg-[linear-gradient(180deg,#3a0817_0%,#16060c_42%,#09090c_100%)] p-6 text-center shadow-[0_50px_130px_-48px_rgba(255,15,91,0.7),inset_0_1px_0_rgba(255,255,255,0.14)] sm:p-8 lg:order-none lg:col-start-2 lg:row-span-2 lg:row-start-1 lg:flex lg:flex-col lg:justify-center"
          >
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 opacity-[0.11] [background-image:linear-gradient(to_right,white_1px,transparent_1px),linear-gradient(to_bottom,white_1px,transparent_1px)] [background-size:32px_32px] [mask-image:linear-gradient(to_bottom,black,transparent_86%)]"
            />
            <span
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-12 top-0 h-px bg-gradient-to-r from-transparent via-[#FF9ABB] to-transparent"
            />
            <span
              aria-hidden="true"
              className="pointer-events-none absolute left-1/2 top-10 h-56 w-56 -translate-x-1/2 rounded-full bg-[#FF0F5B]/35 blur-[76px]"
            />

            {/* Orbital 3D core */}
            <div className="relative mx-auto grid h-[210px] w-[210px] place-items-center sm:h-[230px] sm:w-[230px]" aria-hidden="true">
              <span className="absolute inset-1 rounded-full border border-[#FF2E74]/18" />
              <span className="absolute inset-6 animate-[spin_22s_linear_infinite] rounded-full border border-dashed border-[#FF2E74]/35" />
              <span className="absolute inset-12 animate-[spin_16s_linear_infinite_reverse] rounded-full border border-white/10" />
              <span className="absolute left-1/2 top-1/2 h-[112px] w-[112px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#FF0F5B]/30 blur-2xl" />

              {/* Ruby octahedron core */}
              <motion.div
                animate={{ y: [0, -8, 0] }}
                transition={{ duration: 4.4, repeat: Infinity, ease: 'easeInOut' }}
                className="relative z-10"
              >
                <svg width="128" height="128" viewBox="0 0 128 128" fill="none" className="drop-shadow-[0_0_34px_rgba(255,15,91,0.85)]">
                  <defs>
                    <linearGradient id="hub-core-a" x1="20" y1="16" x2="104" y2="112" gradientUnits="userSpaceOnUse">
                      <stop offset="0" stopColor="#FFE3EC" />
                      <stop offset="0.3" stopColor="#FF2E74" />
                      <stop offset="0.72" stopColor="#9F1239" />
                      <stop offset="1" stopColor="#2b0611" />
                    </linearGradient>
                    <linearGradient id="hub-core-b" x1="64" y1="8" x2="64" y2="120" gradientUnits="userSpaceOnUse">
                      <stop offset="0" stopColor="#FF8FB3" stopOpacity="0.9" />
                      <stop offset="1" stopColor="#FF0F5B" stopOpacity="0.25" />
                    </linearGradient>
                  </defs>
                  <polygon points="64,8 112,64 64,120 16,64" fill="url(#hub-core-a)" stroke="#FFB3CB" strokeOpacity="0.7" strokeWidth="1.2" />
                  <polygon points="64,8 112,64 64,64" fill="#FFE3EC" fillOpacity="0.28" />
                  <polygon points="64,8 16,64 64,64" fill="#FF5C8D" fillOpacity="0.34" />
                  <polygon points="64,120 112,64 64,64" fill="#4C0519" fillOpacity="0.7" />
                  <polygon points="64,120 16,64 64,64" fill="#7f0f31" fillOpacity="0.55" />
                  <polyline points="16,64 64,64 112,64" stroke="url(#hub-core-b)" strokeWidth="1.1" />
                  <line x1="64" y1="8" x2="64" y2="120" stroke="#FFD0DF" strokeOpacity="0.55" strokeWidth="1" />
                  <circle cx="64" cy="64" r="10" fill="#FFF1F5" fillOpacity="0.9" />
                  <circle cx="64" cy="64" r="18" stroke="#FFE3EC" strokeOpacity="0.6" strokeWidth="1" />
                </svg>
              </motion.div>

              {/* Orbiting chips */}
              <span className="sc-mono absolute left-0 top-9 rounded-md border border-white/10 bg-black/55 px-1.5 py-0.5 text-[8px] text-white/60">
                sdy.mesh
              </span>
              <span className="sc-mono absolute bottom-8 right-0 rounded-md border border-[#B4F558]/25 bg-[#0F291E]/80 px-1.5 py-0.5 text-[8px] text-[#B4F558]">
                68.2% MFU
              </span>
            </div>

            <div className="relative mt-3">
              <div className="sc-mono-caps inline-flex items-center gap-2 rounded-full border border-white/12 bg-black/35 px-3 py-1 text-[9px] text-white/65">
                <Sparkles size={10} className="text-[#FF8FB3]" />
                SHARDCRAFT Core
              </div>
              <h3 className="sc-display mt-4 text-[clamp(1.8rem,3vw,2.6rem)] font-extrabold leading-[0.98] tracking-[-0.05em] text-white">
                The deterministic
                <br />
                <span className="text-[#FF6B9C]">sharding engine.</span>
              </h3>
              <p className="sc-prose mx-auto mt-3 max-w-[340px] text-[12.5px] leading-relaxed text-white/52">
                StableHLO in, exact cycle-level MFU out. Identical results in the browser and on the
                Go server — no GPU cluster required.
              </p>
            </div>

            <div className="relative mt-6 grid grid-cols-3 gap-2">
              {[
                { value: '12', label: 'Presets' },
                { value: '7', label: 'Topologies' },
                { value: '8', label: 'Algos' },
              ].map((stat) => (
                <div key={stat.label} className="rounded-xl border border-white/[0.08] bg-black/30 px-2 py-2.5 backdrop-blur-xl">
                  <div className="sc-mono text-[1.05rem] font-bold tracking-[-0.04em] text-white">{stat.value}</div>
                  <div className="mt-0.5 text-[10px] text-white/40">{stat.label}</div>
                </div>
              ))}
            </div>

            <Link
              to={studioHref({ preset: 'llama-405b', topology: 'nvl72', algorithm: 'pat' })}
              className="group relative mx-auto mt-6 inline-flex items-center gap-2 rounded-full bg-[#FF0F5B] px-5 py-2.5 text-[13px] font-semibold text-white shadow-[0_0_46px_-14px_rgba(255,15,91,1)] transition-all duration-300 hover:-translate-y-0.5 hover:bg-[#FF2E74]"
            >
              Open Core in Studio
              <ArrowUpRight size={15} strokeWidth={2.4} className="transition-transform duration-300 group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
            </Link>
          </motion.div>

          {/* Four corner cards */}
          {CARDS.map((card, i) => {
            const tone = ACCENTS[card.accent];
            return (
              <motion.article
                key={card.id}
                initial={{ opacity: 0, y: 22 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.3 }}
                transition={{ duration: 0.6, delay: 0.06 * i, ease: [0.16, 1, 0.3, 1] }}
                className={[
                  'group relative flex flex-col overflow-hidden rounded-[1.75rem] border border-white/[0.075] bg-[linear-gradient(155deg,rgba(18,22,25,0.92),rgba(7,9,11,0.96))] p-5 text-left shadow-[0_30px_80px_-46px_rgba(0,0,0,0.95)] transition-all duration-500 hover:-translate-y-1 hover:border-white/[0.16] sm:p-6',
                  card.positionClass,
                ].join(' ')}
              >
                <span
                  aria-hidden="true"
                  className="pointer-events-none absolute -right-14 -top-14 size-36 rounded-full bg-white/[0.04] blur-2xl transition-opacity duration-500 group-hover:opacity-100"
                />
                <div className="flex items-start justify-between gap-3">
                  <span className={`grid size-9 place-items-center rounded-xl border ${tone.border} ${tone.bg} ${tone.text}`}>
                    <card.icon size={16} strokeWidth={1.9} />
                  </span>
                  <span className="sc-display select-none text-[2.3rem] font-extrabold leading-none tracking-[-0.06em] text-white/[0.09]">
                    {card.number}
                  </span>
                </div>
                <h3 className="sc-display mt-4 text-[1.35rem] font-extrabold leading-none tracking-[-0.04em] text-white">
                  {card.title}
                </h3>
                <p className="mt-2.5 text-[12.5px] leading-relaxed text-white/48">{card.body}</p>
                <div className="mt-auto pt-5">
                  <CardVisual visual={card.visual} />
                </div>
              </motion.article>
            );
          })}

          {/* Corner-crosshair isometric wireframe chip badges */}
          <IsoChipBadge
            label="NVL72 · NVLink 5"
            sublabel="72 GPU · 130 TB/s"
            accent="crimson"
            className="absolute left-0 top-0 z-20 hidden -translate-x-[30%] -translate-y-[34%] lg:flex"
          />
          <IsoChipBadge
            label="Ironwood · 3D Torus"
            sublabel="64 TPU · ICI 1.2 TB/s"
            accent="lime"
            className="absolute right-0 top-0 z-20 hidden translate-x-[30%] -translate-y-[34%] lg:flex"
          />
          <IsoChipBadge
            label="PAT · NVLS"
            sublabel="Rail-aware routing"
            accent="cyan"
            className="absolute bottom-0 left-0 z-20 hidden -translate-x-[30%] translate-y-[34%] lg:flex"
          />
          <IsoChipBadge
            label="Chaos · Ready"
            sublabel="Live fault injection"
            accent="crimson"
            className="absolute bottom-0 right-0 z-20 hidden translate-x-[30%] translate-y-[34%] lg:flex"
          />
        </div>
      </div>
    </section>
  );
}

export default BentoHub;
