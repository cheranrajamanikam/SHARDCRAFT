import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Activity, ArrowRight, Sparkles } from 'lucide-react';
import { studioHref } from '../../lib/routes';

const HERO_STATS = [
  { value: '12', label: 'Workload presets' },
  { value: '7', label: 'Fabric topologies' },
  { value: '8', label: 'Collective algorithms' },
  { value: '0 ms', label: 'Install — browser native' },
] as const;

const container = {
  hidden: {},
  show: { transition: { staggerChildren: 0.08, delayChildren: 0.05 } },
};

const item = {
  hidden: { opacity: 0, y: 18 },
  show: { opacity: 1, y: 0, transition: { duration: 0.7, ease: [0.16, 1, 0.3, 1] as const } },
};

/**
 * Hero editorial column: 68% MFU headline with crimson AUTO SHARDING, crisp
 * pitch, dual CTAs, and hard-number proof points.
 */
export function HeroEditorial() {
  const primaryTarget = studioHref({ preset: 'llama-405b', topology: 'nvl72', algorithm: 'pat' });
  const traceTarget = studioHref({ preset: 'llama-405b', view: 'gantt' });

  return (
    <motion.div
      variants={container}
      initial="hidden"
      animate="show"
      className="relative z-10 max-w-[680px]"
    >
      <motion.div variants={item} className="inline-flex items-center gap-2.5 rounded-full border border-white/[0.1] bg-white/[0.045] px-3.5 py-1.5 backdrop-blur-xl">
        <span className="relative flex size-2">
          <span className="absolute inline-flex size-full animate-ping rounded-full bg-[#B4F558] opacity-60" />
          <span className="relative inline-flex size-2 rounded-full bg-[#B4F558]" />
        </span>
        <span className="sc-mono-caps text-white/70">SPMD Auto-Sharding Compiler</span>
        <span className="h-3 w-px bg-white/15" />
        <span className="sc-mono-caps text-[#FF5C8D]">Shardy + StableHLO</span>
      </motion.div>

      <motion.h1 variants={item} className="sc-display mt-7 font-extrabold">
        <span className="block text-[clamp(2.9rem,6.1vw,5.35rem)] leading-[0.9] tracking-[-0.052em] text-white">
          68% Cluster MFU
        </span>
        <span className="mt-2.5 block text-[clamp(1.95rem,4.15vw,3.7rem)] leading-[0.98] tracking-[-0.04em]">
          <span className="font-semibold text-white/42">with</span>{' '}
          <span className="sc-glow-crimson-text font-extrabold text-[#FF2E74]">AUTO SHARDING</span>
        </span>
      </motion.h1>

      <motion.p variants={item} className="sc-prose sc-body-lg mt-7 max-w-[560px]">
        Compile Shardy MLIR, propagate tensor sharding across 3D device meshes, and watch every
        PAT, NVLS, and All-to-All packet race across NVL72 and Ironwood torus fabrics — with exact
        MFU and Perfetto traces.
      </motion.p>

      <motion.div variants={item} className="mt-9 flex flex-wrap items-center gap-3.5">
        <Link
          to={primaryTarget}
          className="group inline-flex items-center gap-2.5 rounded-full bg-[#FF0F5B] px-6 py-3.5 text-[14.5px] font-semibold text-white shadow-[0_0_54px_-14px_rgba(255,15,91,0.95)] transition-all duration-300 hover:-translate-y-0.5 hover:bg-[#FF2E74] hover:shadow-[0_0_74px_-12px_rgba(255,15,91,1)]"
        >
          Launch 3D Studio
          <ArrowRight size={17} strokeWidth={2.3} className="transition-transform duration-300 group-hover:translate-x-1" />
        </Link>

        <Link
          to={traceTarget}
          className="group inline-flex items-center gap-2.5 rounded-full border border-white/[0.13] bg-white/[0.045] px-5 py-3.5 text-[14.5px] font-semibold text-white/85 backdrop-blur-xl transition-all duration-300 hover:border-[#B4F558]/40 hover:bg-white/[0.08] hover:text-white"
        >
          <Activity size={16} strokeWidth={2.2} className="text-[#B4F558]" />
          Inspect Live Trace
        </Link>
      </motion.div>

      <motion.div variants={item} className="mt-10 grid max-w-[560px] grid-cols-2 gap-y-4 sm:grid-cols-4">
        {HERO_STATS.map((stat, i) => (
          <div
            key={stat.label}
            className={[
              'px-1 sm:px-4',
              i > 0 ? 'sm:border-l sm:border-white/[0.08]' : '',
            ].join(' ')}
          >
            <div className="sc-mono text-[1.2rem] font-bold tracking-[-0.04em] text-white">{stat.value}</div>
            <div className="mt-0.5 text-[11.5px] leading-snug text-white/45">{stat.label}</div>
          </div>
        ))}
      </motion.div>

      <motion.div
        variants={item}
        className="mt-9 flex max-w-[560px] items-center gap-3 overflow-hidden rounded-2xl border border-white/[0.08] bg-[#08090c]/80 px-4 py-3 backdrop-blur-xl"
      >
        <span className="flex items-center gap-1.5" aria-hidden="true">
          <span className="size-2 rounded-full bg-[#FF0F5B]/80" />
          <span className="size-2 rounded-full bg-[#F59E0B]/70" />
          <span className="size-2 rounded-full bg-[#B4F558]/70" />
        </span>
        <code className="sc-mono truncate text-[11.5px] text-white/55">
          <span className="text-[#FF5C8D]">sdy.mesh</span> @llama_3d = &lt;[&quot;data&quot;=2, &quot;tensor&quot;=4,
          &quot;pipeline&quot;=2]&gt;
        </code>
        <span className="ml-auto hidden shrink-0 items-center gap-1.5 rounded-full border border-white/[0.08] px-2 py-0.5 sm:inline-flex">
          <Sparkles size={10} className="text-[#B4F558]" />
          <span className="sc-mono-caps text-[9px] text-white/45">live IR</span>
        </span>
      </motion.div>
    </motion.div>
  );
}

export default function Hero() {
  return (
    <section id="hero" className="relative isolate flex min-h-screen items-center overflow-hidden pb-20 pt-28 sm:pt-32">
      {/* Ambient crimson atmosphere */}
      <div className="pointer-events-none absolute -left-48 top-4 -z-10 h-[560px] w-[560px] rounded-full bg-[#FF0F5B]/[0.11] blur-[140px]" />
      <div className="pointer-events-none absolute -right-24 top-1/3 -z-10 h-[480px] w-[480px] rounded-full bg-[#4C0519]/50 blur-[130px]" />
      <div className="pointer-events-none absolute bottom-0 left-1/3 -z-10 h-[300px] w-[520px] rounded-full bg-[#0F291E]/60 blur-[120px]" />

      <div className="relative mx-auto grid w-full max-w-[1320px] grid-cols-1 items-center gap-14 px-5 sm:px-8 lg:grid-cols-12 lg:gap-6">
        <div className="lg:col-span-7">
          <HeroEditorial />
        </div>
        <div className="relative lg:col-span-5" id="hero-visual-slot">
          <div className="sc-glass flex min-h-[420px] items-center justify-center rounded-[1.75rem] p-8 text-center lg:min-h-[540px]">
            <p className="sc-mono-caps max-w-[220px] text-white/35">Twin From → To stat cards</p>
          </div>
        </div>
      </div>
    </section>
  );
}
