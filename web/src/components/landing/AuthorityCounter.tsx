import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { ArrowRight, MousePointer2, Sparkles } from 'lucide-react';
import RollUpCounter from '../motion/RollUpCounter';
import { studioHref } from '../../lib/routes';

interface CursorAccent {
  name: string;
  role: string;
  color: string;
  className: string;
  delay: string;
}

const CURSOR_ACCENTS: CursorAccent[] = [
  {
    name: 'Ananya',
    role: 'sharded tensor=4',
    color: '#FF0F5B',
    className: 'left-[4%] top-[18%] xl:left-[8%]',
    delay: '0s',
  },
  {
    name: 'Marco',
    role: 'MFU 68.2% · optimal',
    color: '#22C55E',
    className: 'right-[3%] top-[30%] xl:right-[7%]',
    delay: '-2.2s',
  },
  {
    name: 'Sora',
    role: 'AllGather · rank 12',
    color: '#38BDF8',
    className: 'bottom-[14%] right-[12%] hidden lg:flex',
    delay: '-3.8s',
  },
];

/**
 * Gallery-white mega-scale authority metric. A gigantic crimson roll-up
 * counter (`1,048,576+`) anchors the composition, flanked by floating glass
 * cursor accents and a crisp black pill CTA into the Studio.
 */
export function AuthorityCounter() {
  return (
    <section
      id="authority"
      className="relative isolate overflow-hidden border-b border-[#E2E6EE] bg-white py-24 text-[#09090C] sm:py-32"
      aria-labelledby="authority-title"
    >
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 opacity-80 [background-image:linear-gradient(to_right,#EFF1F5_1px,transparent_1px),linear-gradient(to_bottom,#EFF1F5_1px,transparent_1px)] [background-size:72px_72px] [mask-image:radial-gradient(ellipse_at_center,black,transparent_74%)]"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute left-1/2 top-1/2 h-[480px] w-[820px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#FF0F5B]/[0.055] blur-[100px]"
      />

      <div className="relative mx-auto max-w-[1320px] px-5 text-center sm:px-8">
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.4 }}
          transition={{ duration: 0.55, ease: [0.16, 1, 0.3, 1] }}
          className="inline-flex items-center gap-2 rounded-full border border-[#E2E6EE] bg-white px-3.5 py-1.5 shadow-[0_6px_22px_-14px_rgba(9,9,12,0.35)]"
        >
          <Sparkles size={12} className="text-[#FF0F5B]" />
          <span className="sc-mono-caps text-[#3F4450]">Simulated in the browser</span>
        </motion.div>

        {/* Floating glass cursor accents */}
        {CURSOR_ACCENTS.map((accent) => (
          <div
            key={accent.name}
            aria-hidden="true"
            className={`pointer-events-none absolute z-20 hidden select-none items-center gap-2.5 rounded-2xl border border-white/70 bg-white/70 py-2 pl-2 pr-3.5 text-left shadow-[0_22px_50px_-24px_rgba(9,9,12,0.45),inset_0_1px_0_rgba(255,255,255,0.9)] backdrop-blur-xl sm:flex ${accent.className}`}
            style={{ animation: `float-slow 6.5s ease-in-out ${accent.delay} infinite` }}
          >
            <span className="relative grid size-8 shrink-0 place-items-center rounded-xl" style={{ backgroundColor: `${accent.color}1A` }}>
              <MousePointer2 size={14} style={{ color: accent.color }} fill={accent.color} fillOpacity={0.22} />
            </span>
            <span>
              <span className="block text-[11.5px] font-semibold leading-tight text-[#09090C]">{accent.name}</span>
              <span className="sc-mono mt-0.5 block text-[9.5px] text-[#6B7280]">{accent.role}</span>
            </span>
            <span
              className="ml-1 size-1.5 shrink-0 rounded-full"
              style={{ backgroundColor: accent.color, boxShadow: `0 0 0 3px ${accent.color}22` }}
            />
          </div>
        ))}

        <motion.div
          initial={{ opacity: 0, y: 26 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.3 }}
          transition={{ duration: 0.75, ease: [0.16, 1, 0.3, 1] }}
          className="relative mt-8"
        >
          <div className="pointer-events-none absolute inset-x-0 top-1/2 -z-10 h-[52%] -translate-y-1/2 bg-gradient-to-b from-[#FF0F5B]/[0.08] to-transparent blur-2xl" />
          <div className="sc-display select-none text-[clamp(3.5rem,13vw,11.5rem)] font-extrabold leading-[0.82] tracking-[-0.072em] text-transparent [background:linear-gradient(180deg,#FF2E74_0%,#FF0F5B_46%,#C4053F_100%)] [-webkit-background-clip:text] [background-clip:text] [filter:drop-shadow(0_18px_36px_rgba(255,15,91,0.22))]">
            <RollUpCounter
              value={1048576}
              suffix="+"
              duration={2200}
              className="align-baseline text-transparent [background:inherit] [-webkit-background-clip:text] [background-clip:text]"
              ariaLabel="1,048,576 plus virtual collective hops and shards simulated"
            />
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 18 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.35 }}
          transition={{ duration: 0.65, delay: 0.1, ease: [0.16, 1, 0.3, 1] }}
          className="relative z-10 mx-auto mt-7 max-w-2xl"
        >
          <h2
            id="authority-title"
            className="sc-display text-[clamp(1.3rem,2.7vw,2.15rem)] font-extrabold leading-[1.05] tracking-[-0.04em] text-[#09090C]"
          >
            Virtual Collective Hops
            <br className="sm:hidden" /> &amp; Shards Simulated
          </h2>
          <p className="sc-prose mx-auto mt-3 max-w-[520px] text-[14px] leading-relaxed text-[#3F4450]">
            A million-plus packet decisions across NVLink rails, torus wraps, and Shardy rounds —
            all computed locally, deterministically, and in milliseconds.
          </p>

          <div className="mt-8 flex flex-col items-center justify-center gap-4 sm:flex-row">
            <Link
              to={studioHref({ preset: 'llama-405b', topology: 'nvl72', algorithm: 'pat' })}
              className="group inline-flex items-center gap-2.5 rounded-full bg-[#09090C] px-7 py-3.5 text-[14px] font-semibold text-white shadow-[0_18px_40px_-18px_rgba(9,9,12,0.65)] transition-all duration-300 hover:-translate-y-0.5 hover:bg-[#FF0F5B] hover:shadow-[0_20px_46px_-16px_rgba(255,15,91,0.75)]"
            >
              Launch 3D Studio
              <ArrowRight size={16} strokeWidth={2.3} className="transition-transform duration-300 group-hover:translate-x-1" />
            </Link>
            <span className="sc-mono text-[11px] tracking-[0.02em] text-[#6B7280]">
              12 presets · 7 fabrics · 8 algorithms · 0 setup
            </span>
          </div>
        </motion.div>
      </div>
    </section>
  );
}

export default AuthorityCounter;
