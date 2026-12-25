import { motion, useReducedMotion } from 'framer-motion';
import { Cpu, Gauge, Layers } from 'lucide-react';
import { DottedMatrixEmblem, ShardcraftMark } from '../brand/Logo';

export interface LanyardBadgeProps {
  className?: string;
}

const BARCODE = [2, 1, 3, 1, 2, 4, 1, 2, 1, 3, 2, 1, 4, 2, 1, 3, 1, 2, 3, 1, 1, 4, 2, 1, 3];

/**
 * Floating dark-glass 3D Hardware Spec Lanyard Badge (Reference 2). Two woven
 * crimson straps descend into a machined metal clip holding a tilted glass
 * credential with GB300 NVL72 and Ironwood fabric specs, holographic sheen,
 * punched slot, and a printed barcode.
 */
export function LanyardBadge({ className = '' }: LanyardBadgeProps) {
  const reduced = useReducedMotion();

  return (
    <div className={['relative flex flex-col items-center', className].join(' ')} data-testid="lanyard-badge">
      {/* Woven lanyard straps + clip */}
      <svg
        viewBox="0 0 160 116"
        className="pointer-events-none absolute -top-[90px] left-1/2 h-[112px] w-[150px] -translate-x-1/2"
        fill="none"
        aria-hidden="true"
      >
        <defs>
          <linearGradient id="lanyard-strap-a" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#FF2E74" />
            <stop offset="0.45" stopColor="#9F1239" />
            <stop offset="1" stopColor="#2b0611" />
          </linearGradient>
          <linearGradient id="lanyard-strap-b" x1="1" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#FF5C8D" />
            <stop offset="0.5" stopColor="#6b0a24" />
            <stop offset="1" stopColor="#1c040b" />
          </linearGradient>
          <linearGradient id="lanyard-clip" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#e7edf2" />
            <stop offset="0.35" stopColor="#7a8792" />
            <stop offset="0.65" stopColor="#cfd7de" />
            <stop offset="1" stopColor="#3e474f" />
          </linearGradient>
          <pattern id="lanyard-weave" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="4" height="4" fill="transparent" />
            <line x1="0" y1="0" x2="0" y2="4" stroke="rgba(255,255,255,0.2)" strokeWidth="1" />
          </pattern>
        </defs>

        {/* Left strap */}
        <path d="M18 0 H52 L70 82 H58 Z" fill="url(#lanyard-strap-a)" />
        <path d="M18 0 H52 L70 82 H58 Z" fill="url(#lanyard-weave)" />
        <path d="M27 0 H32 L52 82 H48 Z" fill="rgba(255,255,255,0.16)" />
        {/* Right strap */}
        <path d="M108 0 H142 L102 82 H90 Z" fill="url(#lanyard-strap-b)" />
        <path d="M108 0 H142 L102 82 H90 Z" fill="url(#lanyard-weave)" />
        <path d="M128 0 H133 L99 82 H95 Z" fill="rgba(255,255,255,0.12)" />

        {/* Stitched SHARD / CRAFT text along strap */}
        <text x="27" y="42" fill="rgba(255,255,255,0.72)" fontSize="6.5" fontFamily="JetBrains Mono, monospace" letterSpacing="1.5" transform="rotate(-20 34 44)">
          SHARD
        </text>
        <text x="110" y="44" fill="rgba(255,255,255,0.72)" fontSize="6.5" fontFamily="JetBrains Mono, monospace" letterSpacing="1.5" transform="rotate(20 114 44)">
          CRAFT
        </text>

        {/* Metal clip */}
        <rect x="64" y="72" width="32" height="20" rx="6" fill="url(#lanyard-clip)" stroke="rgba(0,0,0,0.4)" />
        <rect x="69" y="76" width="22" height="7" rx="3" fill="rgba(0,0,0,0.36)" />
        <circle cx="80" cy="87" r="2.2" fill="#12161a" stroke="rgba(255,255,255,0.35)" strokeWidth="0.6" />
        <rect x="72" y="92" width="16" height="9" rx="3" fill="url(#lanyard-clip)" />
      </svg>

      <motion.div
        initial={{ rotate: 2.6 }}
        whileHover={reduced ? undefined : { rotate: 0, y: -7, scale: 1.02 }}
        transition={{ type: 'spring', stiffness: 240, damping: 20, mass: 0.7 }}
        className="relative w-[318px] rounded-[1.55rem] border border-white/[0.16] bg-[linear-gradient(160deg,rgba(27,33,38,0.94),rgba(7,9,12,0.97)_58%,rgba(22,8,14,0.96))] p-0 shadow-[0_54px_120px_-42px_rgba(0,0,0,1),0_0_60px_-28px_rgba(255,15,91,0.7),inset_0_1px_0_rgba(255,255,255,0.2)] backdrop-blur-2xl sm:w-[338px]"
        aria-label="Hardware spec lanyard badge: GB300 NVL72 at 130 terabytes per second and Ironwood at 1.2 terabytes per second"
      >
        {/* Holographic glass sheen */}
        <span
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 overflow-hidden rounded-[inherit]"
        >
          <span className="absolute -left-1/4 -top-1/2 h-[180%] w-[72%] rotate-[24deg] bg-[linear-gradient(90deg,transparent,rgba(255,255,255,0.13)_42%,rgba(255,92,141,0.16)_55%,transparent)]" />
          <span className="absolute inset-x-10 top-0 h-px bg-gradient-to-r from-transparent via-white/70 to-transparent" />
        </span>

        {/* Punched slot */}
        <div className="relative flex justify-center pt-3.5">
          <span className="flex h-2.5 w-16 items-center justify-center rounded-full border border-white/10 bg-black/65 shadow-[inset_0_2px_5px_rgba(0,0,0,0.9)]">
            <span className="h-px w-12 rounded-full bg-white/15" />
          </span>
        </div>

        <div className="relative px-5 pb-5 pt-4 sm:px-6 sm:pb-6">
          {/* Badge header */}
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <DottedMatrixEmblem size={30} glow />
              <div>
                <ShardcraftMark size="sm" />
                <div className="sc-mono-caps mt-1 text-[7.5px] text-white/38">Hardware spec · credential</div>
              </div>
            </div>
            <span className="sc-mono rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[8.5px] text-white/45">
              REV 2.6
            </span>
          </div>

          <div className="my-4 h-px bg-gradient-to-r from-transparent via-white/15 to-transparent" />

          {/* GB300 NVL72 */}
          <div className="relative overflow-hidden rounded-2xl border border-[#FF2E74]/25 bg-[linear-gradient(135deg,rgba(76,5,25,0.55),rgba(10,12,15,0.75))] p-3.5">
            <span aria-hidden="true" className="absolute inset-y-0 left-0 w-[3px] bg-gradient-to-b from-[#FF2E74] to-[#9F1239]" />
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-1.5">
                  <Cpu size={11} className="text-[#FF6B9C]" />
                  <span className="sc-mono-caps text-[8.5px] text-white/58">NVIDIA rack scale</span>
                </div>
                <div className="sc-display mt-1 text-[15px] font-extrabold leading-none tracking-[-0.03em] text-white">
                  GB300 NVL72
                </div>
              </div>
              <div className="text-right">
                <div className="sc-mono text-[1.35rem] font-bold leading-none tracking-[-0.05em] text-[#FF6B9C]">
                  130<span className="ml-0.5 text-[10px] font-semibold">TB/s</span>
                </div>
                <div className="sc-mono-caps mt-1 text-[7.5px] text-white/38">Aggregate NVLink 5</div>
              </div>
            </div>
            <div className="mt-3 grid grid-cols-3 gap-1.5 border-t border-white/[0.07] pt-2.5">
              {[
                { icon: Layers, label: '72 GPU' },
                { icon: Gauge, label: '1.8 TB/s each' },
                { icon: Cpu, label: '288 GB HBM3e' },
              ].map((spec) => (
                <span key={spec.label} className="sc-mono flex items-center gap-1 truncate text-[8px] text-white/45">
                  <spec.icon size={9} className="shrink-0 text-white/30" />
                  {spec.label}
                </span>
              ))}
            </div>
          </div>

          {/* Ironwood */}
          <div className="relative mt-2.5 overflow-hidden rounded-2xl border border-[#B4F558]/20 bg-[linear-gradient(135deg,rgba(15,41,30,0.58),rgba(10,12,15,0.78))] p-3.5">
            <span aria-hidden="true" className="absolute inset-y-0 left-0 w-[3px] bg-gradient-to-b from-[#B4F558] to-[#22C55E]" />
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-1.5">
                  <Layers size={11} className="text-[#B4F558]" />
                  <span className="sc-mono-caps text-[8.5px] text-white/58">Google TPU fabric</span>
                </div>
                <div className="sc-display mt-1 text-[15px] font-extrabold leading-none tracking-[-0.03em] text-white">
                  Ironwood
                </div>
              </div>
              <div className="text-right">
                <div className="sc-mono text-[1.35rem] font-bold leading-none tracking-[-0.05em] text-[#B4F558]">
                  1.2<span className="ml-0.5 text-[10px] font-semibold">TB/s</span>
                </div>
                <div className="sc-mono-caps mt-1 text-[7.5px] text-white/38">Per-TPU ICI</div>
              </div>
            </div>
            <div className="mt-3 grid grid-cols-3 gap-1.5 border-t border-white/[0.07] pt-2.5">
              {[
                { icon: Layers, label: '64–256 TPU' },
                { icon: Gauge, label: '3D torus' },
                { icon: Cpu, label: '192 GB HBM' },
              ].map((spec) => (
                <span key={spec.label} className="sc-mono flex items-center gap-1 truncate text-[8px] text-white/45">
                  <spec.icon size={9} className="shrink-0 text-white/30" />
                  {spec.label}
                </span>
              ))}
            </div>
          </div>

          {/* Barcode footer */}
          <div className="mt-4 flex items-center justify-between gap-4">
            <div className="flex h-6 items-end gap-[1.5px]" aria-hidden="true">
              {BARCODE.map((w, i) => (
                <span
                  key={i}
                  className="block bg-white/55"
                  style={{ width: `${w}px`, height: i % 3 === 0 ? '100%' : '82%', opacity: i % 2 === 0 ? 0.7 : 0.42 }}
                />
              ))}
            </div>
            <span className="sc-mono text-right text-[8px] leading-tight text-white/32">
              SC-SPEC-001
              <br />
              NVL72 · IRW
            </span>
          </div>
        </div>
      </motion.div>
    </div>
  );
}

export default LanyardBadge;
