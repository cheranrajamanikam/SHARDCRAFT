import { useState } from 'react';
import { motion } from 'framer-motion';
import { ArrowRight, Boxes, Radio, Sparkles } from 'lucide-react';
import LivePreviewModal from './LivePreviewModal';
import WireframeRibbon from './WireframeRibbon';

export interface ManifestoBandProps {
  /** Preset/topology pre-loaded into the live preview modal. */
  presetId?: string;
  topology?: string;
  algorithm?: string;
}

/**
 * Full-bleed volumetric crimson X manifesto band (Reference 1). Intersecting
 * burgundy/crimson light beams form a colossal X behind a centered editorial
 * quote and an interactive glass preview card that opens the live 72-GPU
 * mesh preview. The flowing wireframe ribbon canvas is layered by the parent
 * Manifesto section.
 */
export function ManifestoBand({
  presetId = 'llama-405b',
  topology = 'nvl72',
  algorithm = 'pat',
}: ManifestoBandProps) {
  const [previewOpen, setPreviewOpen] = useState(false);

  return (
    <section
      id="manifesto"
      className="relative isolate overflow-hidden border-y border-white/[0.06] bg-[#050507] py-24 sm:py-32"
      aria-labelledby="manifesto-quote"
    >
      {/* Volumetric crimson X beams */}
      <div className="pointer-events-none absolute inset-0 -z-10" aria-hidden="true">
        <div className="absolute left-1/2 top-1/2 h-[2400px] w-[170px] -translate-x-1/2 -translate-y-1/2 rotate-[34deg] bg-[linear-gradient(90deg,transparent,rgba(76,5,25,0.9)_18%,rgba(255,15,91,0.95)_50%,rgba(76,5,25,0.9)_82%,transparent)] opacity-80 blur-[2px] sm:w-[240px]" />
        <div className="absolute left-1/2 top-1/2 h-[2400px] w-[170px] -translate-x-1/2 -translate-y-1/2 -rotate-[34deg] bg-[linear-gradient(90deg,transparent,rgba(76,5,25,0.9)_18%,rgba(255,15,91,0.95)_50%,rgba(76,5,25,0.9)_82%,transparent)] opacity-80 blur-[2px] sm:w-[240px]" />
        <div className="absolute left-1/2 top-1/2 h-[2400px] w-[420px] -translate-x-1/2 -translate-y-1/2 rotate-[34deg] bg-[linear-gradient(90deg,transparent,rgba(255,15,91,0.24)_45%,rgba(255,15,91,0.24)_55%,transparent)] blur-[60px]" />
        <div className="absolute left-1/2 top-1/2 h-[2400px] w-[420px] -translate-x-1/2 -translate-y-1/2 -rotate-[34deg] bg-[linear-gradient(90deg,transparent,rgba(255,15,91,0.24)_45%,rgba(255,15,91,0.24)_55%,transparent)] blur-[60px]" />
        <div className="absolute left-1/2 top-1/2 h-[560px] w-[760px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#FF0F5B]/25 blur-[150px]" />
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,transparent_20%,rgba(5,5,7,0.72)_72%,#050507_100%)]" />
        <div className="absolute inset-0 opacity-[0.16] [background-image:linear-gradient(to_right,rgba(255,255,255,0.35)_1px,transparent_1px),linear-gradient(to_bottom,rgba(255,255,255,0.35)_1px,transparent_1px)] [background-size:72px_72px] [mask-image:radial-gradient(ellipse_at_center,black,transparent_72%)]" />
      </div>

      {/* Flowing 3D wireframe mesh bandwidth ribbon */}
      <div className="pointer-events-none absolute inset-0 -z-[5] opacity-[0.78]" aria-hidden="true">
        <WireframeRibbon className="h-full w-full" strands={4} speed={1} pulses />
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,transparent_18%,rgba(5,5,7,0.62)_68%,#050507_100%)]" />
      </div>

      <div className="relative mx-auto max-w-[1120px] px-5 text-center sm:px-8">
        <motion.div
          initial={{ opacity: 0, y: 18 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.35 }}
          transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
          className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-black/35 px-3.5 py-1.5 backdrop-blur-xl"
        >
          <Sparkles size={12} className="text-[#FF8FB3]" />
          <span className="sc-mono-caps text-white/75">The SHARDCRAFT Manifesto</span>
        </motion.div>

        <motion.blockquote
          id="manifesto-quote"
          initial={{ opacity: 0, y: 26 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.3 }}
          transition={{ duration: 0.75, delay: 0.08, ease: [0.16, 1, 0.3, 1] }}
          className="mx-auto mt-8 max-w-[980px]"
        >
          <p className="sc-display text-[clamp(2rem,4.5vw,4.15rem)] font-extrabold leading-[1.02] tracking-[-0.045em] text-white">
            <span className="text-white/88">Sharding is not guesswork.</span>{' '}
            <span className="text-white/42">It is a propagation problem — solve the mesh, route the bytes, overlap</span>{' '}
            <span className="sc-glow-crimson-text text-[#FF2E74]">Every. Single. Collective.</span>
          </p>
        </motion.blockquote>

        <motion.div
          initial={{ opacity: 0, y: 24 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.35 }}
          transition={{ duration: 0.7, delay: 0.18, ease: [0.16, 1, 0.3, 1] }}
          className="mt-11"
        >
          <button
            type="button"
            onClick={() => setPreviewOpen(true)}
            className="group relative inline-flex w-full max-w-[620px] items-center justify-between gap-5 rounded-[1.6rem] border border-white/[0.14] bg-[#08090c]/72 p-4 text-left shadow-[0_40px_120px_-46px_rgba(0,0,0,1),0_0_60px_-32px_rgba(255,15,91,0.9)] backdrop-blur-2xl transition-all duration-300 hover:-translate-y-1 hover:border-[#FF2E74]/50 hover:bg-[#0c0e12]/85 sm:p-5"
            aria-haspopup="dialog"
            aria-expanded={previewOpen}
          >
            <span
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-16 top-0 h-px bg-gradient-to-r from-transparent via-[#FF2E74] to-transparent opacity-80"
            />
            <span className="flex min-w-0 items-center gap-4">
              <span className="grid size-12 shrink-0 place-items-center rounded-2xl border border-[#FF0F5B]/35 bg-[#FF0F5B]/12 text-[#FF5C8D] shadow-[0_0_32px_-10px_rgba(255,15,91,0.9)]">
                <Boxes size={21} strokeWidth={1.8} />
              </span>
              <span className="min-w-0">
                <span className="block text-[14.5px] font-semibold tracking-[-0.01em] text-white">
                  Open Live 72-GPU Mesh
                </span>
                <span className="sc-mono mt-1 block truncate text-[11px] text-white/45">
                  Llama-405B · NVL72 · PAT routing · deterministic local preview
                </span>
              </span>
            </span>
            <span className="flex shrink-0 items-center gap-3">
              <span className="hidden items-center gap-1.5 rounded-full border border-[#B4F558]/25 bg-[#0F291E]/70 px-2.5 py-1 sm:inline-flex">
                <Radio size={10} className="text-[#B4F558]" />
                <span className="sc-mono-caps text-[9px] text-[#B4F558]">Live engine</span>
              </span>
              <span className="grid size-9 place-items-center rounded-full bg-[#FF0F5B] text-white shadow-[0_0_26px_-4px_rgba(255,15,91,0.95)] transition-transform duration-300 group-hover:translate-x-1">
                <ArrowRight size={16} strokeWidth={2.4} />
              </span>
            </span>
          </button>
        </motion.div>

        <p className="sc-mono-caps mt-5 text-[9.5px] text-white/32">
          No signup · deterministic in-browser engine · optional Go server for live telemetry
        </p>
      </div>

      <LivePreviewModal
        open={previewOpen}
        onClose={() => setPreviewOpen(false)}
        presetId={presetId}
        topology={topology}
        algorithm={algorithm}
      />
    </section>
  );
}

export default ManifestoBand;
