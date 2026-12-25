import { Github } from 'lucide-react';
import { Link } from 'react-router-dom';
import { DottedMatrixEmblem, ShardcraftMark } from '../brand/Logo';
import LanyardBadge from './LanyardBadge';
import { GITHUB_URL, studioHref } from '../../lib/routes';

/**
 * Obsidian site footer. Hosts the floating Hardware Spec Lanyard Badge
 * clipped over the footer's top edge, with brand copy and a quick launch
 * link into the Studio.
 */
export function SiteFooter() {
  return (
    <footer className="relative overflow-x-clip border-t border-white/[0.06] bg-[#050507] pb-10 pt-14 text-white">
      <div className="pointer-events-none absolute inset-x-0 top-0 h-64 bg-[radial-gradient(ellipse_at_top,rgba(255,15,91,0.1),transparent_70%)]" aria-hidden="true" />

      <div className="relative mx-auto max-w-[1320px] px-5 sm:px-8">
        <div className="grid items-start gap-14 lg:grid-cols-12 lg:gap-8">
          <div className="lg:col-span-7">
            <div className="flex items-center gap-2.5">
              <DottedMatrixEmblem size={32} glow />
              <ShardcraftMark size="md" />
            </div>
            <h2 className="sc-display mt-6 max-w-[520px] text-[clamp(1.8rem,3.4vw,2.9rem)] font-extrabold leading-[1.02] tracking-[-0.045em] text-white">
              Hardware specs,
              <br />
              <span className="text-white/38">on the record.</span>
            </h2>
            <p className="sc-prose mt-4 max-w-[460px] text-[13.5px] leading-relaxed text-white/44">
              SHARDCRAFT models real accelerator fabrics — from a 72-GPU NVL72 rack to a 256-chip
              Ironwood torus — so every sharding and routing decision is grounded in physical
              bandwidth, not folklore.
            </p>

            <div className="mt-7 flex flex-wrap items-center gap-3">
              <Link
                to={studioHref({ preset: 'llama-405b', topology: 'nvl72', algorithm: 'pat' })}
                className="inline-flex items-center rounded-full bg-[#FF0F5B] px-5 py-2.5 text-[13px] font-semibold text-white shadow-[0_0_40px_-14px_rgba(255,15,91,0.95)] transition-all duration-300 hover:-translate-y-0.5 hover:bg-[#FF2E74]"
              >
                Launch 3D Studio
              </Link>
              <a
                href={GITHUB_URL}
                target="_blank"
                rel="noreferrer noopener"
                className="inline-flex items-center gap-2 rounded-full border border-white/12 bg-white/[0.04] px-4 py-2.5 text-[13px] font-semibold text-white/70 transition-colors hover:border-white/25 hover:text-white"
              >
                <Github size={14} />
                GitHub
              </a>
            </div>
          </div>

          <div className="relative flex justify-center lg:col-span-5 lg:justify-end">
            <div className="lg:-mt-24 lg:mr-8">
              <LanyardBadge />
            </div>
          </div>
        </div>

        <div className="mt-16 flex flex-col items-center justify-between gap-3 border-t border-white/[0.06] pt-6 text-[11px] text-white/32 sm:flex-row">
          <span>© 2026 SHARDCRAFT. Built for compiler and network engineers.</span>
          <span className="sc-mono text-[10px]">Visual SPMD Tensor-Sharding Compiler &amp; 3D Collective Simulator</span>
        </div>
      </div>
    </footer>
  );
}

export default SiteFooter;
