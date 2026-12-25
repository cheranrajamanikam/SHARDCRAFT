import { Github } from 'lucide-react';
import { Link } from 'react-router-dom';
import { DottedMatrixEmblem, ShardcraftMark } from '../brand/Logo';
import LanyardBadge from './LanyardBadge';
import { GITHUB_URL, studioHref } from '../../lib/routes';

const FOOTER_COLUMNS: { heading: string; links: { label: string; href: string; external?: boolean }[] }[] = [
  {
    heading: 'Explore',
    links: [
      { label: 'Compiler flow', href: '#compiler' },
      { label: 'Workload library', href: '#topologies' },
      { label: 'Collective router', href: '#collectives' },
      { label: 'Launch Studio', href: studioHref({ preset: 'llama-405b', topology: 'nvl72' }) },
    ],
  },
  {
    heading: 'Workloads',
    links: [
      { label: 'Llama-405B 3D Parallel', href: studioHref({ preset: 'llama-405b', topology: 'nvl72', algorithm: 'pat' }) },
      { label: 'DeepSeek-V3 MoE', href: studioHref({ preset: 'deepseek-moe', topology: 'nvl72', algorithm: 'pairwise-alltoall' }) },
      { label: '1M-Context Ring', href: studioHref({ preset: 'long-context-ring', topology: 'nvl72', algorithm: 'ring' }) },
      { label: 'Ironwood-256 Torus', href: studioHref({ preset: 'ironwood-256', topology: 'ironwood-256', algorithm: 'pat' }) },
    ],
  },
  {
    heading: 'Fabric specs',
    links: [
      { label: 'GB300 NVL72 · 130 TB/s', href: studioHref({ preset: 'llama-405b', topology: 'nvl72', view: 'mesh' }) },
      { label: 'Ironwood · 1.2 TB/s ICI', href: studioHref({ preset: 'ironwood-256', topology: 'ironwood-256', view: 'mesh' }) },
      { label: 'Dragonfly · All-All', href: studioHref({ preset: 'hpc-3d-fft', topology: 'dragonfly-64', view: 'collectives' }) },
      { label: 'Chaos lab presets', href: studioHref({ preset: 'moe-hot-expert', chaos: 'moe-skew', view: 'chaos' }) },
    ],
  },
  {
    heading: 'Resources',
    links: [
      { label: 'GitHub repository', href: GITHUB_URL, external: true },
      { label: 'Perfetto trace export', href: studioHref({ preset: 'llama-405b', view: 'export' }) },
      { label: 'Shardy IR editor', href: studioHref({ preset: 'shardy-playground', view: 'shardy' }) },
      { label: 'Overlap Gantt', href: studioHref({ preset: 'llama-405b', view: 'gantt' }) },
    ],
  },
];

/**
 * Obsidian site footer with link matrix, the floating 3D Hardware Spec
 * Lanyard Badge clipped over its top edge, and a colossal cropped glowing
 * crimson SHARDCRAFT watermark rising from the bottom edge.
 */
export function SiteFooter() {
  return (
    <footer className="relative overflow-x-clip border-t border-white/[0.06] bg-[#050507] pt-14 text-white">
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

        {/* Link matrix */}
        <div className="mt-16 grid gap-9 border-t border-white/[0.06] pt-10 sm:grid-cols-2 lg:grid-cols-4 lg:gap-8">
          {FOOTER_COLUMNS.map((column) => (
            <div key={column.heading}>
              <h3 className="sc-mono-caps text-[9.5px] text-white/35">{column.heading}</h3>
              <ul className="mt-4 space-y-2.5">
                {column.links.map((link) =>
                  link.external ? (
                    <li key={link.label}>
                      <a
                        href={link.href}
                        target="_blank"
                        rel="noreferrer noopener"
                        className="inline-flex items-center gap-1.5 text-[12.5px] text-white/55 transition-colors duration-200 hover:text-white"
                      >
                        {link.label}
                      </a>
                    </li>
                  ) : link.href.startsWith('#') ? (
                    <li key={link.label}>
                      <a
                        href={link.href}
                        className="text-[12.5px] text-white/55 transition-colors duration-200 hover:text-white"
                      >
                        {link.label}
                      </a>
                    </li>
                  ) : (
                    <li key={link.label}>
                      <Link
                        to={link.href}
                        className="text-[12.5px] text-white/55 transition-colors duration-200 hover:text-white"
                      >
                        {link.label}
                      </Link>
                    </li>
                  ),
                )}
              </ul>
            </div>
          ))}
        </div>

        <div className="mt-12 flex flex-col items-center justify-between gap-3 border-t border-white/[0.06] pt-6 text-[11px] text-white/32 sm:flex-row">
          <span>© 2026 SHARDCRAFT. Built for compiler and network engineers.</span>
          <span className="sc-mono text-[10px]">Visual SPMD Tensor-Sharding Compiler &amp; 3D Collective Simulator</span>
        </div>
      </div>

      {/* Colossal cropped glowing crimson watermark */}
      <div className="relative mt-8 w-full select-none overflow-hidden" aria-hidden="true">
        <div
          className="pointer-events-none flex justify-center"
          style={{ transform: 'translateY(21%)' }}
        >
          <span className="sc-display whitespace-nowrap text-center text-[clamp(4.4rem,18.4vw,17.5rem)] font-extrabold leading-[0.84] tracking-[-0.072em] text-transparent [background:linear-gradient(180deg,#FF5C8D_0%,#FF0F5B_34%,#9F1239_74%,#3b0414_100%)] [-webkit-background-clip:text] [background-clip:text] [filter:drop-shadow(0_-8px_46px_rgba(255,15,91,0.42))]">
            SHARDCRAFT
          </span>
        </div>
      </div>
    </footer>
  );
}

export default SiteFooter;
